# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the Nvidia Source Code License-NC.
# To view a copy of this license, check out LICENSE.txt

import warnings
from typing import Literal

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from x4val.base import LearningAlgorithm, MeanEstimator, MetricPredictor
from x4val.methods.control_variates import ControlVariates, optimize_beta


class OptimizedMetricPredictor:
    """Wraps any MetricPredictor and applies optimized beta weights at predict time."""

    def __init__(self, base_predictor: MetricPredictor, weights: np.ndarray):
        self.base_predictor = base_predictor
        self.weights = (
            weights  # shape [num_cv + 1]; last entry is the model prediction weight
        )

    @classmethod
    def fit(
        cls,
        base_predictor: MetricPredictor,
        dataset: pd.DataFrame,
        metric_key: str,
        feature_keys: list[str],
        control_variate_keys: list[str],
        paired_unpaired_ratio: float,
    ) -> "OptimizedMetricPredictor":
        """Fits beta weights from `dataset` and returns a wrapped predictor."""
        metric_np = dataset[metric_key].to_numpy()
        pred_np = base_predictor.predict(
            dataset[feature_keys], dataset[control_variate_keys]
        ).to_numpy()
        cv_np = dataset[control_variate_keys].to_numpy()
        all_cv_np = np.concatenate([cv_np, pred_np[:, None]], axis=1)
        beta = optimize_beta(metric_np, all_cv_np, paired_unpaired_ratio)
        print(f"{beta=}")
        return cls(base_predictor, beta)

    def predict(
        self, features: pd.DataFrame, control_variates: pd.DataFrame
    ) -> pd.Series:
        pred = self.base_predictor.predict(features, control_variates)
        cv_np = control_variates.to_numpy()
        pred_np = pred.to_numpy()
        all_cv_np = np.concatenate([cv_np, pred_np[:, None]], axis=1)
        optimized_pred = all_cv_np @ self.weights
        return pd.Series(data=optimized_pred, index=features.index)


class ControlVariatesWithMCF(MeanEstimator):
    """Control variates with a model-based control function (MCF).

    Trains a neural network to predict the metric from features, then uses
    its predictions as an additional control variate. Delegates the actual
    control variates estimation to ControlVariates.
    """

    def __init__(
        self,
        learning_algorithm: LearningAlgorithm,
        mcf_train_fraction: float = 0.0,
        auxiliary_metric_key: str | None = None,
        optimize_beta: Literal["none", "train", "test"] = "none",
    ):
        self.algo = learning_algorithm
        self.optimize_beta = optimize_beta
        self.control_variates = ControlVariates(
            optimize_weights=(optimize_beta == "test")
        )
        self.mcf_train_fraction = mcf_train_fraction
        self.auxiliary_metric_key = auxiliary_metric_key

    def estimate_mean(self, dataset, auxiliary_datasets, auxiliary_scenarios, cfg):
        metric_key = cfg.metric_key
        feature_keys = cfg.feature_keys
        control_variate_keys = list(cfg.control_variate_keys)
        train_dataset, estimation_dataset = self._split_paired_dataset(
            dataset, cfg.random_seed
        )

        # Step 1: Train model (caching handled internally by the algorithm)
        aux_for_training = list(auxiliary_datasets)
        if self.auxiliary_metric_key:
            print(
                f"Remapping auxiliary metric key: "
                f"'{self.auxiliary_metric_key}' → '{cfg.metric_key}'"
            )
            aux_for_training = [
                aux.rename(columns={self.auxiliary_metric_key: cfg.metric_key})
                for aux in aux_for_training
            ]
        predictor = self.algo.fit(
            train_dataset,
            aux_for_training,
            cfg.metric_key,
            control_variate_keys=cfg.control_variate_keys,
            feature_keys=cfg.feature_keys,
            paired_unpaired_ratio=1.0,
            random_seed=cfg.random_seed,
        )

        effective_optimize_beta = self.optimize_beta
        if self.optimize_beta == "train":
            if train_dataset is None:
                warnings.warn(
                    "optimize_beta='train' has no effect when mcf_train_fraction=0 "
                    "(no train split exists); falling back to optimize_beta='none'."
                )
                effective_optimize_beta = "none"
            else:
                predictor = OptimizedMetricPredictor.fit(
                    predictor,
                    train_dataset,
                    metric_key,
                    feature_keys,
                    control_variate_keys,
                    paired_unpaired_ratio=len(estimation_dataset)
                    / len(auxiliary_scenarios),
                )

        # Step 2: Augment data with model predictions
        pred_key = "model_predicted_" + metric_key
        augmented_dataset = estimation_dataset.assign(
            **{
                pred_key: predictor.predict(
                    estimation_dataset[feature_keys],
                    estimation_dataset[control_variate_keys],
                )
            }
        )
        augmented_scenarios = auxiliary_scenarios.assign(
            **{
                pred_key: predictor.predict(
                    auxiliary_scenarios[feature_keys],
                    auxiliary_scenarios[control_variate_keys],
                )
            }
        )

        # Step 3: Delegate to ControlVariates with augmented control variate keys.
        # In the "train" case the predictor already encodes the optimal linear
        # combination of the original CVs and model output, so passing the original
        # keys again would double-count them. Use only pred_key as the CV.
        # self.control_variates has optimize_weights=False for "none"/"train" and
        # optimize_weights=True for "test", so we always delegate to it.
        if effective_optimize_beta == "train":
            augmented_cv_keys = [pred_key]
        else:
            augmented_cv_keys = control_variate_keys + [pred_key]

        augmented_cfg = OmegaConf.create(
            {
                **OmegaConf.to_container(cfg, resolve=True),
                "control_variate_keys": augmented_cv_keys,
            }
        )
        result = self.control_variates.estimate_mean(
            augmented_dataset, [], augmented_scenarios, augmented_cfg
        )

        # Merge inner diagnostic_info with our own training info
        result.diagnostic_info = {
            "model_training": {
                "mcf_train_fraction": float(self.mcf_train_fraction),
                "num_paired_train": int(len(train_dataset))
                if train_dataset is not None
                else 0,
                "num_paired_estimation": int(len(estimation_dataset)),
            },
            "control_variates": result.diagnostic_info,
        }
        return result

    def _split_paired_dataset(self, dataset, random_seed: int):
        if self.mcf_train_fraction == 0.0:
            return None, dataset

        n_total = len(dataset)
        if n_total <= 1:
            raise ValueError(
                "ControlVariatesWithMCF requires at least 2 paired samples "
                "to split train and estimation sets."
            )
        if not (0.0 <= self.mcf_train_fraction < 1.0):
            raise ValueError(
                f"mcf_train_fraction must be in [0, 1), got {self.mcf_train_fraction}."
            )

        n_train = int(np.floor(self.mcf_train_fraction * n_total))
        n_train = min(max(n_train, 1), n_total - 1)

        rng = np.random.RandomState(random_seed)
        perm = rng.permutation(n_total)
        train_idx = perm[:n_train]
        estimation_idx = perm[n_train:]

        train_dataset = dataset.iloc[train_idx].reset_index(drop=True)
        estimation_dataset = dataset.iloc[estimation_idx].reset_index(drop=True)
        return train_dataset, estimation_dataset
