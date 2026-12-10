# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from x4val import base
from x4val.methods.control_variates_with_mcf import OptimizedMetricPredictor


class X4Val(base.MeanEstimator):
    def __init__(
        self,
        learning_algorithm: base.LearningAlgorithm,
        num_folds: int,
        optimize_beta: Literal["none", "train", "test"] = "none",
    ):
        self.algo = learning_algorithm
        self.num_folds = num_folds
        self.kfolds = KFold(n_splits=num_folds, shuffle=True)
        self.optimize_beta = optimize_beta

    def estimate_mean(
        self,
        dataset: pd.DataFrame,
        auxiliary_datasets: list[pd.DataFrame],
        auxiliary_scenarios: pd.DataFrame,
        cfg,
    ) -> base.MeanEstimate:
        metric_key = cfg.metric_key
        control_variate_keys = list(cfg.control_variate_keys)
        feature_keys = cfg.feature_keys
        dataset_folds = list(self.kfolds.split(dataset))
        if cfg.auxiliary_datasets_in_dist:
            # Split aux datasets into train/eval folds.
            aux_datasets_folds = [
                list(self.kfolds.split(aux_dataset))
                for aux_dataset in auxiliary_datasets
            ]
        else:
            # Train on full auxiliary data for each split, don't use aux scenarios in part of eval.
            aux_datasets_folds = [
                [(np.arange(len(aux_dataset)), []) for _ in range(self.num_folds)]
                for aux_dataset in auxiliary_datasets
            ]

        paired_dataset = dataset.assign(metric_prediction=np.nan)
        unpaired_datasets = [
            aux_dataset.assign(metric_prediction=np.nan)
            for aux_dataset in auxiliary_datasets
        ]

        if cfg.auxiliary_datasets_in_dist:
            total_unpaired = sum(len(aux) for aux in auxiliary_datasets) + len(auxiliary_scenarios)
        else:
            total_unpaired = len(auxiliary_scenarios)
        paired_unpaired_ratio = len(dataset) / total_unpaired

        scenario_only_predictions = []
        for k in range(self.num_folds):
            print(f"Training predictor on fold {k} / {self.num_folds}")
            train_idx, test_idx = dataset_folds[k]
            train_dataset = dataset.iloc[train_idx]
            aux_train_datasets = []
            aux_test_indices = []
            for aux_dataset, aux_dataset_folds in zip(
                auxiliary_datasets, aux_datasets_folds
            ):
                aux_train_idx, aux_test_idx = aux_dataset_folds[k]
                aux_train_datasets.append(aux_dataset.iloc[aux_train_idx])
                aux_test_indices.append(aux_test_idx)

            base_predictor = self.algo.fit(
                train_dataset,
                aux_train_datasets,
                cfg.metric_key,
                feature_keys=cfg.feature_keys,
                control_variate_keys=cfg.control_variate_keys,
                paired_unpaired_ratio=paired_unpaired_ratio,
                random_seed=cfg.random_seed,
            )

            if self.optimize_beta == "train":
                metric_predictor = OptimizedMetricPredictor.fit(
                    base_predictor,
                    train_dataset,
                    metric_key,
                    feature_keys,
                    control_variate_keys,
                    paired_unpaired_ratio,
                )
            elif self.optimize_beta == "test":
                metric_predictor = OptimizedMetricPredictor.fit(
                    base_predictor,
                    dataset.iloc[test_idx],
                    metric_key,
                    feature_keys,
                    control_variate_keys,
                    paired_unpaired_ratio,
                )
            else:  # "none"
                metric_predictor = base_predictor

            print(f"Using predictor over fold {k}")
            # Generate prediction on held out fold of paired data
            paired_dataset.iloc[
                test_idx, paired_dataset.columns.get_loc("metric_prediction")
            ] = metric_predictor.predict(
                dataset[feature_keys].iloc[test_idx],
                dataset[control_variate_keys].iloc[test_idx],
            )
            # Generate prediction on held out folds for each auxiliary dataset
            for unpaired_dataset, aux_test_idx in zip(
                unpaired_datasets, aux_test_indices
            ):
                unpaired_dataset.iloc[
                    aux_test_idx, unpaired_dataset.columns.get_loc("metric_prediction")
                ] = metric_predictor.predict(
                    unpaired_dataset[feature_keys].iloc[aux_test_idx],
                    unpaired_dataset[control_variate_keys].iloc[aux_test_idx],
                )
            # Generate predictions on the auxiliary scenarios
            scenario_only_predictions.append(
                metric_predictor.predict(
                    auxiliary_scenarios[feature_keys],
                    auxiliary_scenarios[control_variate_keys],
                ).rename(f"prediction_{k}")
            )

        delta = paired_dataset[metric_key] - paired_dataset.metric_prediction
        delta_mean = delta.mean()
        delta_var = delta.var(ddof=1)

        # combine all unpaired data
        unpaired_pred = pd.concat(
            unpaired_datasets, axis=0, ignore_index=True
        ).metric_prediction

        scenario_only_pred = pd.concat(scenario_only_predictions, axis=1).mean(axis=1)

        if cfg.auxiliary_datasets_in_dist:
            all_unpaired_pred = pd.concat(
                [unpaired_pred, scenario_only_pred], axis=0, ignore_index=True
            )
        else:
            all_unpaired_pred = scenario_only_pred
        all_unpaired_mean = all_unpaired_pred.mean()
        all_unpaired_var = all_unpaired_pred.var(ddof=1)

        mean = all_unpaired_mean + delta_mean
        mean_var = delta_var / len(delta) + all_unpaired_var / len(all_unpaired_pred)

        return base.MeanEstimate(
            mean=mean,
            mean_var=mean_var,
            diagnostic_info={
                "num_paired": len(dataset),
                "num_folds": self.num_folds,
                "delta_mean": float(delta_mean),
                "delta_var": float(delta_var),
                "unpaired_mean": float(all_unpaired_mean),
                "unpaired_var": float(all_unpaired_var),
            },
        )
