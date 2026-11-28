# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from x4val import base


class CPPI(base.MeanEstimator):
    def __init__(
        self,
        learning_algorithm: base.LearningAlgorithm,
        num_folds: int,
    ):
        self.algo = learning_algorithm
        self.num_folds = num_folds
        self.kfolds = KFold(n_splits=num_folds, shuffle=True)

    def estimate_mean(
        self,
        dataset: pd.DataFrame,
        auxiliary_datasets: list[pd.DataFrame],
        auxiliary_scenarios: pd.DataFrame,
        cfg,
    ) -> base.MeanEstimate:
        metric_key = cfg.metric_key
        feature_keys = cfg.feature_keys
        dataset_folds = list(self.kfolds.split(dataset))

        paired_dataset = dataset.assign(metric_prediction=np.nan)

        all_auxiliary_scenarios = [auxiliary_scenarios]
        if cfg.auxiliary_datasets_in_dist:
            all_auxiliary_scenarios.extend(auxiliary_datasets)
        all_auxiliary_scenarios = pd.concat(
            [aux_dataset[feature_keys] for aux_dataset in all_auxiliary_scenarios],
            axis=0,
            ignore_index=True,
        )

        scenario_only_predictions = []
        for k in range(self.num_folds):
            print(f"Training predictor on fold {k} / {self.num_folds}")
            train_idx, test_idx = dataset_folds[k]
            train_dataset = dataset.iloc[train_idx]

            metric_predictor = self.algo.fit(
                train_dataset,
                [],
                cfg.metric_key,
                feature_keys=cfg.feature_keys,
                control_variate_keys=cfg.control_variate_keys,
                paired_unpaired_ratio=1.0,
                random_seed=cfg.random_seed,
            )
            print(f"Using predictor over fold {k}")
            # Generate prediction on held out fold of paired data
            paired_dataset.iloc[
                test_idx, paired_dataset.columns.get_loc("metric_prediction")
            ] = metric_predictor.predict(
                dataset[feature_keys].iloc[test_idx],
                dataset[[]].iloc[test_idx],
            )
            # Generate predictions on the auxiliary scenarios
            scenario_only_predictions.append(
                metric_predictor.predict(
                    all_auxiliary_scenarios[feature_keys],
                    all_auxiliary_scenarios[[]],
                ).rename(f"prediction_{k}")
            )

        delta = paired_dataset[metric_key] - paired_dataset.metric_prediction
        delta_mean = delta.mean()
        delta_var = delta.var(ddof=1)

        scenario_only_pred = pd.concat(scenario_only_predictions, axis=1).mean(axis=1)

        all_unpaired_mean = scenario_only_pred.mean()
        all_unpaired_var = scenario_only_pred.var(ddof=1)

        mean = all_unpaired_mean + delta_mean
        mean_var = delta_var / len(delta) + all_unpaired_var / len(scenario_only_pred)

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
