# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

import numpy as np
import pandas as pd

from x4val import base


def optimize_beta(
    metric: np.ndarray,
    control_variate: np.ndarray,
    paired_unpaired_ratio: float,
) -> np.ndarray:
    """Computes the optimal beta parameter to minimize estimator variance."""
    full_cov = np.cov(
        np.concatenate([metric[:, None], control_variate], axis=1), rowvar=False
    )
    cov = full_cov[0, 1:]
    var = full_cov[1:, 1:]
    beta_opt = (
        1.0 / (paired_unpaired_ratio + 1.0) * np.linalg.solve(var, cov)
    )  # [num_cv]
    return beta_opt


class ControlVariates(base.MeanEstimator):
    def __init__(self, optimize_weights: bool = False):
        self.optimize_weights = optimize_weights

    def estimate_mean(
        self,
        dataset: pd.DataFrame,
        auxiliary_datasets: list[pd.DataFrame],
        auxiliary_scenarios: pd.DataFrame,
        cfg,
    ) -> base.MeanEstimate:
        metric_key = cfg.metric_key
        control_variate_keys = list(cfg.control_variate_keys)

        unpaired_cv = []
        for aux_dataset in auxiliary_datasets:
            unpaired_cv.append(aux_dataset[control_variate_keys].to_numpy())
        unpaired_cv.append(auxiliary_scenarios[control_variate_keys].to_numpy())
        unpaired_cv_np = np.concatenate(unpaired_cv, axis=0)  # [total_aux_N num_cv]

        metric_np = dataset[metric_key].to_numpy()  # [n]
        cv_np = dataset[control_variate_keys].to_numpy()  # [n num_cv]
        if self.optimize_weights:
            beta = optimize_beta(
                metric_np, cv_np, len(metric_np) / len(unpaired_cv_np)
            )  # [num_cv]
        else:
            beta = np.ones(unpaired_cv_np.shape[-1])

        opt_scalar_cv = cv_np @ beta
        opt_unpaired_scalar_cv = unpaired_cv_np @ beta

        delta = metric_np - opt_scalar_cv
        delta_mean = np.mean(delta)
        delta_var = np.var(delta, ddof=1)

        unpaired_mean = np.mean(opt_unpaired_scalar_cv)
        unpaired_var = np.var(opt_unpaired_scalar_cv, ddof=1)

        mean = unpaired_mean + delta_mean
        mean_var = delta_var / len(delta) + unpaired_var / len(opt_unpaired_scalar_cv)

        metric_cv_correlation = [
            float(np.corrcoef(metric_np, cv_np[:, i])[0, 1])
            for i in range(cv_np.shape[1])
        ]

        return base.MeanEstimate(
            mean,
            mean_var,
            diagnostic_info={
                "num_paired": len(dataset),
                "num_unpaired": len(unpaired_cv_np),
                "paired_unpaired_ratio": len(metric_np) / len(unpaired_cv_np),
                "beta": beta.tolist(),
                "metric_cv_correlation": metric_cv_correlation,
                "delta_mean": float(delta_mean),
                "delta_var": float(delta_var),
                "unpaired_mean": float(unpaired_mean),
                "unpaired_var": float(unpaired_var),
            },
        )
