# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

import pandas as pd

from x4val import base


class SimpleMC(base.MeanEstimator):
    def estimate_mean(
        self,
        dataset: pd.DataFrame,
        auxiliary_datasets: list[pd.DataFrame],
        auxiliary_scenarios: pd.DataFrame,
        cfg,
    ) -> base.MeanEstimate:
        metric_key = cfg.metric_key
        mean = dataset[metric_key].mean()
        var = dataset[metric_key].var(ddof=1) / len(dataset)
        return base.MeanEstimate(
            mean,
            var,
            diagnostic_info={
                "num_samples": len(dataset),
                "sample_mean": float(mean),
                "sample_var": float(var * len(dataset)),
            },
        )
