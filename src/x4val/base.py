# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

import abc
import dataclasses
from typing import Protocol, Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclasses.dataclass
class MeanEstimate:
    mean: float
    mean_var: float
    diagnostic_info: Any | None = None

    def _z_value(self, confidence_level: float) -> float:
        assert 0 < confidence_level
        assert confidence_level < 1
        return stats.norm.ppf(1 - (1 - confidence_level) / 2.0)

    def confidence_interval(self, confidence_level: float) -> tuple[float, float]:
        std = np.sqrt(self.mean_var)
        z_value = self._z_value(confidence_level)
        return (self.mean - z_value * std, self.mean + z_value * std)


class MeanEstimator(abc.ABC):
    """Base class for mean estimators."""

    @abc.abstractmethod
    def estimate_mean(
        self,
        dataset: pd.DataFrame,
        auxiliary_datasets: list[pd.DataFrame],
        auxiliary_scenarios: pd.DataFrame,
        cfg: Any,
    ) -> MeanEstimate:
        """Estimates the mean metric given a dataset (scenario, metric) pairs

        Assumes that the dataset DataFrame has columns:
            feature_keys: scenario features, np.arrays per row
            metric_key: metric observation (float)
            control_variate_key_1: metric to use as a control variate (float)
            control_variate_keys_n: metric to use as a control variate (float)

        Each auxiliary dataset is assumed to have the same keys, but with some
        distribution shift in the conditional distribution of metric | scenario.
        We assume the scenario distribution is the same.

        We assume the auxiliary_scenarios dataframe is a source of additional
        scenario feature observations and control variate observations, but not metric
        observations.
        """
        pass


class MetricPredictor(Protocol):
    def predict(
        self, features: pd.DataFrame, control_variates: pd.DataFrame
    ) -> pd.Series:
        """Predicts a metric given scenario features and control variates."""
        ...


class LearningAlgorithm(abc.ABC):
    def fit(
        self,
        dataset: pd.DataFrame | None,
        auxiliary_datasets: list[pd.DataFrame],
        metric_key: str,
        control_variate_keys: list[str],
        feature_keys: list[str],
        paired_unpaired_ratio: float,
        random_seed: int = 0,
    ) -> MetricPredictor:
        """Trains a Metric Predictor given a dataset and optional auxiliary data.

        The metric predictor maps features and control variate observations to
        an estimate of metric.  If dataset is None, only pretraining on
        auxiliary data is performed and a base predictor is returned.
        """
        ...
