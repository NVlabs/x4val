# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from x4val.base import MeanEstimator
from x4val.conf import X4ValConfig, register_configs

register_configs()


def maybe_subsample(df: pd.DataFrame, limit: int | float | None = None):
    if limit is not None:
        if isinstance(limit, int):
            print(f"Subsampling {limit} points from dataset")
            df = df.sample(n=limit)
        elif isinstance(limit, float):
            print(f"Subsampling {limit} fraction of dataset")
            df = df.sample(frac=limit)
        else:
            raise ValueError(
                f"limit_dataset must be int or float or None, got {type(limit)}"
            )
    return df


def read_dataset(filename: str) -> pd.DataFrame:
    path = Path(filename)
    with path.open("rb") as f:
        if f.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"{path} is an LFS pointer. Run git lfs pull first.")
    return pd.read_parquet(path)


@hydra.main(config_path="confs/", config_name="config", version_base="1.3")
def main(cfg: X4ValConfig):
    print(OmegaConf.to_yaml(cfg))
    # Set seed:
    np.random.seed(cfg.random_seed)
    torch.manual_seed(cfg.random_seed)

    # Load datasets
    print(f"Loading dataset from {cfg.dataset_parquet}...")
    dataset = maybe_subsample(read_dataset(cfg.dataset_parquet), cfg.limit_dataset)

    print(f"Loading auxiliary datasets: {cfg.auxiliary_dataset_parquets}...")
    auxiliary_datasets = [
        maybe_subsample(read_dataset(filename), cfg.limit_auxiliary_dataset)
        for filename in cfg.auxiliary_dataset_parquets
    ]

    auxiliary_scenarios = None
    if cfg.auxiliary_scenario_parquet is not None:
        print(f"Loading auxiliary scenarios: {cfg.auxiliary_scenario_parquet}...")
        auxiliary_scenarios = maybe_subsample(
            read_dataset(cfg.auxiliary_scenario_parquet),
            cfg.limit_auxiliary_scenarios,
        )
    else:
        auxiliary_scenarios = pd.DataFrame(
            {k: pd.Series(dtype=object) for k in cfg.feature_keys}
            | {cv_name: pd.Series(dtype=float) for cv_name in cfg.control_variate_keys}
        )

    # load method
    method: MeanEstimator = hydra.utils.instantiate(cfg.method, _convert_="partial")

    # run estimation
    print(f"Using method: {method.__class__.__name__}")
    mean = method.estimate_mean(
        dataset,
        auxiliary_datasets,
        auxiliary_scenarios,
        cfg,
    )

    print(mean)
    interval = mean.confidence_interval(0.95)
    print(interval)
    print(f"Width: {interval[1] - interval[0]}")

    # Write results to JSON
    result = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "mean": float(mean.mean),
        "mean_var": float(mean.mean_var),
        "confidence_interval_95": list(interval),
        "ci_width": float(interval[1] - interval[0]),
        "diagnostic_info": mean.diagnostic_info,
    }
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_path = output_dir / "results.json"
    with open(output_path, "x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()
