# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

"""Exercise the Hydra runner with small synthetic Parquet fixtures."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hydra
import numpy as np
import pandas as pd
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "estimate_mean.py"
spec = importlib.util.spec_from_file_location("estimate_mean", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def configuration(method, data_dir, *overrides):
    options = [
        f"method={method}", f"dataset_parquet={data_dir}/target.parquet", "metric_key=score",
        "feature_keys=[embedding,proxy]", "feature_dim=5", "control_variate_keys=[proxy]",
        f"auxiliary_scenario_parquet={data_dir}/scenarios.parquet",
        "auxiliary_datasets_in_dist=false",
    ]
    if method in ("x4val", "control_variates_with_mcf"):
        options.append(f"auxiliary_dataset_parquets=[{data_dir}/auxiliary.parquet]")
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(SCRIPT.parent / "confs")):
        return hydra.compose(config_name="config", overrides=[*options, *overrides])


def prepare_tables(cfg):
    rng = np.random.default_rng(42)

    def table(n):
        embedding = rng.normal(size=(n, 4)).astype(np.float32)
        df = pd.DataFrame({cfg.feature_keys[0]: list(embedding)})
        for key in cfg.feature_keys[1:]:
            df[key] = rng.normal(size=n)
        df[cfg.metric_key] = 3 + embedding[:, 0] + rng.normal(size=n)
        return df

    target = table(80)
    for path, df in [(cfg.dataset_parquet, target),
                     (cfg.auxiliary_scenario_parquet, table(96).drop(columns=cfg.metric_key))] + [
                         (p, table(80)) for p in cfg.auxiliary_dataset_parquets
                     ]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    return target


class EstimationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def run_config(self, cfg, output):
        output.mkdir(parents=True)
        runtime = SimpleNamespace(runtime=SimpleNamespace(output_dir=str(output)))
        with patch.object(runner.HydraConfig, "get", return_value=runtime):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                runner.main.__wrapped__(cfg)
        return json.loads((output / "results.json").read_text())

    def test_estimators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                ("simple_mc", []), ("cppi", []), ("control_variates", []),
                ("control_variates_with_mcf", []), ("x4val", []),
                ("x4val", ["method/learning_algorithm=meta_learning"]),
                ("x4val", ["method/learning_algorithm/loss=mse"]),
            ]
            for i, (method, overrides) in enumerate(cases):
                with self.subTest(method=method, overrides=overrides):
                    cfg = configuration(method, root / "data", *overrides)
                    prepare_tables(cfg)
                    if "learning_algorithm" in cfg.method:
                        algo = cfg.method.learning_algorithm
                        algo.device = "cpu"
                        algo.cache_dir = None
                        if "num_epochs" in algo:
                            algo.num_epochs = 1
                            algo.tasks_per_epoch = 2
                            algo.batch_size = 2
                        else:
                            algo.pretrain_epochs = 1
                            algo.train_epochs = 1
                            algo.dl_kwargs.num_workers = 0
                    result = self.run_config(cfg, root / f"run-{i}")
                    self.assertTrue(np.isfinite(result["mean"]))
                    self.assertGreaterEqual(result["mean_var"], 0)

    def test_mc_mean_variance_and_count_or_fraction_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration("simple_mc", root / "data")
            target = prepare_tables(cfg)
            result = self.run_config(cfg, root / "output")
            self.assertAlmostEqual(result["mean"], target[cfg.metric_key].mean())
            self.assertAlmostEqual(result["mean_var"], target[cfg.metric_key].var(ddof=1) / len(target))
            for limit in (20, 0.25):
                cfg.limit_dataset = limit
                result = self.run_config(cfg, root / f"limit-{limit}")
                self.assertEqual(result["diagnostic_info"]["num_samples"], 20)

    def test_cli_with_user_parquet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = pd.DataFrame({"my_metric": [1.0, 2.0, 6.0]})
            path = root / "evaluations.parquet"
            target.to_parquet(path)
            subprocess.run([
                sys.executable, str(SCRIPT), f"dataset_parquet={path}", "metric_key=my_metric",
                f"hydra.run.dir={root / 'output'}",
            ], cwd=tmp, check=True, capture_output=True, text=True)
            result = json.loads((root / "output/results.json").read_text())
            self.assertAlmostEqual(result["mean"], target.my_metric.mean())


if __name__ == "__main__":
    unittest.main()
