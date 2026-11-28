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
from omegaconf import OmegaConf

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "estimate_mean.py"
spec = importlib.util.spec_from_file_location("estimate_mean", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def configuration(experiment, method, data_dir):
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(SCRIPT.parent / "confs")):
        return hydra.compose(config_name="config", overrides=[
            f"exp={experiment}/{method}", f"data_dir={data_dir}",
        ])


def prepare_tables(cfg):
    rng = np.random.default_rng(42)

    def table(n):
        embedding = rng.normal(size=(n, 768)).astype(np.float32)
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

    def test_all_experiment_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for experiment, methods in [
                ("geographic_transfer", ["x4val", "x4val_mse", "simple_mc", "cppi", "cv_mcf"]),
                ("iterative_policy", ["x4val", "simple_mc", "cppi", "cv", "cv_mcf"]),
            ]:
                for method in methods:
                    with self.subTest(experiment=experiment, method=method):
                        cfg = configuration(experiment, method, root / "data")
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
                        result = self.run_config(cfg, root / f"{experiment}-{method}")
                        self.assertTrue(np.isfinite(result["mean"]))
                        self.assertGreaterEqual(result["mean_var"], 0)
                        self.assertFalse(result["config"]["auxiliary_datasets_in_dist"])
                        if method in ("cppi", "cv", "simple_mc"):
                            self.assertEqual(result["config"]["auxiliary_dataset_parquets"], [])

    def test_mc_mean_variance_and_count_or_fraction_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for experiment in ("geographic_transfer", "iterative_policy"):
                cfg = configuration(experiment, "simple_mc", root / "data")
                target = prepare_tables(cfg)
                result = self.run_config(cfg, root / experiment)
                self.assertAlmostEqual(result["mean"], target[cfg.metric_key].mean())
                self.assertAlmostEqual(result["mean_var"], target[cfg.metric_key].var(ddof=1) / len(target))
                for limit in (20, 0.25):
                    cfg.limit_dataset = limit
                    result = self.run_config(cfg, root / f"{experiment}-{limit}")
                    self.assertEqual(result["diagnostic_info"]["num_samples"], 20)

    def test_lfs_pointer_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "target.parquet"
            path.write_text("version https://git-lfs.github.com/spec/v1\n")
            with self.assertRaisesRegex(ValueError, "git lfs pull"):
                runner.read_dataset(str(path))

    def test_hydra_overrides_and_output_directory(self):
        result = subprocess.run([
            sys.executable, str(SCRIPT), "exp=geographic_transfer/cv_mcf",
            "data_dir=/tmp/custom-evaluation-data", "random_seed=7",
            "method.mcf_train_fraction=0.1", "method.learning_algorithm.lr=0.01",
            "--cfg", "job", "--resolve",
        ], check=True, capture_output=True, text=True)
        cfg = OmegaConf.create(result.stdout)
        self.assertEqual(cfg.method.mcf_train_fraction, 0.1)
        self.assertEqual(cfg.method.learning_algorithm.lr, 0.01)
        self.assertEqual(cfg.random_seed, 7)
        self.assertEqual(cfg.dataset_parquet, "/tmp/custom-evaluation-data/geographic_transfer/target.parquet")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration("iterative_policy", "simple_mc", root / "data")
            target = prepare_tables(cfg)
            subprocess.run([
                sys.executable, str(SCRIPT), "exp=iterative_policy/simple_mc",
                f"data_dir={root / 'data'}", f"hydra.run.dir={root / 'output'}",
            ], cwd=tmp, check=True, capture_output=True, text=True)
            result = json.loads((root / "output/results.json").read_text())
            self.assertAlmostEqual(result["mean"], target[cfg.metric_key].mean())


if __name__ == "__main__":
    unittest.main()
