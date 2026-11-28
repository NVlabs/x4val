# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

"""Check the sample plotting workflow using tabulated results, without training."""

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import hydra
from omegaconf import OmegaConf
from x4val.conf import register_configs

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_paper.py"
spec = importlib.util.spec_from_file_location("reproduce_paper", SCRIPT)
sample = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sample)


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Install the plots extra")
class PaperSampleTests(unittest.TestCase):
    def write_results(self, output):
        register_configs()
        factors = {"simple_mc": 1, "cppi": .8, "cv": .7, "cv_mcf": .65, "x4val": .5, "x4val_mse": .55}
        with hydra.initialize_config_dir(version_base="1.3", config_dir=str(sample.ROOT / "scripts/confs")):
            for study, method, fraction in sample.cases():
                directory = sample.case_directory(output, study, method, fraction)
                options = sample.overrides(study, method, fraction, directory, output / "missing-data", 42)
                cfg = OmegaConf.to_container(hydra.compose(config_name="config", overrides=options), resolve=True)
                n = round(1000 * fraction) if fraction is not None else 200
                variance = (2 if fraction is not None else 3) / n * factors[method]
                directory.mkdir(parents=True)
                (directory / "results.json").write_text(json.dumps({
                    "config": cfg, "mean": 2., "mean_var": variance, "ci_width": .2,
                    "diagnostic_info": {"num_samples": n},
                }))

    def test_plot_only_creates_two_study_plots_and_correct_reductions(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            self.write_results(output)
            process = subprocess.run([sys.executable, str(SCRIPT), "--plot-only", "--output-dir", tmp],
                                     check=True, capture_output=True, text=True)
            self.assertEqual(process.stdout.count("Reusing"), 25)
            for suffix in ("png", "svg", "pdf"):
                self.assertGreater((output / f"comparison.{suffix}").stat().st_size, 1000)
            with (output / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 25)
            reductions = {"simple_mc": 0, "cppi": 20, "cv": 30, "cv_mcf": 35, "x4val": 50, "x4val_mse": 45}
            for row in rows:
                self.assertAlmostEqual(float(row["variance_reduction_percent"]), reductions[row["method"]])
            self.assertFalse((output / "missing-data").exists())

    def test_rejects_stale_cppi_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            self.write_results(output)
            path = sample.case_directory(output, "geographic_transfer", "cppi", .1) / "results.json"
            result = json.loads(path.read_text())
            result["config"]["method"]["learning_algorithm"]["loss"]["_target_"] = "x4val.learning.neural.MSELoss"
            path.write_text(json.dumps(result))
            process = subprocess.run([sys.executable, str(SCRIPT), "--plot-only", "--output-dir", tmp],
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, 2)
            self.assertIn("Configuration mismatch", process.stderr)
            self.assertNotIn("Running", process.stdout)

    def test_missing_results_do_not_start_training_in_plot_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            process = subprocess.run([sys.executable, str(SCRIPT), "--plot-only", "--output-dir", tmp],
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, 2)
            self.assertIn("Missing result", process.stderr)
            self.assertNotIn("Running", process.stdout)


if __name__ == "__main__":
    unittest.main()
