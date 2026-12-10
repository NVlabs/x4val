# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

"""Run one CPU seed of the driving studies and plot the measured results."""

import argparse
import copy
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import hydra
from omegaconf import OmegaConf

from x4val.conf import register_configs

ROOT = Path(__file__).resolve().parents[1]
ESTIMATE = ROOT / "scripts" / "estimate_mean.py"
GEOGRAPHIC_METHODS = ("simple_mc", "cppi", "cv_mcf", "x4val", "x4val_mse")
ITERATIVE_METHODS = ("simple_mc", "cv", "cppi", "cv_mcf", "x4val")
FRACTIONS = (0.1, 0.2, 0.5, 1.0)
CPU_BOOTSTRAP = """import runpy, sys, torch
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def cases():
    for fraction in FRACTIONS:
        for method in GEOGRAPHIC_METHODS:
            yield "geographic_transfer", method, fraction
    for method in ITERATIVE_METHODS:
        yield "iterative_policy", method, None


def case_directory(output, study, method, fraction):
    directory = output / study / method
    return directory / f"fraction-{fraction}" if fraction is not None else directory


def overrides(study, method, fraction, directory, data_dir, seed):
    args = [
        f"exp={study}/{method}", f"random_seed={seed}",
        f"data_dir={json.dumps(str(data_dir))}",
        f"limit_dataset={fraction if fraction is not None else 'null'}",
        f"hydra.run.dir={json.dumps(str(directory))}", "hydra.job.chdir=false",
    ]
    if method not in ("simple_mc", "cv"):
        args += ["method.learning_algorithm.device=cpu",
                 f"method.learning_algorithm.cache_dir={json.dumps(str(directory / 'model-cache'))}"]
        if (study, method) != ("iterative_policy", "x4val"):
            args.append("method.learning_algorithm.dl_kwargs.num_workers=0")
    return args


def scientific_config(cfg, plot_only=False):
    """Compare presets independently of cache location and path spelling."""
    cfg = copy.deepcopy(cfg)
    for key in ("data_dir", "dataset_parquet", "auxiliary_scenario_parquet"):
        if plot_only:
            cfg.pop(key, None)
        elif cfg.get(key) is not None:
            cfg[key] = str((ROOT / cfg[key]).resolve())
    if plot_only:
        cfg.pop("auxiliary_dataset_parquets", None)
    else:
        cfg["auxiliary_dataset_parquets"] = [
            str((ROOT / p).resolve()) for p in cfg["auxiliary_dataset_parquets"]
        ]
    algo = cfg["method"].get("learning_algorithm")
    if algo is not None and algo.get("cache_dir") is not None:
        algo["cache_dir"] = "<enabled>"
    return cfg


def plotting(output):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(output / ".cache"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValueError("Install plotting dependencies with: uv sync --extra plots") from exc
    return plt


def summarize(records):
    baselines = {(study, fraction): result
                 for study, method, fraction, result in records if method == "simple_mc"}
    rows = []
    for study, method, fraction, result in records:
        variance = result["mean_var"]
        baseline = baselines[study, fraction]
        if not baseline["mean_var"] > 0 or not variance >= 0:
            raise ValueError(f"Invalid variance for {study}/{method}")
        rows.append({"study": study, "method": method, "target_fraction": fraction,
                     "target_rows": baseline["diagnostic_info"]["num_samples"],
                     "seed": result["config"]["random_seed"], "mean": result["mean"],
                     "mean_var": variance, "variance_reduction_percent": 100 * (1 - variance / baseline["mean_var"]),
                     "ci_width": result["ci_width"]})
    return rows


def plot_results(rows, output, seed, plt):
    colors = {"cppi": "#4c72b0", "cv": "#438080", "cv_mcf": "#dd8500",
              "x4val": "#55a868", "x4val_mse": "#9dc9e0"}
    labels = {"cppi": "CPPI", "cv": "CV", "cv_mcf": "CV-MCF",
              "x4val": "X4Val", "x4val_mse": "X4Val (MSE)"}
    values = {(r["study"], r["method"], r["target_fraction"]): r["variance_reduction_percent"]
              for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    width = .19
    for index, method in enumerate(GEOGRAPHIC_METHODS[1:]):
        positions = [x + (index - 1.5) * width for x in range(len(FRACTIONS))]
        axes[0].bar(positions, [values["geographic_transfer", method, f] for f in FRACTIONS],
                    width, label=labels[method], color=colors[method])
    counts = {r["target_fraction"]: r["target_rows"] for r in rows if r["study"] == "geographic_transfer"}
    axes[0].set_xticks(range(4), [f"{counts[f]:,}" for f in FRACTIONS])
    axes[0].set_xlabel("Target-domain dataset size")
    axes[0].set_title("Geographic transfer")
    axes[0].legend(fontsize=9, loc="upper center", ncol=4)
    geo_values = [r["variance_reduction_percent"] for r in rows if r["study"] == "geographic_transfer"]
    low, high = min(0, min(geo_values)), max(0, max(geo_values))
    axes[0].set_ylim(low, high + max(1, .22 * (high - low)))
    methods = ("cppi", "cv", "cv_mcf", "x4val")
    axes[1].bar([labels[m] for m in methods], [values["iterative_policy", m, None] for m in methods],
                color=[colors[m] for m in methods])
    axes[1].set_title("Iterative policy development")
    for ax in axes:
        ax.axhline(0, color="#888888", linewidth=.7)
        ax.set_ylabel("Variance reduction vs Simple MC (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.15)
    fig.suptitle(f"Single-seed driving experiments — CPU, seed {seed}")
    fig.tight_layout()
    for extension in ("png", "svg", "pdf"):
        fig.savefig(output / f"comparison.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Default: outputs/paper-seed<seed>")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--plot-only", action="store_true", help="Plot compatible existing results without training")
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / f"paper-seed{args.seed}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        plt = plotting(output)  # Check this dependency before starting expensive fits.
        register_configs()
        planned = []
        with hydra.initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "scripts/confs")):
            for study, method, fraction in cases():
                directory = case_directory(output, study, method, fraction)
                options = overrides(study, method, fraction, directory, args.data_dir.resolve(), args.seed)
                expected = OmegaConf.to_container(hydra.compose(config_name="config", overrides=options), resolve=True)
                result_path = directory / "results.json"
                result = json.loads(result_path.read_text()) if result_path.exists() else None
                if result is not None:
                    if scientific_config(result["config"], args.plot_only) != scientific_config(expected, args.plot_only):
                        raise ValueError(f"Configuration mismatch: {result_path}. Choose a fresh --output-dir.")
                elif args.plot_only:
                    raise ValueError(f"Missing result: {result_path}. Run without --plot-only first.")
                command = [sys.executable, "-u", "-c", CPU_BOOTSTRAP, str(ESTIMATE), *options]
                planned.append((study, method, fraction, directory, command, result))
        controls = {"PYTHONHASHSEED": str(args.seed), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                    "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4"}
        if not args.plot_only:
            manifest = {"seed": args.seed, "cpu_controls": controls,
                        "torch_threads": 4, "torch_interop_threads": 1,
                        "deterministic_algorithms": True,
                        "packages": {name: importlib.metadata.version(name) for name in
                                     ("x4val", "numpy", "pandas", "torch", "scipy", "scikit-learn", "hydra-core", "pyarrow", "matplotlib")},
                        "cases": [{"study": study, "method": method, "fraction": fraction,
                                   "directory": str(directory), "argv": command,
                                   "reused": result is not None}
                                  for study, method, fraction, directory, command, result in planned]}
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            with (output / "commands.sh").open("w") as stream:
                stream.write("#!/usr/bin/env bash\nset -euo pipefail\n"
                             "# Case commands; manifest.json identifies reused results.\ncd " + shlex.quote(str(ROOT)) + "\n")
                for _, _, _, directory, command, _ in planned:
                    stream.write("mkdir -p " + shlex.quote(str(directory)) + "\n")
                    stream.write("env " + " ".join(shlex.quote(k + "=" + v) for k, v in controls.items())
                                 + " " + shlex.join(command) + " > " + shlex.quote(str(directory / "run.log")) + " 2>&1\n")
        records = []
        for index, (study, method, fraction, directory, command, result) in enumerate(planned, 1):
            label = f"{study}/{method}" + (f" fraction={fraction}" if fraction is not None else "")
            print(f"[{index}/{len(planned)}] {'Reusing' if result is not None else 'Running'} {label}", flush=True)
            if result is None:
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / "run.log").open("w") as log:
                    process = subprocess.run(command, cwd=ROOT, env={**os.environ, **controls},
                                             stdout=log, stderr=subprocess.STDOUT)
                if process.returncode:
                    raise ValueError(f"Experiment failed; see {directory / 'run.log'}")
                result = json.loads((directory / "results.json").read_text())
            records.append((study, method, fraction, result))
        rows = summarize(records)
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        plot_results(rows, output, args.seed, plt)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Plots and summary: {output}")


if __name__ == "__main__":
    main()
