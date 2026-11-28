# X4Val

Code for **X4Val: Learning Neural Surrogates for Variance-Reduced Policy
Evaluation**. For more information, please see the [paper](https://arxiv.org/abs/2606.05159).


## Installation

Use Python 3.12 or newer:

```bash
uv sync --locked
uv run scripts/estimate_mean.py --help
```

Alternatively, install the package with `pip install -e .` and run the script
with `python scripts/estimate_mean.py` from this checkout.

## Try X4Val with synthetic data

This release provides the estimators and a synthetic example. The driving-study
datasets from the paper are excluded.

From the repository root, generate a small example and run X4Val on CPU:

```bash
uv run scripts/make_synthetic_data.py
uv run scripts/estimate_mean.py --config-name synthetic
```

The generator creates three tables under `outputs/synthetic-data/`. The target
table contains measured scores, the auxiliary table contains scores from a
related policy, and the scenario table contains features for additional draws
from the target population. The target score has a known population mean of 3.
The runner prints its estimate and 95% confidence interval and writes them to
`results.json` in the Hydra run directory under `outputs/`.

## Estimate a metric on your own data

Supply a Parquet table with one row per evaluation. For a Monte Carlo baseline,
give the runner the path and the name of the numeric metric column:

```bash
uv run scripts/estimate_mean.py dataset_parquet=/path/to/target.parquet metric_key=score
```

For X4Val, adapt [the synthetic configuration](scripts/confs/synthetic.yaml)
to your inputs. Set `feature_keys` to the predictor columns and `feature_dim`
to their total width after concatenation (one per scalar, or the length of a
fixed-width vector). Supply those features and the measured metric in both the
target and auxiliary evaluation tables. The additional scenario table needs
the features and any configured control variates. Set
`auxiliary_datasets_in_dist: true` only when the auxiliary scenarios are drawn
from the target scenario distribution and can also contribute to estimation.

## Tests

```bash
uv run --extra test pytest
```

## License

This code is made available under the NVIDIA Source Code License (1-way commercial).
See [LICENSE.txt](LICENSE.txt) for the terms.

## Citation

```bibtex
@misc{luo2026x4val,
  title = {{X4Val}: Learning Neural Surrogates for Variance-Reduced Policy Evaluation},
  author = {Rachel Luo and Michael Watson and Apoorva Sharma and Heng Yang and Han Qi and Edward Schmerling and Sushant Veer and Boris Ivanovic and Marco Pavone},
  year = {2026},
  eprint = {2606.05159},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2606.05159},
}
```
