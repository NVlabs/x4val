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

## Run the driving studies from the paper

The prepared evaluation datasets are included through Git LFS. Download their
contents after cloning (a normal LFS-enabled clone does this automatically):

```bash
git lfs install
git lfs pull
```

Select an experiment preset using Hydra. For example:

```bash
# Paper Section 5.1: US auxiliary evaluations → Germany target FDE
uv run scripts/estimate_mean.py exp=geographic_transfer/x4val

# Paper Section 5.2: earlier policies → current-policy closed-loop performance
uv run scripts/estimate_mean.py exp=iterative_policy/x4val
```

### Single-seed experiments and plots

Run all methods once on CPU (seed 42) and generate the two driving-study plots:

```bash
uv run --extra plots scripts/reproduce_paper.py
```

The script runs the four geographic target-data sizes from Figure 2 and the
iterative-policy methods from Figure 4. It saves a 1×2 figure (`comparison.png`,
`.svg`, and `.pdf`), `summary.csv`, exact commands, logs, and per-case results
under `outputs/paper-seed42/`.

## Halos tutorial data

Prepared inputs for the Halos SAFE Open Workflows tutorial are in
[`data/tutorial`](data/tutorial/README.md), with download instructions, schemas,
and checksums. Use the matching workflows code for these experiments.

## Unit Tests

The tests create small synthetic Parquet fixtures and exercise all ten
study/method presets with short training budgets.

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
