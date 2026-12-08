# Halos X4Val tutorial data

These seven prepared Parquet tables support Codes 7–9 of the Halos SAFE Open
Workflows tutorial: direct control variates, historical-policy training, and
US-to-Germany transfer. They contain metrics and precomputed Safety Reasoner
features, so these statistical experiments do not require simulation, embedding
inference, or PCA fitting. They are separate from the paper datasets in
`data/geographic_transfer` and `data/iterative_policy`.

The tables are preserved unchanged from the reference experiment inputs,
including additional metrics for experimentation. Their total size is 16,082,341
bytes (about 16 MB). File checksums are in `SHA256SUMS`.

## Download and verify

From the X4Val repository root:

```bash
git lfs install
git lfs pull --include='data/tutorial/**/*.parquet' --exclude=''
(cd data/tutorial && sha256sum -c SHA256SUMS)
```

This requires a revision containing this dataset. Git LFS pointer files are not
Parquet data; retrieve the LFS payloads before use.

## Layout

Paths below are relative to this directory. Every row identifies one clip;
paired tables also identify one scene window per row.

| File | Rows | Role |
| --- | ---: | --- |
| `a2e/nominal/pairs.parquet` | 520 | Public A2E target, paired OL/CL evaluations for Codes 7 and 8 |
| `a2e/nominal/unpaired_open_loop.parquet` | 24,947 | Additional nominal target OL scenes |
| `older-policy-b/pairs.parquet` | 500 | Historical policy B (`ga_cr2`), auxiliary training for Code 8 |
| `older-policy-c/pairs.parquet` | 500 | Historical policy C (`row77`), auxiliary training for Code 8 |
| `a2e/germany/pairs.parquet` | 504 | German A2E target, paired evaluations for Code 9 |
| `a2e/germany/unpaired_open_loop.parquet` | 3,705 | Additional German target OL scenes |
| `a2e/us/pairs.parquet` | 760 | US A2E auxiliary training for Code 9 |

The paired and OL-only clips are disjoint within each target dataset. The
nominal and geographic experiments are separate selections; do not concatenate
their tables into a new population or assume all seven tables are disjoint.

## Tutorial columns

| Column | Meaning |
| --- | --- |
| `clip_id` | Clip identifier; not a predictor input |
| `timestamp_us` | Clip-relative reference time in microseconds, at the last OL observation |
| `pair_id`, `scene_window_id` | Paired-row and scene-window identifiers; paired tables only |
| `scenario_embedding` | 64-component PCA projection of a 4,096-dimensional Safety Reasoner embedding |
| `egomotion` | Three values: speed (m/s), longitudinal acceleration (m/s²), lateral acceleration (m/s²) |
| `open_loop_ttc_mean` | Mean hindsight TTC over OL observations, capped to [0, 10] seconds before averaging |
| `open_loop_clearance_6_4s_min` | Minimum obstacle clearance across OL observations' 6.4-second plans, capped to [0, 250] meters before reduction |
| `closed_loop_ttc` | Closed-loop minimum post-handover constant-velocity TTC, capped to [0, 10] seconds; paired tables only |
| `scenario_embedding_start_us`, `scenario_embedding_end_us` | Recorded embedding context bounds, in clip-relative microseconds |
| `egomotion_start_us`, `egomotion_end_us` | Recorded egomotion context bounds, in clip-relative microseconds |

The reference OL observation schedule is 3, 4, 5, 6, 7, 8, and 9 seconds.
Embeddings use the first OL observation as their reference; egomotion uses the
last. All populations use the same PCA basis. The PCA validation record reports
10,000 fitting clips and 2,000 validation clips from a separate calibration set.
The fitted basis is not included here; these files already contain its outputs.

Additional columns retain mean/min/max reductions for OL TTC, collision kinetic
energy, and clearance at 1, 2, 3, 4, and 6.4 seconds. The tutorial selects only the
columns listed above; retaining the other metrics does not add model inputs.

## Running the experiments

Use the matching tutorial and estimator code in
[NVlabs/halos-safe-open-platform](https://github.com/NVlabs/halos-safe-open-platform).
Set its `paths.tutorial_data_root` to the absolute path of this `data/tutorial`
directory. Keep the subdirectory names above when copying the files elsewhere.

Codes 7–9 use the workflows estimator and, for Codes 8 and 9, its three-member
ensemble. The reference workflow pins X4Val commit
`34b35910cba5e1197cd3e9f47ecfc0d352fe8300`. The ensemble uses four folds, split seed
42, initialization seeds 42/43/44, and 69 inputs: the 64 embedding components,
three egomotion values, and two OL metrics. Historical/US data are used for
training; the target population supplies the estimation samples.

The existing X4Val paper experiment presets select different metrics and feature
columns and must not be used unchanged with these tables. These files are
readable by the standalone X4Val loader with matching configuration, but the
workflows ensemble is required to reproduce that tutorial's reference setup.

This dataset commit supplies inputs only. End-to-end verification of the public
download and tutorial commands is a separate release check.
