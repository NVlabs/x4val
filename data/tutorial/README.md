# Halos Data Science tutorial data

These seven prepared Parquet tables support the
[Halos Data Science tutorial](https://github.com/NVIDIA/halos-safe/blob/main/docs/data-science.md#estimate-policy-metrics-with-x4val)
on direct control variates, historical-policy training, and US-to-Germany transfer.
They contain metrics from evaluating
[Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) (A2E) and earlier
policy checkpoints, as well as precomputed
[Halos Safety Reasoner](https://huggingface.co/nvidia/Halos-Safety-Reasoner) features.


File checksums are in [SHA256SUMS](SHA256SUMS).

## Layout

Paths below are relative to this directory. Every row identifies one clip;
paired tables also identify one scene window per row.
OL refers to open-loop evaluation, and CL refers to closed-loop evaluation.

| File | Rows | Role |
| --- | ---: | --- |
| `a2e/nominal/pairs.parquet` | 520 | A2E target, paired OL/CL evaluations |
| `a2e/nominal/unpaired_open_loop.parquet` | 24,947 | A2E on additional OL-only scenes |
| `older-policy-b/pairs.parquet` | 500 | Historical policy B (older A2E checkpoint)|
| `older-policy-c/pairs.parquet` | 500 | Historical policy C (another older A2E checkpoint) |
| `a2e/germany/pairs.parquet` | 504 | German A2E target |
| `a2e/germany/unpaired_open_loop.parquet` | 3,705 | Additional German target OL scenes |
| `a2e/us/pairs.parquet` | 760 | US Alpamayo 2 Edge evaluations for US-to-Germany transfer |

The paired and OL-only clips are disjoint within each target dataset. The
nominal and geographic experiments are separate selections; do not concatenate
their tables into a new population or assume all seven tables are disjoint.

## Column Definitions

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
last. All populations use the same PCA basis, computed using
10,000 fitting clips and 2,000 validation clips from a separate calibration set.
The fitted basis is not included here; these files already contain its outputs.

Additional columns retain mean/min/max reductions for OL TTC, collision kinetic
energy, and clearance at 1, 2, 3, 4, and 6.4 seconds. The tutorial selects only the
columns listed above.
