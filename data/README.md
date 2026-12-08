# Prepared driving-study evaluation data

These ten Parquet tables support the two autonomous driving case studies in
Sections 5.1 and 5.2 of the paper. They contain scenario features and policy
evaluation measurements, so the experiments can run without training driving
policies or regenerating simulator rollouts. Git LFS stores the file contents
(about 582 MB total); see the [main README](../README.md) for download and run
instructions.

Paths in the table below are relative to `data/`.

| File | Role | Rows |
| --- | --- | --- |
| `geographic_transfer/target.parquet` | Target-policy evaluations in Germany | 52,576 |
| `geographic_transfer/source.parquet` | Auxiliary evaluations in the United States | 295,936 |
| `geographic_transfer/scenarios.parquet` | Additional German scenarios used without target metrics | 86,848 |
| `iterative_policy/target.parquet` | Current-policy evaluations | 200 |
| `iterative_policy/scenarios.parquet` | Additional current-policy scenarios used without closed-loop metrics | 257 |
| `iterative_policy/auxiliary_train{10,20,50,100,200}.parquet` | Five earlier policies, named by the number of training-data chunks used for each policy | 1,000 per file |

## Halos tutorial datasets

Seven additional tables for the Halos tutorial's direct-control-variate,
historical-policy, and geographic-transfer experiments are available in
[`tutorial/`](tutorial/README.md). These have their own schema and workflow; the
paper experiment presets above do not apply unchanged.
