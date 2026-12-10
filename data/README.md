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

## Halos Data Science tutorial datasets

Seven additional tables in [`tutorial/`](tutorial/README.md) support the
[Halos Data Science tutorial](https://github.com/NVIDIA/halos-safe/blob/main/docs/data-science.md#estimate-policy-metrics-with-x4val)
examples on direct control variates, historical-policy training, and geographic
transfer. These tables have their own schema and workflow. The paper experiment
presets above do not apply. See the
[Halos SAFE Technical Blog](https://developer.nvidia.com/blog/how-to-evaluate-autonomous-vehicle-behavior-and-safety-performance-with-nvidia-halos-safe/)
for more details.
