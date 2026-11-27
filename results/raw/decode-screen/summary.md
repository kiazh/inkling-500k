| tag | n_cpu_moe | decode tok/s | steady tok/s | p50 ms | p95 ms | prefill tok/s | adapter note |
|---|---:|---:|---:|---:|---:|---:|---|
| spec-base-allgpu | 0 | 38.53 | 38.94 | 25.76 | 26.23 | 150.46 | |
| spec-ngram-mapk4v-allgpu | 0 | 38.34 | 38.81 | 25.81 | 26.51 | 150.51 | |
| spec-ngram-mod-allgpu | 0 | 38.3 | 38.76 | 25.81 | 26.34 | 150.04 | |
| spec-ngram-simple-allgpu | 0 | 38.15 | 38.61 | 25.91 | 26.5 | 150.59 | |
| spec-dspark3-allgpu | 0 | 30.54 | 12.67 | 0.0 | 80.99 | 149.41 | |
| spec-base-ncmoe14 | 14 | 13.7 | 13.8 | 72.37 | 78.05 | 99.4 | |
| spec-ngram-mapk4v-ncmoe14 | 14 | 13.63 | 13.63 | 72.99 | 75.84 | 99.29 | |
| spec-dspark3-ncmoe14 | 14 | 11.68 | 4.98 | 0.0 | 204.79 | 108.9 | |
| spec-dspark7-allgpu | 0 | 9.68 | 3.7 | 0.0 | 140.17 | 133.55 | |
