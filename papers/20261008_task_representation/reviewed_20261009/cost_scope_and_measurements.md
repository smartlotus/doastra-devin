# Cost scope and measurements

FTE has 11,335,340 deployed parameters versus 266,551,074 for DDPM, a 23.52-fold parameter reduction (95.75% fewer). Warm p50 is 4.68–4.95 ms versus 1845.21 ms, giving observed generation-time ratios of 373.0–394.6×. These savings accompany lower task success.

| Model | Load (ms) | First call (ms) | Warm p50 / p95 (ms) | CUDA peak allocated / reserved (MiB; includes loading) |
|---|---:|---:|---:|---:|
| fte_6101 | 8745.13 | 1025.51 | 4.95 / 10.82 | 1022.3 / 1042.0 |
| fte_6102 | 7225.96 | 842.93 | 4.68 / 5.13 | 1022.3 / 1042.0 |
| hold | 0.01 | 0.31 | 0.01 / 0.02 | 0.0 / 0.0 |
| imagenet_finetuned_6101 | 551.77 | 765.44 | 3.17 / 5.66 | 103.8 / 128.0 |
| imagenet_finetuned_6102 | 585.38 | 814.49 | 3.63 / 7.12 | 103.8 / 128.0 |
| imagenet_frozen_6101 | 365.21 | 761.72 | 3.22 / 5.70 | 103.8 / 128.0 |
| imagenet_frozen_6102 | 374.55 | 742.61 | 3.17 / 5.92 | 103.8 / 128.0 |
| teacher | 7260.21 | 2783.00 | 1845.21 / 1854.90 | 1143.6 / 1248.0 |
