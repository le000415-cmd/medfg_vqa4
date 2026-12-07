## Part 1: training throughput (100 steps, no eval)

| variant | s/step | samples/s | speed-up vs A | GPU util | peak GiB | lm loss @ step 100 |
|---|---|---|---|---|---|---|
| A_v2_baseline | 0.161 | 102 | 1.00x | 67% | 7.9 | 2.4969 |
| C_v3_scatter | 0.142 | 113 | 1.10x | 66% | 7.9 | 2.4969 |
| D_v4_default | 0.079 | 202 | 1.97x | 68% | 10.6 | 2.4595 |
| E_compile | 0.051 | 312 | 3.05x | 77% | 11.1 | 2.6103 |
| F_bs64 | 0.138 | 463 | 4.52x | 80% | 22.4 | n/a (bs64: 1.9079 @ 50) |
| G_bs64_compile | 0.137 | 467 | 4.56x | 82% | 24.2 | n/a (bs64: 2.0234 @ 50) |
| H_no_hub_kernels | 0.086 | 192 | 1.88x | 71% | 11.1 | 2.5859 |

## Part 2: full run (2 epochs + evals every 50 steps)

| run | wall time | train time | eval time | best acc | final eval groups |
|---|---|---|---|---|---|
| FULL_v2 | 133s (in-loop 125s) | 34s | 85s (5 evals) | 0.6341 | {'closed': 0.5737051792828686, 'open': 0.71} |
| FULL_v4 | 50s (in-loop 29s) | 17s | 6s (5 evals) | 0.5965 | {'closed': 0.5338645418326693, 'open': 0.675} |

End-to-end speed-up (whole process incl. model loading): 2.66x
