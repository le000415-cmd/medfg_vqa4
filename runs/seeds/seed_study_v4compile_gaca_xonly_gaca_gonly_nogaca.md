## Test set: vqarad

| config | n | mean ± sd | closed | open | blank-image acc | grounding gap (real − blank) | per seed |
|---|---|---|---|---|---|---|---|
| v4compile | 8 | 0.6330 ± 0.0136 | 0.576 | 0.705 | 0.6181 | +0.0150 | 0.621, 0.623, 0.659, 0.641, 0.645, 0.623, 0.625, 0.627 |
| gaca_xonly | 8 | 0.6397 ± 0.0351 | 0.604 | 0.685 | 0.5801 | +0.0596 | 0.659, 0.661, 0.654, 0.557, 0.636, 0.665, 0.647, 0.639 |
| gaca_gonly | 8 | 0.6353 ± 0.0128 | 0.570 | 0.717 | 0.5862 | +0.0491 | 0.627, 0.619, 0.643, 0.643, 0.634, 0.623, 0.659, 0.634 |
| nogaca | 8 | 0.6441 ± 0.0108 | 0.589 | 0.714 | 0.5987 | +0.0455 | 0.634, 0.643, 0.645, 0.656, 0.654, 0.654, 0.641, 0.625 |

**gaca_xonly − v4compile [vqarad], paired by seed (n=8):** mean +0.0067, 95% CI [-0.0280, +0.0413], 3/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.038, +0.038, -0.004, -0.084, -0.009, +0.042, +0.022, +0.011

**gaca_gonly − v4compile [vqarad], paired by seed (n=8):** mean +0.0022, 95% CI [-0.0102, +0.0146], 3/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.007, -0.004, -0.016, +0.002, -0.011, +0.000, +0.033, +0.007

**nogaca − v4compile [vqarad], paired by seed (n=8):** mean +0.0111, 95% CI [-0.0003, +0.0224], 2/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.013, +0.020, -0.013, +0.016, +0.009, +0.031, +0.016, -0.002

