| config | n | mean ± sd | closed | open | blank-image acc | grounding gap (real − blank) | per seed |
|---|---|---|---|---|---|---|---|
| nogaca | 8 | 0.6441 ± 0.0108 | 0.589 | 0.714 | 0.5987 | +0.0455 | 0.634, 0.643, 0.645, 0.656, 0.654, 0.654, 0.641, 0.625 |
| ng_fmftemp | 8 | 0.6480 ± 0.0130 | 0.591 | 0.720 | 0.5901 | +0.0579 | 0.650, 0.656, 0.623, 0.645, 0.652, 0.659, 0.636, 0.663 |
| ng_fmffix | 8 | 0.6475 ± 0.0110 | 0.593 | 0.716 | 0.6020 | +0.0455 | 0.645, 0.656, 0.661, 0.656, 0.632, 0.634, 0.654, 0.641 |
| ng_fp32_lr2e5 | 8 | 0.6328 ± 0.0088 | 0.604 | 0.669 | 0.6070 | +0.0258 | 0.639, 0.616, 0.630, 0.647, 0.634, 0.634, 0.630, 0.632 |
| ng_fp32_lr1e5 | 8 | 0.6095 ± 0.0200 | 0.562 | 0.669 | 0.5818 | +0.0277 | 0.590, 0.596, 0.614, 0.592, 0.592, 0.636, 0.639, 0.616 |

**ng_fmftemp − nogaca, paired by seed (n=8):** mean +0.0039, 95% CI [-0.0115, +0.0193], 4/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.016, +0.013, -0.022, -0.011, -0.002, +0.004, -0.004, +0.038

**ng_fmffix − nogaca, paired by seed (n=8):** mean +0.0033, 95% CI [-0.0099, +0.0166], 2/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.011, +0.013, +0.016, +0.000, -0.022, -0.020, +0.013, +0.016

**ng_fp32_lr2e5 − nogaca, paired by seed (n=8):** mean -0.0114, 95% CI [-0.0212, -0.0015], 6/8 seeds lower → LOWER than nogaca
per-seed diffs: +0.004, -0.027, -0.016, -0.009, -0.020, -0.020, -0.011, +0.007

**ng_fp32_lr1e5 − nogaca, paired by seed (n=8):** mean -0.0346, 95% CI [-0.0543, -0.0150], 8/8 seeds lower → LOWER than nogaca
per-seed diffs: -0.044, -0.047, -0.031, -0.064, -0.062, -0.018, -0.002, -0.009
