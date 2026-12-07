| config | n | mean ± sd | per seed |
|---|---|---|---|
| v4compile | 8 | 0.6330 ± 0.0136 | 0.621, 0.623, 0.659, 0.641, 0.645, 0.623, 0.625, 0.627 |
| nofmf | 8 | 0.6139 ± 0.0188 | 0.625, 0.625, 0.608, 0.639, 0.605, 0.596, 0.630, 0.583 |
| nogaca | 8 | 0.6441 ± 0.0108 | 0.634, 0.643, 0.645, 0.656, 0.654, 0.654, 0.641, 0.625 |
| none | 8 | 0.6303 ± 0.0272 | 0.590, 0.588, 0.632, 0.647, 0.661, 0.634, 0.641, 0.650 |
| llmfp32 | 8 | 0.6120 ± 0.0191 | 0.608, 0.645, 0.634, 0.614, 0.610, 0.590, 0.594, 0.601 |

**nofmf − v4compile, paired by seed (n=8):** mean -0.0191, 95% CI [-0.0390, +0.0008], 5/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.004, +0.002, -0.051, -0.002, -0.040, -0.027, +0.004, -0.044

**nogaca − v4compile, paired by seed (n=8):** mean +0.0111, 95% CI [-0.0003, +0.0224], 2/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.013, +0.020, -0.013, +0.016, +0.009, +0.031, +0.016, -0.002

**none − v4compile, paired by seed (n=8):** mean -0.0028, 95% CI [-0.0227, +0.0172], 3/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: -0.031, -0.035, -0.027, +0.007, +0.016, +0.011, +0.016, +0.022

**llmfp32 − v4compile, paired by seed (n=8):** mean -0.0211, 95% CI [-0.0367, -0.0054], 7/8 seeds lower → LOWER than v4compile
per-seed diffs: -0.013, +0.022, -0.024, -0.027, -0.035, -0.033, -0.031, -0.027
