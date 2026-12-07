## Test set: vqarad

| config | n | mean ± sd | closed | open | blank-image acc | grounding gap (real − blank) | per seed |
|---|---|---|---|---|---|---|---|
| v4compile | 8 | 0.6330 ± 0.0136 | 0.576 | 0.705 | 0.6181 | +0.0150 | 0.621, 0.623, 0.659, 0.641, 0.645, 0.623, 0.625, 0.627 |
| nogaca | 8 | 0.6441 ± 0.0108 | 0.589 | 0.714 | 0.5987 | +0.0455 | 0.634, 0.643, 0.645, 0.656, 0.654, 0.654, 0.641, 0.625 |
| j_full | 8 | 0.6350 ± 0.0138 | 0.570 | 0.716 | 0.5795 | +0.0554 | 0.634, 0.634, 0.661, 0.639, 0.614, 0.632, 0.623, 0.643 |
| j_nogaca | 8 | 0.6522 ± 0.0107 | 0.596 | 0.722 | 0.5585 | +0.0937 | 0.650, 0.661, 0.656, 0.639, 0.645, 0.672, 0.643, 0.652 |

**j_full − v4compile [vqarad], paired by seed (n=8):** mean +0.0019, 95% CI [-0.0105, +0.0144], 3/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.013, +0.011, +0.002, -0.002, -0.031, +0.009, -0.002, +0.016

**j_nogaca − nogaca [vqarad], paired by seed (n=8):** mean +0.0080, 95% CI [-0.0045, +0.0206], 2/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.016, +0.018, +0.011, -0.018, -0.009, +0.018, +0.002, +0.027

**j_nogaca − j_full [vqarad], paired by seed (n=8):** mean +0.0172, 95% CI [+0.0044, +0.0300], 1/8 seeds lower → HIGHER than j_full
per-seed diffs: +0.016, +0.027, -0.004, +0.000, +0.031, +0.040, +0.020, +0.009

**nogaca − v4compile [vqarad], paired by seed (n=8):** mean +0.0111, 95% CI [-0.0003, +0.0224], 2/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: +0.013, +0.020, -0.013, +0.016, +0.009, +0.031, +0.016, -0.002

## Test set: pathvqa

| config | n | mean ± sd | closed | open | blank-image acc | grounding gap (real − blank) | per seed |
|---|---|---|---|---|---|---|---|
| v4compile | 8 | 0.5078 ± 0.0439 | 0.517 | 0.498 | 0.4809 | +0.0269 | 0.549, 0.413, 0.513, 0.504, 0.499, 0.539, 0.497, 0.548 |
| nogaca | 8 | 0.4923 ± 0.0279 | 0.496 | 0.488 | 0.4773 | +0.0150 | 0.456, 0.483, 0.479, 0.505, 0.511, 0.501, 0.541, 0.462 |
| j_full | 8 | 0.8030 ± 0.0065 | 0.841 | 0.764 | 0.7061 | +0.0969 | 0.802, 0.806, 0.813, 0.809, 0.804, 0.797, 0.793, 0.800 |
| j_nogaca | 8 | 0.7906 ± 0.0061 | 0.810 | 0.771 | 0.6384 | +0.1523 | 0.788, 0.797, 0.790, 0.784, 0.795, 0.792, 0.781, 0.798 |

**j_full − v4compile [pathvqa], paired by seed (n=8):** mean +0.2953, 95% CI [+0.2569, +0.3336], 0/8 seeds lower → HIGHER than v4compile
per-seed diffs: +0.253, +0.393, +0.300, +0.305, +0.305, +0.258, +0.296, +0.252

**j_nogaca − nogaca [pathvqa], paired by seed (n=8):** mean +0.2984, 95% CI [+0.2720, +0.3247], 0/8 seeds lower → HIGHER than nogaca
per-seed diffs: +0.332, +0.314, +0.311, +0.279, +0.284, +0.291, +0.240, +0.336

**j_nogaca − j_full [pathvqa], paired by seed (n=8):** mean -0.0124, 95% CI [-0.0191, -0.0056], 8/8 seeds lower → LOWER than j_full
per-seed diffs: -0.014, -0.009, -0.023, -0.025, -0.009, -0.005, -0.012, -0.002

**nogaca − v4compile [pathvqa], paired by seed (n=8):** mean -0.0155, 95% CI [-0.0641, +0.0331], 4/8 seeds lower → no detectable difference (CI includes 0)
per-seed diffs: -0.093, +0.070, -0.034, +0.001, +0.012, -0.038, +0.044, -0.086

