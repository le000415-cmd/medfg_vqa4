## Test set: vqarad

| config | n | mean ± sd | closed | open | blank-image acc | grounding gap (real − blank) | per seed |
|---|---|---|---|---|---|---|---|
| nogaca | 8 | 0.6441 ± 0.0108 | 0.589 | 0.714 | 0.5987 | +0.0455 | 0.634, 0.643, 0.645, 0.656, 0.654, 0.654, 0.641, 0.625 |
| ng_ep4 | 8 | 0.6566 ± 0.0078 | 0.616 | 0.708 | 0.5904 | +0.0662 | 0.667, 0.652, 0.650, 0.661, 0.656, 0.652, 0.667, 0.647 |
| ng_ep8 | 8 | 0.6608 ± 0.0112 | 0.645 | 0.681 | 0.5779 | +0.0829 | 0.641, 0.661, 0.663, 0.656, 0.678, 0.672, 0.656, 0.659 |

**ng_ep4 − nogaca [vqarad], paired by seed (n=8):** mean +0.0125, 95% CI [+0.0016, +0.0233], 1/8 seeds lower → HIGHER than nogaca
per-seed diffs: +0.033, +0.009, +0.004, +0.004, +0.002, -0.002, +0.027, +0.022

**ng_ep8 − nogaca [vqarad], paired by seed (n=8):** mean +0.0166, 95% CI [+0.0082, +0.0251], 0/8 seeds lower → HIGHER than nogaca
per-seed diffs: +0.007, +0.018, +0.018, +0.000, +0.024, +0.018, +0.016, +0.033

