## Test set: vqarad

| config | n | mean ± sd | closed | open | blank-image acc | grounding gap (real − blank) | per seed |
|---|---|---|---|---|---|---|---|
| v4compile | 8 | 0.6292 ± 0.0124 | 0.569 | 0.705 | 0.6025 | +0.0266 | 0.627, 0.639, 0.623, 0.610, 0.616, 0.647, 0.636, 0.634 |
| ng_ep8 | 8 | 0.6674 ± 0.0181 | 0.647 | 0.693 | 0.5765 | +0.0909 | 0.639, 0.676, 0.667, 0.645, 0.663, 0.683, 0.674, 0.692 |

**ng_ep8 − v4compile [vqarad], paired by seed (n=8):** mean +0.0382, 95% CI [+0.0272, +0.0493], 0/8 seeds lower → HIGHER than v4compile
per-seed diffs: +0.011, +0.038, +0.044, +0.035, +0.047, +0.035, +0.038, +0.058

