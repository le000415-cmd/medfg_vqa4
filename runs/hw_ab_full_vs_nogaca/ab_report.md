# A/B inference comparison (interleaved, same requests, batch 1, 100 batches, 16 forced tokens, bf16)

GPU NVIDIA RTX PRO 6000 Blackwell Server Edition | CPU load avg before/after (61.3251953125, 65.55322265625, 69.11279296875) / (75.62841796875, 68.7041015625, 69.94482421875) (128 cores) | CPU preprocessing (excluded from GPU numbers): p50 19.1 ms/batch

| model | params | GPU TTFT mean (ms) | TPOT mean (ms) | kernels / forward | h2d | vision | fmf | projector | gaca | first_token |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 809.2M | 34.39 | 17.75 | 1371 | 0.46 | 12.28 | 0.67 | 0.15 | 1.05 | 19.79 |
| nogaca | 802.7M | 33.61 | 17.87 | 1367 | 0.47 | 12.46 | 0.66 | 0.14 | 0.03 | 19.85 |

**nogaca − full** (paired per request):

| metric | diff (ms) | 95% CI | change | requests faster |
|---|---|---|---|---|
| gpu_ttft_ms | -0.773 | [-1.437, -0.110] | -2.2% | 60/100 |
| tpot_ms | +0.125 | [-0.196, +0.445] | +0.7% | 46/100 |
| decode_total_ms | +1.868 | [-2.936, +6.671] | +0.7% | 46/100 |
| h2d_ms | +0.012 | [-0.087, +0.112] | +2.7% | 49/100 |
| vision_ms | +0.182 | [-0.129, +0.494] | +1.5% | 41/100 |
| fmf_ms | -0.006 | [-0.028, +0.016] | -0.9% | 50/100 |
| projector_ms | -0.001 | [-0.005, +0.002] | -0.9% | 50/100 |
| gaca_ms | -1.024 | [-1.045, -1.004] | -97.4% | 100/100 |
| first_token_ms | +0.064 | [-0.304, +0.432] | +0.3% | 44/100 |
