# Module diagnostics (8 checkpoints, 128 test questions)

LLM weights stored as: torch.bfloat16

## FMF

| metric | mean ± sd over checkpoints |
|---|---|
| alpha | 0.0856 ± 0.0033 |
| rel_change_out | 0.3455 ± 0.0223 |
| rel_change_low | 0.2997 ± 0.0000 |
| retrieval_entropy | 1.0000 ± 0.0000 |
| top1_weight | 0.1282 ± 0.0002 |
| uniform_weight | 0.1250 ± 0.0000 |
| top1_cos | 0.0514 ± 0.0038 |
| topk_cos_spread | 0.0399 ± 0.0021 |
| memory_used | 1.0000 ± 0.0000 |
| memory_offdiag_cos | 0.0003 ± 0.0000 |
| temperature | 1.0000 ± 0.0000 |
| topk | 8.0000 ± 0.0000 |
| memory_size | 64.0000 ± 0.0000 |

## GACA

| metric | mean ± sd over checkpoints |
|---|---|
| rel_change_xattn | 0.3502 ± 0.0975 |
| gate_mean | 0.4515 ± 0.0249 |
| gate_std | 0.4968 ± 0.0023 |
| rel_change_graph | 1.1212 ± 0.2262 |
