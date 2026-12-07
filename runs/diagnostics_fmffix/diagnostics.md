# Module diagnostics (8 checkpoints, 128 test questions)

LLM weights stored as: torch.bfloat16

## FMF

| metric | mean ± sd over checkpoints |
|---|---|
| alpha | 0.0691 ± 0.0050 |
| rel_change_out | 0.2996 ± 0.0209 |
| rel_change_low | 0.3040 ± 0.0021 |
| retrieval_entropy | 0.9626 ± 0.0084 |
| top1_weight | 0.2282 ± 0.0130 |
| uniform_weight | 0.1250 ± 0.0000 |
| top1_cos | 0.1022 ± 0.0105 |
| topk_cos_spread | 0.0730 ± 0.0073 |
| memory_used | 1.0000 ± 0.0000 |
| memory_offdiag_cos | 0.0032 ± 0.0006 |
| temperature | 0.0726 ± 0.0007 |
| topk | 8.0000 ± 0.0000 |
| memory_size | 64.0000 ± 0.0000 |
| retrieved_norm_ratio | 0.3996 ± 0.0087 |
