# MedFG-VQA inference hardware report

- checkpoint: `runs/seeds/v4compile_s0/last.pt` | precision **bf16** | compile False | config {'splice_mode': 'scatter', 'vision_bf16': False, 'use_fmf': True, 'use_gaca': True, 'mp_shuffle_factor': 3}
- GPU: **NVIDIA RTX PRO 6000 Blackwell Server Edition** (95.0 GiB, driver 595.58.03, power limit 600.0 W) | torch 2.11.0+cu128 (CUDA 12.8) | transformers 5.25.0
- model load: 6.4 s | memory after load: 2.36 GiB | image tokens: 81 | KV cache: 40.0 KiB/token

## Model size

| component | params | weights (GiB) |
|---|---|---|
| vision (frozen SigLIP2) | 428.2M | 1.595 |
| FMF | 2.7M | 0.010 |
| projector | 10.0M | 0.037 |
| GACA | 6.5M | 0.024 |
| LLM (SmolLM2) | 361.8M | 0.674 |
| **total** | **809.2M** | **2.340** |

## Latency & throughput (greedy generation, live image encoder)

| run | TTFT p50 / p90 / p99 (ms) | TPOT p50 (ms) | E2E p50 / p99 (ms) | tokens in / out (mean) | req/s | out tok/s | GPU util | power (W) | J/request | peak mem (GiB) | TFLOP/s prefill / decode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gen_bs1 | 52.5 / 66.5 / 106.1 | 16.46 | 75.2 / 170.5 | 100 / 2.9 | 11.6 | 33 | 26% | 154 | 13.26 | 2.43 | 24.0 / 0.04 |
| gen_bs4 | 121.0 / 149.0 / 185.2 | 19.20 | 149.2 / 278.6 | 100 / 2.9 | 20.7 | 60 | 27% | 156 | 7.54 | 2.51 | 68.4 / 0.15 |
| gen_bs16 | 405.0 / 473.6 / 491.7 | 19.92 | 443.7 / 578.4 | 100 / 2.8 | 28.6 | 81 | 22% | 169 | 5.88 | 2.94 | 140.1 / 0.55 |
| gen_bs64 | 1633.0 / 2184.9 / 2184.9 | 22.38 | 1655.4 / 2304.2 | 100 / 2.9 | 28.6 | 83 | 21% | 153 | 5.29 | 4.64 | 174.3 / 2.17 |
| fixed32_bs1 | 59.8 / 104.2 / 136.5 | 18.29 | 629.3 / 771.7 | 100 / 32.0 | 1.6 | 51 | 22% | 136 | 85.91 | 2.43 | 22.3 / 0.04 |

## Where batch-1 time-to-first-token goes (mean ms)

| stage | ms | share |
|---|---|---|
| CPU preprocess (image decode/resize + tokenise) | 19.95 | 37% |
| host→device copy | 0.26 | 0% |
| vision encoder (SigLIP2) | 12.21 | 23% |
| FMF | 0.63 | 1% |
| modality projector | 0.14 | 0% |
| GACA | 0.98 | 2% |
| LLM prefill + first token | 19.26 | 36% |
| **TTFT (mean)** | **53.43** | |

## MC scoring (accuracy-eval workload)

451 questions in 4.3 s → **105 questions/s**, GPU util 64% (bf16 acc 0.6341)

## Kernel profile (batch 1, 3 requests)

- 10924 CUDA kernels for 3 prefills + 3 decode steps (≈1821 kernels per forward pass); GPU kernel time 316.3 ms
- top kernels: `kernel_top.txt`; timeline: `trace_bs1.json` (open in https://ui.perfetto.dev)

Notes: TTFT = CPU preprocess + GPU work up to the first generated token (batch-level). TPOT = (E2E − TTFT)/(tokens_out − 1). FLOP/s are analytic estimates (2·params·tokens + attention). Energy = mean NVML power × window duration (whole-GPU, includes idle draw).
