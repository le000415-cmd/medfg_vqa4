# MedFG-VQA inference hardware report

- checkpoint: `runs/seeds/nogaca_s0/last.pt` | precision **bf16** | compile False | config {'splice_mode': 'scatter', 'vision_bf16': False, 'use_fmf': True, 'use_gaca': False, 'mp_shuffle_factor': 3}
- GPU: **NVIDIA RTX PRO 6000 Blackwell Server Edition** (95.0 GiB, driver 595.58.03, power limit 600.0 W) | torch 2.11.0+cu128 (CUDA 12.8) | transformers 5.25.0
- model load: 6.1 s | memory after load: 2.34 GiB | image tokens: 81 | KV cache: 40.0 KiB/token

## Model size

| component | params | weights (GiB) |
|---|---|---|
| vision (frozen SigLIP2) | 428.2M | 1.595 |
| FMF | 2.7M | 0.010 |
| projector | 10.0M | 0.037 |
| GACA | 0.0M | 0.000 |
| LLM (SmolLM2) | 361.8M | 0.674 |
| **total** | **802.7M** | **2.316** |

## Latency & throughput (greedy generation, live image encoder)

| run | TTFT p50 / p90 / p99 (ms) | TPOT p50 (ms) | E2E p50 / p99 (ms) | tokens in / out (mean) | req/s | out tok/s | GPU util | power (W) | J/request | peak mem (GiB) | TFLOP/s prefill / decode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gen_bs1 | 105.3 / 127.6 / 184.1 | 19.07 | 134.1 / 291.4 | 100 / 3.0 | 7.0 | 21 | 16% | 130 | 18.53 | 2.39 | 21.1 / 0.04 |
| gen_bs4 | 342.6 / 384.0 / 501.1 | 23.64 | 373.6 / 573.5 | 100 / 2.8 | 9.7 | 27 | 11% | 121 | 12.35 | 2.49 | 62.0 / 0.12 |
| gen_bs16 | 618.1 / 877.8 / 953.9 | 19.98 | 654.7 / 1051.2 | 100 / 2.9 | 20.1 | 59 | 13% | 143 | 7.03 | 2.92 | 129.0 / 0.58 |
| gen_bs64 | 1758.7 / 1811.6 / 1811.6 | 19.40 | 1785.3 / 1956.3 | 100 / 2.8 | 31.7 | 90 | 22% | 161 | 5.05 | 4.62 | 172.8 / 2.36 |
| fixed32_bs1 | 58.5 / 101.8 / 125.5 | 17.11 | 601.0 / 691.3 | 100 / 32.0 | 1.7 | 53 | 24% | 135 | 81.23 | 2.39 | 23.7 / 0.04 |

## Where batch-1 time-to-first-token goes (mean ms)

| stage | ms | share |
|---|---|---|
| CPU preprocess (image decode/resize + tokenise) | 67.04 | 64% |
| host→device copy | 0.38 | 0% |
| vision encoder (SigLIP2) | 14.08 | 14% |
| FMF | 0.72 | 1% |
| modality projector | 0.16 | 0% |
| GACA | 0.03 | 0% |
| LLM prefill + first token | 21.71 | 21% |
| **TTFT (mean)** | **104.12** | |

## MC scoring (accuracy-eval workload)

451 questions in 3.9 s → **116 questions/s**, GPU util 68% (bf16 acc 0.6275)

## Kernel profile (batch 1, 3 requests)

- 10737 CUDA kernels for 3 prefills + 3 decode steps (≈1790 kernels per forward pass); GPU kernel time 319.3 ms
- top kernels: `kernel_top.txt`; timeline: `trace_bs1.json` (open in https://ui.perfetto.dev)

Notes: TTFT = CPU preprocess + GPU work up to the first generated token (batch-level). TPOT = (E2E − TTFT)/(tokens_out − 1). FLOP/s are analytic estimates (2·params·tokens + attention). Energy = mean NVML power × window duration (whole-GPU, includes idle draw).
