# MedFG-VQA inference hardware report

- checkpoint: `runs/seeds/v2_s0/last.pt` | precision **bf16** | compile False | config {'splice_mode': 'mask', 'vision_bf16': False, 'use_fmf': True, 'use_gaca': True, 'mp_shuffle_factor': 3}
- GPU: **NVIDIA RTX PRO 6000 Blackwell Server Edition** (95.0 GiB, driver 595.58.03, power limit 600.0 W) | torch 2.11.0+cu128 (CUDA 12.8) | transformers 5.25.0
- model load: 8.0 s | memory after load: 2.36 GiB | image tokens: 81 | KV cache: 40.0 KiB/token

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
| gen_bs1 | 97.3 / 136.9 / 213.6 | 18.25 | 121.6 / 276.5 | 100 / 2.9 | 7.6 | 22 | 17% | 129 | 16.97 | 2.43 | 22.5 / 0.04 |
| gen_bs4 | 152.8 / 223.6 / 321.2 | 20.98 | 186.7 / 389.8 | 100 / 2.9 | 17.0 | 48 | 21% | 153 | 8.99 | 2.51 | 63.0 / 0.14 |
| gen_bs16 | 495.2 / 709.2 / 846.1 | 21.47 | 550.2 / 925.5 | 100 / 2.8 | 23.8 | 66 | 19% | 152 | 6.34 | 2.94 | 139.0 / 0.54 |
| gen_bs64 | 2086.6 / 2156.7 / 2156.7 | 21.72 | 2108.0 / 2292.3 | 100 / 2.7 | 28.2 | 76 | 18% | 137 | 4.84 | 4.64 | 178.9 / 2.18 |
| fixed32_bs1 | 60.0 / 106.6 / 181.9 | 17.77 | 614.6 / 754.7 | 100 / 32.0 | 1.6 | 52 | 23% | 133 | 82.34 | 2.43 | 22.3 / 0.04 |

## Where batch-1 time-to-first-token goes (mean ms)

| stage | ms | share |
|---|---|---|
| CPU preprocess (image decode/resize + tokenise) | 62.37 | 64% |
| host→device copy | 0.33 | 0% |
| vision encoder (SigLIP2) | 13.20 | 13% |
| FMF | 0.67 | 1% |
| modality projector | 0.15 | 0% |
| GACA | 1.06 | 1% |
| LLM prefill + first token | 20.38 | 21% |
| **TTFT (mean)** | **98.16** | |

## MC scoring (accuracy-eval workload)

451 questions in 4.3 s → **106 questions/s**, GPU util 62% (bf16 acc 0.6253)

## Kernel profile (batch 1, 3 requests)

- 10939 CUDA kernels for 3 prefills + 3 decode steps (≈1823 kernels per forward pass); GPU kernel time 315.1 ms
- top kernels: `kernel_top.txt`; timeline: `trace_bs1.json` (open in https://ui.perfetto.dev)

Notes: TTFT = CPU preprocess + GPU work up to the first generated token (batch-level). TPOT = (E2E − TTFT)/(tokens_out − 1). FLOP/s are analytic estimates (2·params·tokens + attention). Energy = mean NVML power × window duration (whole-GPU, includes idle draw).
