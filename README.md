# MedFG-VQA — unofficial re-implementation

Unofficial PyTorch re-implementation of *MedFG-VQA: Low-Frequency Memory and Graph Attention for Lightweight Medical VQA* (Gu et al., CVPR 2026). It was written from the paper alone, because the official repo (NUST-Machine-Intelligence-Laboratory/MedFG) hasn't released code yet.

```
image ─► SigLIP2-so400m (frozen, 729×1152)
      ─► FMF  (DCT over channels, low half queries a 64×576 memory bank)
      ─► Modality Projector (pixel-shuffle ×3 → 81 tokens, linear → 960)
      ─► GACA (image→question cross-attn  +  KNN-graph GCN  +  gate)
      ─► spliced into SmolLM2-360M-Instruct prompt ─► answer
loss = CE(answer tokens) + 0.5 · L_div(memory)
```

## Layout
| file | what |
|---|---|
| `medfg/modules.py` | `FreqMemoryFusion`, `GraphAwareCrossAttention`, DCT matrix, KNN adjacency |
| `medfg/model.py` | full model, modality projector, per-module LR groups, save/load |
| `medfg/data.py` | JSONL datasets, collator (left padding, image-token splicing), MC builder |
| `train.py` | single-GPU / `torchrun` DDP training, bf16, cosine LR, ablation flags |
| `evaluate.py` | multiple-choice accuracy (letter-logit scoring) + free-text generation |
| `scripts/prepare_hf_vqa.py` | VQA-RAD / PathVQA / SLAKE → JSONL + MC test set (paper protocol) |
| `scripts/generate_synmedvqa.py` | GPT-4o pipeline to rebuild a SynMedVQA-style dataset |
| `tests/test_smoke.py` | CPU tests with tiny random backbones |

## Quick start
```bash
pip install torch transformers pillow datasets   # + openai for data generation
python tests/test_smoke.py                       # sanity check, CPU, ~1 min

python scripts/prepare_hf_vqa.py --dataset vqa-rad --out data/vqarad
python train.py --train data/vqarad/train.jsonl --val data/vqarad/test_mc.jsonl \
                --out runs/vqarad --batch_size 16 --eval_every 200
python evaluate.py --ckpt runs/vqarad/best.pt --mc data/vqarad/test_mc.jsonl

# ablations (Tables 4–5)
python train.py ... --no_fmf --no_gaca      # baseline (≈ nanoVLM)
python train.py ... --fmf_transform fft     # DCT vs FFT vs none
python train.py ... --no_graph              # GACA vs plain cross-attention
python train.py ... --memory_size 128
```
SynMedVQA (2.06M QA pairs) isn't public. To rebuild it: download the 11 source datasets with the BiomedCoOp splits, write a `labels.csv` (`image,modality,category`), then run `scripts/generate_synmedvqa.py`.

## Speed (v4): same model, faster runs
None of these change the model. Each has a switch, so its effect can be measured (`bash bench.sh`):

| Speed-up | Default | Switch | Measured (bench run 3) |
|---|---|---|---|
| Cache frozen SigLIP features (each unique image encoded once; falls back to the live encoder above `--cache_max_gib`) | **on** | `--no_cache_vision` | **1.78× training** |
| Likelihood eval runs image + FMF + GACA once per question | **on** | `--mode likelihood_naive` | **4.9× eval** |
| Scatter image-token splice (no CPU-GPU sync) | on | `--splice_mask` | ≈ neutral, numerically exact |
| Token counting on the CPU; one GPU sync per log window | on | – | – |
| Frozen SigLIP stored in bf16 | off | `--vision_bf16` | 0.89× (slower), −0.8 GiB |
| `torch.compile` on the LLM (sets `USE_HUB_KERNELS=0`, because the Liger hub kernels break Dynamo) | off | `--compile --pad_to 32` | failed in v3; fixed in v4 |

The training shuffle uses its own seeded generator, so turning the cache on or off doesn't change the data order (`tests/test_smoke.py` checks that cached and live training losses are identical).

## Inference hardware benchmark
`profile_inference.py --ckpt <run>/last.pt --out runs/hw_<name>` measures greedy generation with the live image encoder:
- TTFT, TPOT and end-to-end latency (p50/p90/p99), plus the per-stage TTFT breakdown (CPU preprocess, H2D, SigLIP, FMF, projector, GACA, prefill).
- Tokens in/out, and a batch-size sweep (req/s, output tok/s).
- GPU utilisation, power and energy per request (NVML; `pip install nvidia-ml-py`), peak memory, KV-cache bytes/token, and achieved TFLOP/s (and MFU with `--peak_tflops`).
- MC-scoring throughput and a kernel-level trace (`trace_bs1.json`, open in Perfetto).

Writes `report.md` + `results.json` + per-request JSONL. Run the same command on any later model to compare.

## Things the paper doesn't specify (my choices are marked `[assumed]` in `config.py`)
- **DCT axis.** The memory is N × D/2, so the DCT has to run along the **channel** dimension, with "low frequency" being the first D/2 coefficients.
- **top-k** for memory retrieval = 8. **KNN k** = 8. **GACA heads** = 8.
- **FMF placement:** on the raw SigLIP features, before the projector. **GACA:** after the projector, in LLM space.
- **GACA text features** = LLM token embeddings of the **question only**. If the answer tokens were included, image tokens could attend to them and leak the label during training.
- **Residual inside GACA** (`I_attn = I + CA(I,T)`), and α initialised to 0.1 so FMF starts close to identity.
- **Diversity loss** uses L2-normalised memory vectors. Without that, the loss can be minimised by shrinking the vector norms.
- Pixel-shuffle factor 3 (729 → 81 tokens). Softmax temperature 1 (as written in the paper).

## Inconsistencies in the paper worth knowing about
1. **Table 5a vs. text.** The table gives DCT = 0.6441 and FFT = 0.5585, but the text says "FFT achieves the best performance with 0.6441". The table (and the method section) support DCT, so DCT is the default here.
2. **λ is used for two different things.** Eq. 1 uses it as the memory-fusion weight (fixed at 0.7), and Eq. 7 uses it as the diversity-loss weight (Table 4c, best at 0.5). I use 0.7 for fusion and 0.5 for the loss.
3. **Table 4a / 4b look unstable.** One single-module row scores 0.417, and memory size 128 drops to 0.277, both far below the 0.627 baseline. That points to training instability rather than a real effect, so run a few seeds before trusting small differences.
4. **Parameter counts** in Table 3 (LLM 412M, "vision" 316M) don't match SigLIP2-so400m (~400M) + SmolLM2-360M.

---
## Core ideas, in short
1. **Small model + lots of domain data.** A ~0.8B VLM (nanoVLM-style: SigLIP2 + SmolLM2) trained on 2M GPT-4o-generated medical QA pairs competes with 4–7B general VLMs. Most of the gain probably comes from the data.
2. **FMF (global prior).** Low-frequency DCT coefficients carry coarse, global structure. A small learnable memory of "typical global patterns" is retrieved by cosine similarity and blended into them. In effect it's a learned codebook that denoises and regularises global features. A diversity loss keeps the memory entries from collapsing into each other.
3. **GACA (question-conditioned local structure).** Image tokens first attend to the question, which makes them question-aware. A KNN graph over the image tokens then lets similar patches share information through one GCN layer. A learned gate decides, per channel, how much graph-smoothed signal to keep.
4. **Evaluation.** Open questions are turned into multiple choice (the reference answer plus distractors sampled from the training answers), so accuracy is cheap and unambiguous.

## Ideas for improving speed/accuracy (good next experiments)
**Already implemented**
- FMF uses a precomputed DCT matrix (a single GEMM, tensor-core friendly). The IDCT only touches the changed low band: `X_rec = X + ΔF_low · C[:D/2]`. This is exactly equal to the full IDCT (there's a test) and uses half the FLOPs.
- GACA uses `F.scaled_dot_product_attention`, which gets Flash/mem-efficient kernels on GPU. Image tokens are reduced 9× *before* GACA, so the KNN graph is only 81×81.
- MC evaluation does one forward pass and reads the letter logits, with no generation.

**To try**
- *Runtime:* cache the frozen SigLIP features to disk once. The encoder is ~half the FLOPs and identical every epoch, so this can roughly double training throughput. Also try `--compile`, FlashAttention-2 in the LLM, sequence packing, and a fused Triton kernel for retrieval (cosine → top-k → softmax → gather) if profiling shows it matters.
- *Accuracy:* replace hard top-k with full softmax plus a learnable temperature (fully differentiable, no gather); add spatial (grid) edges to the KNN graph; put FMF on multi-scale features; use soft MC targets; LoRA on the LLM instead of full fine-tuning; train on the HF benchmarks after the SynMed stage.
- *Check whether FMF is doing anything:* log α and the retrieval entropy. If α → 0, the module is being ignored.

## Other evaluation protocols (MediX-R1, ClinFusion)
`evaluate_protocols.py` scores a checkpoint with free-form generation + a judge, as two other papers do. The paper's own multiple-choice protocol stays in `evaluate.py`.

| | MediX-R1 (`protocols/medix.py`) | ClinFusion (`protocols/clinfusion.py`) |
|---|---|---|
| Items | HF test splits (`flaviagiammarino/vqa-rad`, `flaviagiammarino/path-vqa`, `BoKelvin/SLAKE` English) | ClinFusion's `general_eval_data_with_tags_v1.jsonl` (mapped onto the same HF test splits by index, question checked) |
| Prompt | the raw question + image (JPEG) | closed: lettered MCQ with the `<answer>X</answer>` instructions; open: "provide a concise, direct answer" |
| Decoding | greedy, max 2048 new tokens | greedy, max 4096 new tokens |
| Closed questions | Qwen3-14B judge | strict `<answer>X</answer>` parse, then ClinFusion's regex fallback |
| Open questions | Qwen3-14B judge: 3 rounds ("Please reevaluate…"), majority of 0/1 | LLM judge (GPT-4.1 in the paper): `[JUDGEMENT] correct/incorrect` |

The prompts and parsing rules are copied verbatim from MediX-R1 (`eval/utils.py`, CC-BY-NC-SA 4.0) and ClinFusion (`eval/Evaluation/evaluators/evaluator_general.py`, Apache-2.0); see the file headers. `gen` raises `max_seq_len` to 2048, because the default collator keeps only `max_seq_len // 2` question tokens, which would cut ClinFusion's MCQ prompt. Needs `datasets`, `openai`. Tests: `python -m pytest tests/test_protocols.py -q`.

### How to run them
```bash
pip install datasets openai vllm        # vllm only on the machine that serves the MediX-R1 judge

# 1. test items (once per benchmark): vqa_rad | path_vqa | slake
#    ClinFusion items need ClinFusion's question file (github.com/alibaba-damo-academy/ClinFusion,
#    eval/Evaluation/datasets/general_eval_data_with_tags_v1.jsonl, git-lfs)
python evaluate_protocols.py prep --task vqa_rad --out data/protocols/vqa_rad \
    --clinfusion_jsonl ClinFusion/eval/Evaluation/datasets/general_eval_data_with_tags_v1.jsonl

# 2. generation with a MedFG checkpoint (greedy; config.json is read next to the checkpoint)
python evaluate_protocols.py gen --protocol medix --items data/protocols/vqa_rad/medix.jsonl \
    --ckpt runs/x/best.pt --out runs/x/vqa_rad_medix_gen.jsonl
python evaluate_protocols.py gen --protocol clinfusion --items data/protocols/vqa_rad/clinfusion.jsonl \
    --ckpt runs/x/best.pt --out runs/x/vqa_rad_clinfusion_gen.jsonl
#    (--max_new_tokens to override 2048 / 4096; --batch_size; --max_seq_len, default 2048)

# 3a. MediX-R1 judge: serve Qwen3-14B locally (OpenAI-compatible), then judge
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-14B --port 8005 &
python evaluate_protocols.py judge --protocol medix --gen runs/x/vqa_rad_medix_gen.jsonl \
    --base_url http://localhost:8005/v1 --judge_model Qwen/Qwen3-14B

# 3b. ClinFusion judge (open questions only; closed ones are parsed, no judge): GPT-4.1 as in the paper,
#     key read from the environment variable named by --api_key_env (never written to disk)
export OPENAI_API_KEY=...
python evaluate_protocols.py judge --protocol clinfusion --gen runs/x/vqa_rad_clinfusion_gen.jsonl \
    --base_url https://api.openai.com/v1 --judge_model gpt-4.1 --api_key_env OPENAI_API_KEY
#     (or any local OpenAI-compatible judge: --base_url http://localhost:8005/v1 --judge_model Qwen/Qwen3-14B;
#      then it is no longer the paper's judge)

# 4. report: accuracy all / closed / open, judge failures, ClinFusion MCQ format errors
python evaluate_protocols.py report runs/x/*_eval.jsonl
```
Outputs: `*_gen.jsonl` (item + `response`), `*_eval.jsonl` (+ `score`, and `eval_details` for ClinFusion). A judge call that fails 3 times is stored with `score: null` and counted as 0 in the report.

## Audit of the multiple-choice distractors
See [docs/mc_distractor_audit.md](docs/mc_distractor_audit.md) and `audit_mc.py`: on PathVQA, picking the option that is the most frequent training answer scores 64% on open questions (chance 25%) without the image or the question.
