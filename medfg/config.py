"""Configuration for MedFG-VQA.

Values marked [paper] come straight from the CVPR 2026 paper. Values marked
[assumed] are not given in the paper; they're reasonable defaults you should
ablate.
"""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class MedFGConfig:
    # ---- backbones -------------------------------------------------------
    vision_model: str = "google/siglip2-so400m-patch14-384"  # [paper] SigLIP2-so400m, frozen
    llm_model: str = "HuggingFaceTB/SmolLM2-360M-Instruct"   # [paper]
    image_size: int = 384
    freeze_vision: bool = True                                # [paper]
    llm_dtype: str = "auto"  # "auto" = checkpoint dtype (bf16 for SmolLM2) | "fp32" = fp32 master weights

    # ---- speed-only switches (do not change the model) --------------------
    vision_bf16: bool = False     # store frozen encoder in bf16 (bench run 3: saved 0.8 GiB but 11% slower)
    splice_mode: str = "scatter"  # "scatter" (sync-free) | "mask" (v2 boolean indexing)

    # ---- modality projection (pixel shuffle + linear, as in nanoVLM/SmolVLM) ---
    mp_shuffle_factor: int = 3  # [assumed] 27x27=729 patches -> 9x9=81 tokens

    # ---- FMF (FreqMemoryFusion) ------------------------------------------
    use_fmf: bool = True
    fmf_memory_size: int = 64     # [paper] N=64 best (Table 4b)
    fmf_topk: int = 8             # [assumed] k not reported
    fmf_lambda: float = 0.7       # [paper] fixed λ in Eq. (1)
    fmf_temperature: float = 1.0  # [assumed] paper uses plain Softmax(S_k), i.e. tau=1
    fmf_alpha_init: float = 0.1   # [assumed] init of learnable gate α in Eq. (2)
    fmf_transform: str = "dct"    # "dct" | "fft" | "none"  (Table 5a)
    fmf_learn_temp: bool = False  # [ours] learnable retrieval temperature (Phase 0: tau=1 -> uniform weights)
    fmf_scale_match: bool = False # [ours] rescale retrieved memory directions to ||F_low||

    # ---- GACA (Graph-Aware Cross-Attention) --------------------------------
    use_gaca: bool = True
    gaca_heads: int = 8           # [assumed]
    gaca_knn_k: int = 8           # [assumed]
    gaca_use_graph: bool = True   # False -> plain cross-attention baseline (Table 5b)
    gaca_use_xattn: bool = True   # [ours] False -> graph-only ablation (no question->image attention)

    # ---- loss ------------------------------------------------------------
    div_loss_weight: float = 0.5  # [paper] λ in Eq. (7), best 0.5 (Table 4c)

    # ---- optimisation [paper] ---------------------------------------------
    lr_llm: float = 5e-5
    lr_mp: float = 3e-3
    lr_modules: float = 1.5e-3
    weight_decay: float = 0.0     # [assumed]
    epochs: int = 2
    warmup_ratio: float = 0.03    # [assumed]
    max_seq_len: int = 512        # [assumed]

    extra: dict = field(default_factory=dict)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))
