"""MedFG-VQA: frozen SigLIP2 -> FMF -> modality projection -> GACA -> SmolLM2."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MedFGConfig
from .modules import FreqMemoryFusion, GraphAwareCrossAttention


class ModalityProjector(nn.Module):
    """Pixel-shuffle token reduction + linear (nanoVLM / SmolVLM style, ref [37])."""

    def __init__(self, in_dim, out_dim, factor):
        super().__init__()
        self.f = factor
        self.proj = nn.Linear(in_dim * factor * factor, out_dim, bias=False)

    def forward(self, x):
        B, N, D = x.shape
        s = int(N ** 0.5)
        assert s * s == N and s % self.f == 0, f"{N} tokens not reducible by {self.f}"
        f = self.f
        x = x.view(B, s // f, f, s // f, f, D).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, (s // f) ** 2, f * f * D)
        return self.proj(x)


def _load_vision(name):
    from transformers import AutoModel, SiglipVisionModel
    try:
        return SiglipVisionModel.from_pretrained(name)
    except Exception:
        m = AutoModel.from_pretrained(name)
        return m.vision_model


class MedFGVQA(nn.Module):
    def __init__(self, cfg: MedFGConfig, vision=None, llm=None, tokenizer=None):
        super().__init__()
        self.cfg = cfg
        if vision is None:
            vision = _load_vision(cfg.vision_model)
        if llm is None or tokenizer is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            if llm is None:
                # transformers >= 5 loads in the checkpoint dtype by default (bf16 for SmolLM2), so
                # AdamW then updates bf16 weights directly. "fp32" keeps fp32 master weights
                # (bf16 compute still comes from autocast).
                dt = torch.float32 if cfg.llm_dtype == "fp32" else "auto"
                try:
                    llm = AutoModelForCausalLM.from_pretrained(cfg.llm_model, dtype=dt)
                except TypeError:
                    llm = AutoModelForCausalLM.from_pretrained(cfg.llm_model, torch_dtype=dt)
            tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg.llm_model)
        self.vision, self.llm, self.tokenizer = vision, llm, tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        v_dim = vision.config.hidden_size
        l_dim = llm.config.hidden_size
        if cfg.freeze_vision:
            self.vision.requires_grad_(False).eval()
            if cfg.vision_bf16:
                # Autocast would re-cast these 400M fp32 weights to bf16 on every step
                # (aten::copy_ in the profile). Frozen -> just store them in bf16 once.
                self.vision.to(torch.bfloat16)

        self.fmf = FreqMemoryFusion(
            v_dim, cfg.fmf_memory_size, cfg.fmf_topk, cfg.fmf_lambda,
            cfg.fmf_temperature, cfg.fmf_alpha_init, cfg.fmf_transform,
            learn_temp=cfg.fmf_learn_temp, scale_match=cfg.fmf_scale_match,
        ) if cfg.use_fmf else None
        self.mp = ModalityProjector(v_dim, l_dim, cfg.mp_shuffle_factor)
        self.gaca = GraphAwareCrossAttention(
            l_dim, cfg.gaca_heads, cfg.gaca_knn_k, cfg.gaca_use_graph, cfg.gaca_use_xattn,
        ) if cfg.use_gaca else None

        patches = (vision.config.image_size // vision.config.patch_size) ** 2
        self.num_image_tokens = patches // cfg.mp_shuffle_factor ** 2

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_vision:
            self.vision.eval()
        return self

    # ------------------------------------------------------------------
    def param_groups(self):
        c = self.cfg
        mods = [p for m in (self.fmf, self.gaca) if m is not None for p in m.parameters()]
        groups = [
            {"params": [p for p in self.llm.parameters() if p.requires_grad], "lr": c.lr_llm, "name": "llm"},
            {"params": list(self.mp.parameters()), "lr": c.lr_mp, "name": "mp"},
            {"params": mods, "lr": c.lr_modules, "name": "fmf_gaca"},
        ]
        if not c.freeze_vision:
            groups.append({"params": list(self.vision.parameters()), "lr": c.lr_llm, "name": "vision"})
        return [g for g in groups if g["params"]]

    # ------------------------------------------------------------------
    @torch.no_grad()
    def vision_features(self, pixel_values):
        """Frozen SigLIP features (B, 729, D_v). Cacheable: no trainable params involved."""
        v_dtype = next(self.vision.parameters()).dtype
        return self.vision(pixel_values=pixel_values.to(v_dtype)).last_hidden_state

    def encode_image(self, pixel_values=None, q_ids=None, q_mask=None, vision_feats=None):
        if vision_feats is None:
            if self.cfg.freeze_vision:
                vision_feats = self.vision_features(pixel_values)
            else:
                vision_feats = self.vision(pixel_values=pixel_values).last_hidden_state
        feats = vision_feats.float()  # autocast (if on) re-casts for the matmuls below
        if self.fmf is not None:
            feats = self.fmf(feats)
        img = self.mp(feats)
        if self.gaca is not None:
            # Text keys/values = LLM token embeddings of the QUESTION only (never the
            # answer, which would leak the target into image tokens).
            txt = self.llm.get_input_embeddings()(q_ids)
            img = self.gaca(img, txt.to(img.dtype), q_mask)
        return img

    def build_inputs(self, input_ids, img_tokens, image_mask=None, image_pos=None):
        emb = self.llm.get_input_embeddings()(input_ids)
        img_tokens = img_tokens.to(emb.dtype)
        if self.cfg.splice_mode == "scatter" and image_pos is not None:
            # out-of-place scatter at known positions: no host sync, cheap gather backward
            idx = image_pos.unsqueeze(-1).expand(-1, -1, emb.shape[-1])
            return emb.scatter(1, idx, img_tokens)
        emb = emb.clone()  # v2 path: boolean indexing -> nonzero() sync + index_put backward
        emb[image_mask] = img_tokens.reshape(-1, img_tokens.shape[-1])
        return emb

    def lm_forward(self, img, input_ids, attention_mask, image_mask=None, image_pos=None):
        emb = self.build_inputs(input_ids, img, image_mask, image_pos)
        # left padding -> positions must start at 0 on the first real token
        pos = (attention_mask.long().cumsum(-1) - 1).clamp_(min=0)
        return self.llm(inputs_embeds=emb, attention_mask=attention_mask, position_ids=pos).logits

    def forward(self, input_ids, attention_mask, q_ids, q_mask, image_mask=None, image_pos=None,
                pixel_values=None, vision_feats=None, labels=None):
        img = self.encode_image(pixel_values, q_ids, q_mask, vision_feats)
        logits = self.lm_forward(img, input_ids, attention_mask, image_mask, image_pos)
        result = {"logits": logits}
        if labels is not None:
            lm = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1), ignore_index=-100,
            )
            div = self.fmf.diversity_loss() if self.fmf is not None else lm.new_zeros(())
            result.update(loss=lm + self.cfg.div_loss_weight * div, lm_loss=lm, div_loss=div)
        return result

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, pixel_values, input_ids, attention_mask, q_ids, q_mask,
                 image_mask=None, image_pos=None, max_new_tokens=64, **kw):
        img = self.encode_image(pixel_values, q_ids, q_mask)
        emb = self.build_inputs(input_ids, img, image_mask, image_pos)
        return self.llm.generate(
            inputs_embeds=emb, attention_mask=attention_mask,
            max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False, **kw,
        )

    @staticmethod
    def _plain_keys(sd):
        """torch.compile wraps modules as `_orig_mod`; store/load plain names so compiled and
        uncompiled runs can read each other's checkpoints (run 7: eval_many crashed on this)."""
        return {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in sd.items()}

    def save_trainable(self, path):
        """Save everything except the frozen vision encoder."""
        sd = {k: v for k, v in self._plain_keys(self.state_dict()).items()
              if not (self.cfg.freeze_vision and k.startswith("vision."))}
        torch.save(sd, path)

    def load_trainable(self, path, map_location="cpu"):
        sd = self._plain_keys(torch.load(path, map_location=map_location))
        target = self.llm._orig_mod if hasattr(self.llm, "_orig_mod") else None
        if target is not None:  # loading INTO a compiled model: load the inner module's weights
            llm_sd = {k[len("llm."):]: v for k, v in sd.items() if k.startswith("llm.")}
            target.load_state_dict(llm_sd, strict=True)
            sd = {k: v for k, v in sd.items() if not k.startswith("llm.")}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected[:5]
        return missing
