"""Phase 0: are FMF and GACA actually doing anything in the trained models?

Runs real test images + questions through the frozen encoder, FMF and GACA of each
checkpoint (fp32, no autocast) and reports:

FMF
  alpha                learned gate on the FMF residual (init 0.1)
  rel_change_out       ||FMF(x) - x|| / ||x||          -> how much FMF changes the features
  rel_change_low       ||F_low' - F_low|| / ||F_low||  -> how much retrieval changes the low band
  retrieval_entropy    entropy of the top-k softmax weights / log(k)  (1.0 = perfectly uniform)
  top1_weight          mean largest retrieval weight (uniform = 1/k)
  top1_cos / topk_cos_spread   cosine similarity of the best entry / best-minus-k-th
  memory_used          distinct memory entries ever in a top-k / N
  memory_offdiag_cos   mean |cos| between memory entries (0 = still orthogonal, as initialised)
GACA
  rel_change_xattn     ||I_attn - I|| / ||I||          -> how much the question changes image tokens
  gate_mean/gate_std   G in I_fused = G*I_enh + (1-G)*I_attn
  rel_change_graph     ||I_fused - I_attn|| / ||I_attn||
plus the dtype the LLM weights were trained/stored in.

    python diagnose_modules.py runs/seeds/v4compile_s*/last.pt --out runs/diagnostics
"""
import argparse
import json
import math
import os
import statistics as st

import torch
import torch.nn.functional as F

from medfg.config import MedFGConfig
from medfg.data import Collator, VQADataset


def rel(a, b):
    return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp(min=1e-8)).mean().item()


@torch.no_grad()
def fmf_stats(fmf, x):
    xf = x.float()
    low, high = fmf._split(xf)
    m = F.normalize(fmf.memory.float(), dim=-1)
    retrieved, w, s_k, idx = fmf.retrieve(low, return_all=True)
    ent = -(w * w.clamp(min=1e-12).log()).sum(-1) / math.log(fmf.topk)
    low_new = fmf.lam * low + (1 - fmf.lam) * retrieved
    out = fmf(xf)
    g = m @ m.t()
    n = g.shape[0]
    off = (g - torch.eye(n, device=g.device)).abs().sum() / (n * (n - 1))
    return {"alpha": fmf.alpha.item(), "rel_change_out": rel(out, xf), "rel_change_low": rel(low_new, low),
            "retrieval_entropy": ent.mean().item(), "top1_weight": w[..., 0].mean().item(),
            "uniform_weight": 1 / fmf.topk, "top1_cos": s_k[..., 0].mean().item(),
            "topk_cos_spread": (s_k[..., 0] - s_k[..., -1]).mean().item(),
            "memory_used": idx.unique().numel() / n, "memory_offdiag_cos": off.item(),
            "temperature": float(fmf.tau), "topk": fmf.topk, "memory_size": n,
            "retrieved_norm_ratio": (retrieved.norm(dim=-1) / low.norm(dim=-1).clamp(min=1e-8)).mean().item()}


@torch.no_grad()
def gaca_stats(gaca, img, txt, txt_mask):
    from medfg.modules import knn_normalized_adjacency
    i_attn = img + gaca.cross_attn(img, txt, txt_mask) if gaca.use_xattn else img
    out = {"rel_change_xattn": rel(i_attn, img)}
    if gaca.use_graph:
        A = knn_normalized_adjacency(i_attn, gaca.knn_k)
        i_enh = F.gelu(gaca.gcn(A @ i_attn))
        g = torch.sigmoid(gaca.gate(torch.cat([i_attn, i_enh], -1)))
        fused = g * i_enh + (1 - g) * i_attn
        out.update(gate_mean=g.mean().item(), gate_std=g.std().item(), rel_change_graph=rel(fused, i_attn))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--test", default="data/vqarad/test.jsonl")
    p.add_argument("--n", type=int, default=128, help="test questions to push through")
    p.add_argument("--out", default="runs/diagnostics")
    a = p.parse_args()
    from medfg.model import MedFGVQA
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    model, arch, rows = None, None, []
    for c in a.ckpts:
        cfg = MedFGConfig.load(os.path.join(os.path.dirname(c), "config.json"))
        key = (cfg.use_fmf, cfg.use_gaca, cfg.fmf_memory_size, cfg.gaca_use_graph,
               cfg.fmf_learn_temp, cfg.fmf_scale_match, cfg.gaca_use_xattn)
        if model is None or key != arch:
            model, arch = MedFGVQA(cfg).to(dev).eval(), key
            model.llm.float()
            ds = VQADataset(a.test, cfg.image_size)
            coll = Collator(model.tokenizer, model.num_image_tokens, cfg.max_seq_len, train=False)
            batch = coll([ds[i] for i in range(min(a.n, len(ds)))])
            px = batch["pixel_values"].to(dev)
            q_ids, q_mask = batch["q_ids"].to(dev), batch["q_mask"].to(dev)
            with torch.no_grad():
                feats = torch.cat([model.vision_features(px[i:i + 32]).float() for i in range(0, len(px), 32)])
        sd = torch.load(c, map_location="cpu")
        llm_dtype = str(next(v.dtype for k, v in sd.items() if "embed_tokens" in k))
        model.load_trainable(c, map_location=dev)
        r = {"ckpt": c, "llm_weights_dtype_in_ckpt": llm_dtype}
        with torch.no_grad():
            f = feats
            if model.fmf is not None:
                r["fmf"] = fmf_stats(model.fmf, feats)
                f = model.fmf(feats)
            img = model.mp(f)
            if model.gaca is not None:
                txt = model.llm.get_input_embeddings()(q_ids).float()
                r["gaca"] = gaca_stats(model.gaca, img, txt, q_mask)
        rows.append(r)
        print(json.dumps(r))

    # mean over checkpoints
    def agg(part):
        vals = [r[part] for r in rows if part in r]
        if not vals:
            return {}
        return {k: (st.mean(v[k] for v in vals), st.pstdev(v[k] for v in vals))
                for k in vals[0] if isinstance(vals[0][k], (int, float))}
    summary = {"n_ckpts": len(rows), "llm_dtypes": sorted({r["llm_weights_dtype_in_ckpt"] for r in rows}),
               "fmf": agg("fmf"), "gaca": agg("gaca")}
    with open(os.path.join(a.out, "diagnostics.json"), "w") as f:
        json.dump({"per_ckpt": rows, "summary": summary}, f, indent=2)
    L = [f"# Module diagnostics ({len(rows)} checkpoints, {a.n} test questions)", "",
         f"LLM weights stored as: {', '.join(summary['llm_dtypes'])}", ""]
    for part in ("fmf", "gaca"):
        if summary[part]:
            L += [f"## {part.upper()}", "", "| metric | mean ± sd over checkpoints |", "|---|---|"]
            L += [f"| {k} | {m:.4f} ± {s:.4f} |" for k, (m, s) in summary[part].items()]
            L.append("")
    out = "\n".join(L)
    with open(os.path.join(a.out, "diagnostics.md"), "w") as f:
        f.write(out)
    print("\n" + out)


if __name__ == "__main__":
    main()
