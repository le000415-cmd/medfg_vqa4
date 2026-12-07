"""Evaluate MedFG-VQA on multiple-choice JSONL.

Modes
  likelihood        score each option's TEXT (mean log-prob/token). Image + FMF + GACA run
                    ONCE per question; only the LLM runs once per option.  [default, fast]
  likelihood_naive  same scores, v2 implementation (whole model once per option) -- kept
                    to verify the fast path gives identical accuracy.
  letter            next-token logits of A/B/C... (paper protocol; needs MC-format training).

    python evaluate.py --ckpt runs/x/best.pt --mc data/vqarad/test_mc.jsonl
    python evaluate.py --ckpt runs/x/best.pt --mc ... --mode likelihood_naive   # A/B check
    python evaluate.py --ckpt runs/x/best.pt --generate data/vqarad/test.jsonl
"""
import argparse
import json
import os
import time
from collections import defaultdict

import torch
from torch.utils.data import DataLoader, Dataset

from medfg.config import MedFGConfig
from medfg.data import MCDataset, VQADataset, Collator, LETTERS


EVAL_FP32 = False  # set by --fp32: full-precision scoring, no bf16 near-tie flips


def set_eval_fp32(on: bool):
    """fp32 + no TF32 for evaluation. Run 5/6: in bf16, re-scoring the SAME checkpoint with a
    different batch composition moved accuracy by up to +/-0.011 (near-tied options flip)."""
    global EVAL_FP32
    EVAL_FP32 = on
    if on:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


IMAGE_MODE = "real"  # "real" | "blank" (all-grey image) | "shuffle" (another question's image)


def _image_control(px):
    """Phase 0 'does the model look at the image?' controls (live pixels only)."""
    if IMAGE_MODE == "blank":
        return torch.zeros_like(px)  # 0 after SigLIP normalisation = mid-grey
    if IMAGE_MODE == "shuffle":
        # shift by half the batch: neighbouring questions often share an image
        return px.roll(max(1, px.shape[0] // 2), dims=0) if px.shape[0] > 1 else px
    return px


def _amp(dev):
    return dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda" and not EVAL_FP32)


def _group(r):
    return r.get("qtype") or r.get("source") or "all"


def _finish(correct, by_group, n, t0):
    return {"accuracy": correct / max(1, n), "n": n,
            "groups": {k: v[0] / v[1] for k, v in by_group.items()},
            "eval_seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# letter mode
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_mc(model, ds, dev, batch_size=16, workers=4):
    t0 = time.time()
    model.eval()
    tok = model.tokenizer
    letter_ids = [tok(l, add_special_tokens=False)["input_ids"][0] for l in LETTERS]
    coll = Collator(tok, model.num_image_tokens, model.cfg.max_seq_len, train=False)
    dl = DataLoader(ds, batch_size, shuffle=False, num_workers=workers, collate_fn=coll,
                    generator=torch.Generator())
    correct, by_group, idx = 0, defaultdict(lambda: [0, 0]), 0
    for batch in dl:
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        ans, nopt = batch.pop("answer_idx"), batch.pop("n_options")
        batch.pop("labels")
        with torch.autocast(**_amp(dev)):
            logits = model(**batch)["logits"][:, -1]  # left padded -> last position
        scores = logits[:, letter_ids].float()
        mask = torch.arange(len(LETTERS), device=dev)[None] >= nopt[:, None]
        hit = (scores.masked_fill(mask, float("-inf")).argmax(-1) == ans).cpu().tolist()
        for h in hit:
            g = _group(ds.rows[idx]); idx += 1
            by_group[g][0] += h; by_group[g][1] += 1
        correct += sum(hit)
    return _finish(correct, by_group, idx, t0)


# ---------------------------------------------------------------------------
# likelihood mode
# ---------------------------------------------------------------------------
def _option_scores(model, coll, items, img, dev):
    """Mean log-prob of each option's answer tokens. img: (n_items, n_img, D) or None."""
    b = {k: v.to(dev, non_blocking=True) for k, v in coll(items).items()}
    labels = b.pop("labels")
    with torch.autocast(**_amp(dev)):
        if img is None:
            logits = model(**b)["logits"]
        else:
            logits = model.lm_forward(img, b["input_ids"], b["attention_mask"],
                                      b["image_mask"], b["image_pos"])
    tgt = labels[:, 1:]
    m = tgt != -100
    # log-softmax only where needed: logsumexp over vocab, then pick the target logit
    lg = logits[:, :-1].float()
    tok_lp = (lg.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1) - lg.logsumexp(-1)) * m
    return (tok_lp.sum(-1) / m.sum(-1).clamp(min=1)).cpu()


class _QuestionImages(Dataset):
    """Raw question + image for each MC row (pixels decoded in DataLoader workers)."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds.rows)

    def __getitem__(self, i):
        r = self.ds.rows[i]
        return {**self.ds._image_entry(r), "question": r["question"], "answer": None, "i": i}


@torch.no_grad()
def evaluate_mc_likelihood(model, ds, dev, batch_size=32, workers=4, vision_cache=None):
    """Fast path: image -> FMF -> projector -> GACA once per question, LLM once per option."""
    t0 = time.time()
    model.eval()
    q_coll = Collator(model.tokenizer, model.num_image_tokens, model.cfg.max_seq_len, train=False)
    o_coll = Collator(model.tokenizer, model.num_image_tokens, model.cfg.max_seq_len, train=True)
    if vision_cache is not None:
        ds.return_image_ids = True

    def collate(items):
        out = q_coll(items)
        out["i"] = [it["i"] for it in items]
        return out

    dl = DataLoader(_QuestionImages(ds), batch_size, shuffle=False, num_workers=workers,
                    collate_fn=collate, pin_memory=dev.type == "cuda", generator=torch.Generator())
    correct, by_group, n = 0, defaultdict(lambda: [0, 0]), 0
    for qb in dl:
        rows = [ds.rows[i] for i in qb["i"]]
        feats = None
        if vision_cache is not None:
            feats = vision_cache[qb["image_idx"].to(dev)]
        with torch.autocast(**_amp(dev)):
            img = model.encode_image(_image_control(qb["pixel_values"]).to(dev, non_blocking=True) if feats is None else None,
                                     qb["q_ids"].to(dev), qb["q_mask"].to(dev), feats)
        items, owner = [], []
        for j, r in enumerate(rows):
            for o in r["options"]:
                items.append({"question": r["question"], "answer": str(o)})
                owner.append(j)
        owner_t = torch.tensor(owner)
        score = _option_scores(model, o_coll, items, img[owner_t.to(dev)], dev)
        for j, r in enumerate(rows):
            hit = int(score[owner_t == j].argmax().item() == r["answer_idx"])
            g = _group(r)
            by_group[g][0] += hit; by_group[g][1] += 1
            correct += hit; n += 1
    ds.return_image_ids = False
    return _finish(correct, by_group, n, t0)


@torch.no_grad()
def evaluate_mc_likelihood_naive(model, ds, dev, batch_size=16, **_):
    """v2 implementation: the whole model (incl. SigLIP) runs once per option."""
    t0 = time.time()
    model.eval()
    coll = Collator(model.tokenizer, model.num_image_tokens, model.cfg.max_seq_len, train=True)
    correct, by_group = 0, defaultdict(lambda: [0, 0])
    per_batch = max(1, batch_size // 4)
    for s in range(0, len(ds.rows), per_batch):
        rows = ds.rows[s: s + per_batch]
        items, owner = [], []
        for j, r in enumerate(rows):
            px = ds._img(r["image"])
            for o in r["options"]:
                items.append({"pixel_values": px, "question": r["question"], "answer": str(o)})
                owner.append(j)
        score = _option_scores(model, coll, items, None, dev)
        owner_t = torch.tensor(owner)
        for j, r in enumerate(rows):
            hit = int(score[owner_t == j].argmax().item() == r["answer_idx"])
            g = _group(r)
            by_group[g][0] += hit; by_group[g][1] += 1
            correct += hit
    return _finish(correct, by_group, len(ds.rows), t0)


def run_mc(model, ds, dev, batch_size, mode, vision_cache=None):
    if mode == "likelihood":
        return evaluate_mc_likelihood(model, ds, dev, max(batch_size, 32), vision_cache=vision_cache)
    if mode == "likelihood_naive":
        return evaluate_mc_likelihood_naive(model, ds, dev, batch_size)
    return evaluate_mc(model, ds, dev, batch_size)


@torch.no_grad()
def generate_answers(model, ds, dev, batch_size=16, max_new_tokens=64):
    model.eval()
    coll = Collator(model.tokenizer, model.num_image_tokens, model.cfg.max_seq_len, train=False)
    dl = DataLoader(ds, batch_size, shuffle=False, collate_fn=coll)
    outs = []
    for batch in dl:
        batch = {k: v.to(dev) for k, v in batch.items() if k != "labels"}
        with torch.autocast(**_amp(dev)):
            ids = model.generate(**batch, max_new_tokens=max_new_tokens)
        outs += model.tokenizer.batch_decode(ids, skip_special_tokens=True)
    return outs


def main():
    from medfg.model import MedFGVQA
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--mc", default=None)
    p.add_argument("--generate", default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--mode", choices=["likelihood", "likelihood_naive", "letter"], default="likelihood")
    p.add_argument("--out", default=None, help="write results JSON here")
    p.add_argument("--fp32", action="store_true",
                   help="score in full fp32 (no autocast, no TF32): slower, but removes bf16 near-tie noise")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True  # same numerics as train.py
    torch.backends.cudnn.allow_tf32 = True
    set_eval_fp32(a.fp32)
    cfg_path = a.config or os.path.join(os.path.dirname(a.ckpt), "config.json")
    cfg = MedFGConfig.load(cfg_path)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MedFGVQA(cfg).to(dev)
    model.load_trainable(a.ckpt, map_location=dev)
    if a.mc:
        res = run_mc(model, MCDataset(a.mc, cfg.image_size), dev, a.batch_size, a.mode)
        res["mode"] = a.mode
        res["fp32"] = a.fp32
        print(json.dumps(res, indent=2))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(res, f, indent=2)
    if a.generate:
        ds = VQADataset(a.generate, cfg.image_size)
        for r, o in zip(ds.rows, generate_answers(model, ds, dev, a.batch_size)):
            print(json.dumps({"question": r["question"], "pred": o, "gt": r.get("answer")}))


if __name__ == "__main__":
    main()
