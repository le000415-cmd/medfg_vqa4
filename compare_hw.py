"""Controlled A/B inference comparison of two (or more) checkpoints.

Why: separate profile runs minutes apart on a shared server differ by up to 3x in CPU
preprocessing and ~15% in GPU stages (kernel launches are issued by a contended CPU), which
swamps small model differences. This script removes that noise:
  * all models are loaded in ONE process,
  * every request is preprocessed ONCE up front (CPU cost reported separately),
  * models run INTERLEAVED on the same request (A,B then B,A alternately),
so contention hits every model equally and differences are PAIRED per request.

Reports per model: GPU TTFT (h2d -> first token), per-stage GPU ms, TPOT (forced decode length),
kernel launches per forward pass; and paired differences vs the first model with 95% CIs.

    python compare_hw.py runs/seeds/v4compile_s0/last.pt runs/seeds/nogaca_s0/last.pt \
        --names full,nogaca --out runs/hw_ab_full_vs_nogaca
"""
import argparse
import json
import math
import os
import statistics as st
import time

import torch

from medfg.config import MedFGConfig
from medfg.data import Collator, VQADataset
from profile_inference import run_batch, stop_ids, pct

STAGES = ("h2d", "vision", "fmf", "projector", "gaca", "first_token")
T95 = {9: 2.26, 19: 2.09, 29: 2.05, 49: 2.01, 99: 1.98}


def ci(d):
    m = st.mean(d)
    if len(d) < 2:
        return m, float("nan"), float("nan")
    se = st.stdev(d) / math.sqrt(len(d))
    t = T95.get(min(T95, key=lambda k: abs(k - (len(d) - 1))), 1.96)
    return m, m - t * se, m + t * se


def count_kernels(model, batch, dev, amp, stops, n_new):
    from torch.profiler import profile, ProfilerActivity
    if dev.type != "cuda":
        return None
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run_batch(model, batch, dev, amp, n_new, stops, ignore_eos=True)
    k = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return len(k) / n_new  # n_new forward passes (1 prefill + n_new-1 decode steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--names", default=None, help="comma-separated labels (default: run dir names)")
    p.add_argument("--test", default="data/vqarad/test.jsonl")
    p.add_argument("--n", type=int, default=100, help="requests (each run by every model)")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--new_tokens", type=int, default=16, help="forced decode length (stable TPOT)")
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--out", default="runs/hw_ab")
    a = p.parse_args()
    from medfg.model import MedFGVQA
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = dev.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=cuda and a.precision == "bf16")
    names = a.names.split(",") if a.names else [os.path.basename(os.path.dirname(c)) for c in a.ckpts]
    assert len(names) == len(a.ckpts)

    models = []
    for c in a.ckpts:
        cfg = MedFGConfig.load(os.path.join(os.path.dirname(c), "config.json"))
        m = MedFGVQA(cfg).to(dev).eval()
        m.load_trainable(c, map_location=dev)
        models.append(m)
    tok = models[0].tokenizer
    stops = stop_ids(tok)
    n_img = models[0].num_image_tokens
    assert all(m.num_image_tokens == n_img for m in models), "image token counts differ"
    cfg0 = models[0].cfg
    coll = Collator(tok, n_img, cfg0.max_seq_len, train=False)
    ds = VQADataset(a.test, cfg0.image_size)

    # ---- preprocess everything once (timed separately) ----
    batches, prep_ms = [], []
    idx = list(range(min(a.n, len(ds))))
    for s in range(0, len(idx), a.batch_size):
        t = time.perf_counter()
        b = coll([ds[i] for i in idx[s: s + a.batch_size]])
        prep_ms.append((time.perf_counter() - t) * 1e3)
        batches.append(b)
    load0 = os.getloadavg() if hasattr(os, "getloadavg") else None

    for m in models:  # warm-up every model
        for b in batches[: a.warmup]:
            run_batch(m, b, dev, amp, a.new_tokens, stops, ignore_eos=True)

    rec = {n: [] for n in names}
    order = list(range(len(models)))
    for bi, b in enumerate(batches):
        seq = order if bi % 2 == 0 else order[::-1]  # alternate A,B / B,A
        for mi in seq:
            _, _, stage, step_t = run_batch(models[mi], b, dev, amp, a.new_tokens, stops, ignore_eos=True)
            rec[names[mi]].append({"gpu_ttft_ms": sum(stage.values()), **{f"{k}_ms": stage[k] for k in STAGES},
                                   "tpot_ms": step_t[-1] / len(step_t) if step_t else float("nan"),
                                   "decode_total_ms": step_t[-1] if step_t else 0.0})
    load1 = os.getloadavg() if hasattr(os, "getloadavg") else None
    kernels = {n: count_kernels(m, batches[0], dev, amp, stops, a.new_tokens) for n, m in zip(names, models)}

    R = {"meta": {"ckpts": dict(zip(names, a.ckpts)), "batch_size": a.batch_size, "batches": len(batches),
                  "new_tokens": a.new_tokens, "precision": a.precision,
                  "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
                  "cpu_loadavg_before_after": [load0, load1], "nproc": os.cpu_count(),
                  "preprocess_ms_per_batch": {"p50": pct(prep_ms, 50), "mean": st.mean(prep_ms)}},
         "models": {}, "paired_vs_first": {}}
    for n in names:
        r = rec[n]
        R["models"][n] = {
            "params_M": sum(p.numel() for p in models[names.index(n)].parameters()) / 1e6,
            "gpu_ttft_ms": {"mean": st.mean(x["gpu_ttft_ms"] for x in r), "p50": pct([x["gpu_ttft_ms"] for x in r], 50)},
            "tpot_ms": {"mean": st.mean(x["tpot_ms"] for x in r), "p50": pct([x["tpot_ms"] for x in r], 50)},
            "stage_ms_mean": {k: st.mean(x[f"{k}_ms"] for x in r) for k in STAGES},
            "kernels_per_forward": kernels[n]}
    base = names[0]
    for n in names[1:]:
        out = {}
        for key in ("gpu_ttft_ms", "tpot_ms", "decode_total_ms") + tuple(f"{k}_ms" for k in STAGES):
            d = [y[key] - x[key] for x, y in zip(rec[base], rec[n])]
            m, lo, hi = ci(d)
            bm = st.mean(x[key] for x in rec[base])
            out[key] = {"diff_ms": m, "ci95": [lo, hi], "pct": 100 * m / bm if bm else float("nan"),
                        "lower_in": sum(v < 0 for v in d), "n": len(d)}
        R["paired_vs_first"][n] = out
    with open(os.path.join(a.out, "ab_results.json"), "w") as f:
        json.dump(R, f, indent=2, default=str)

    L = [f"# A/B inference comparison (interleaved, same requests, batch {a.batch_size}, "
         f"{len(batches)} batches, {a.new_tokens} forced tokens, {a.precision})", "",
         f"GPU {R['meta']['gpu']} | CPU load avg before/after {load0} / {load1} ({os.cpu_count()} cores) | "
         f"CPU preprocessing (excluded from GPU numbers): p50 {R['meta']['preprocess_ms_per_batch']['p50']:.1f} ms/batch", "",
         "| model | params | GPU TTFT mean (ms) | TPOT mean (ms) | kernels / forward | " +
         " | ".join(STAGES) + " |", "|---|---|---|---|---|" + "---|" * len(STAGES)]
    for n in names:
        mm = R["models"][n]
        kpf = f"{mm['kernels_per_forward']:.0f}" if mm["kernels_per_forward"] else "n/a"
        L.append(f"| {n} | {mm['params_M']:.1f}M | {mm['gpu_ttft_ms']['mean']:.2f} | {mm['tpot_ms']['mean']:.2f} | {kpf} | " +
                 " | ".join(f"{mm['stage_ms_mean'][k]:.2f}" for k in STAGES) + " |")
    for n, out in R["paired_vs_first"].items():
        L += ["", f"**{n} − {base}** (paired per request):", "", "| metric | diff (ms) | 95% CI | change | requests faster |",
              "|---|---|---|---|---|"]
        for key, v in out.items():
            L.append(f"| {key} | {v['diff_ms']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | "
                     f"{v['pct']:+.1f}% | {v['lower_in']}/{v['n']} |")
    report = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "ab_report.md"), "w") as f:
        f.write(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
