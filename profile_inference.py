"""Inference hardware benchmark for MedFG-VQA (the "before" numbers for model changes).

Measures, for real test-set questions with a live image encoder (what deployment pays):
  * per-request latency breakdown: preprocess (CPU) | H2D | vision | FMF | projector | GACA |
    LLM prefill -> first token | decode
  * TTFT (time to first token), TPOT (time per output token), end-to-end latency: mean/p50/p90/p99
  * tokens in (image + text prompt) and tokens out
  * batch-size sweep: requests/s, output tokens/s, latency per batch size
  * GPU: utilisation, memory used, power, energy per request (NVML sampling, 20 Hz)
  * memory: weights per component, peak allocated, KV-cache bytes per token
  * achieved TFLOP/s for prefill and decode (analytic FLOP estimate)
  * multiple-choice scoring throughput (the accuracy-eval workload)
  * kernel-level profile of one batch-1 request (top CUDA kernels, kernel launches per token,
    Perfetto/Chrome trace)

    python profile_inference.py --ckpt runs/seeds/v2_s0/last.pt --out runs/hw_baseline
    # later, same command on an improved model -> compare runs/hw_baseline*/report.md

Greedy decoding with an explicit KV-cache loop (tested to match HF generate token-for-token).
"""
import argparse
import json
import os
import platform
import statistics as st
import threading
import time

import torch

from medfg.config import MedFGConfig
from medfg.data import Collator, MCDataset, VQADataset, load_image


# ---------------------------------------------------------------------------
# timing helpers
# ---------------------------------------------------------------------------
class Clock:
    """Marks on the GPU timeline (CUDA events) or the CPU clock; read after one sync."""

    def __init__(self, cuda):
        self.cuda, self.marks = cuda, {}

    def mark(self, name):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.marks[name] = e
        else:
            self.marks[name] = time.perf_counter()

    def ms(self, a, b):
        if self.cuda:
            return self.marks[a].elapsed_time(self.marks[b])
        return (self.marks[b] - self.marks[a]) * 1e3


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summ(xs):
    return {"mean": st.mean(xs), "p50": pct(xs, 50), "p90": pct(xs, 90), "p99": pct(xs, 99),
            "min": min(xs), "max": max(xs)} if xs else {}


# ---------------------------------------------------------------------------
# GPU monitor
# ---------------------------------------------------------------------------
class GPUMonitor:
    """Samples utilisation / memory / power / SM clock at ~20 Hz in a background thread."""

    def __init__(self, interval=0.05):
        self.interval, self.samples, self.ok = interval, [], False
        self._stop = threading.Event()
        self.label = None
        try:
            import pynvml
            pynvml.nvmlInit()
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
            idx = int(vis) if vis.isdigit() else 0  # NVML uses PHYSICAL indices
            self.h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            self.nv = pynvml
            self.name = pynvml.nvmlDeviceGetName(self.h)
            self.name = self.name.decode() if isinstance(self.name, bytes) else self.name
            self.driver = pynvml.nvmlSystemGetDriverVersion()
            self.driver = self.driver.decode() if isinstance(self.driver, bytes) else self.driver
            try:
                self.power_limit_w = pynvml.nvmlDeviceGetEnforcedPowerLimit(self.h) / 1000
            except Exception:  # noqa: BLE001
                self.power_limit_w = None
            self.ok = True
        except Exception as e:  # noqa: BLE001
            self.err = str(e)

    def _run(self):
        nv, h = self.nv, self.h
        while not self._stop.is_set():
            try:
                u = nv.nvmlDeviceGetUtilizationRates(h)
                m = nv.nvmlDeviceGetMemoryInfo(h)
                p = nv.nvmlDeviceGetPowerUsage(h) / 1000
                c = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
                self.samples.append((time.perf_counter(), self.label, u.gpu, u.memory, m.used / 2**30, p, c))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.interval)

    def start(self):
        if self.ok:
            self.t = threading.Thread(target=self._run, daemon=True)
            self.t.start()

    def stop(self):
        if self.ok:
            self._stop.set()
            self.t.join()

    def window(self, label):
        s = [x for x in self.samples if x[1] == label]
        if not s:
            return {}
        dur = s[-1][0] - s[0][0] if len(s) > 1 else 0.0
        return {"util_gpu_pct": st.mean(x[2] for x in s), "util_mem_bw_pct": st.mean(x[3] for x in s),
                "mem_used_gib_max": max(x[4] for x in s), "power_w_mean": st.mean(x[5] for x in s),
                "power_w_max": max(x[5] for x in s), "sm_clock_mhz": st.mean(x[6] for x in s),
                "energy_j": st.mean(x[5] for x in s) * dur, "seconds": dur, "n_samples": len(s)}


# ---------------------------------------------------------------------------
# model pieces
# ---------------------------------------------------------------------------
def n_params(m):
    return sum(p.numel() for p in m.parameters()) if m is not None else 0


def n_bytes(m):
    return sum(p.numel() * p.element_size() for p in m.parameters()) if m is not None else 0


def flop_model(model, n_in_text, n_img, ctx_len):
    """Rough forward FLOPs (2 x params x tokens + attention). Good for orders of magnitude."""
    v, l = model.vision.config, model.llm.config
    vt = (v.image_size // v.patch_size) ** 2
    vis = 2 * n_params(model.vision) * vt + 4 * v.num_hidden_layers * vt * vt * v.hidden_size
    llm_body = n_params(model.llm) - l.vocab_size * l.hidden_size * (1 if l.tie_word_embeddings else 2)
    head = 2 * l.vocab_size * l.hidden_size
    t = n_in_text + n_img
    prefill = 2 * llm_body * t + 4 * l.num_hidden_layers * t * t * l.hidden_size + head
    decode = 2 * llm_body + 4 * l.num_hidden_layers * ctx_len * l.hidden_size + head
    return {"vision": vis, "prefill": prefill, "decode_per_token": decode}


def kv_bytes_per_token(model, dtype_bytes):
    l = model.llm.config
    hd = getattr(l, "head_dim", None) or l.hidden_size // l.num_attention_heads
    return 2 * l.num_hidden_layers * l.num_key_value_heads * hd * dtype_bytes


def stop_ids(tok):
    ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return torch.tensor(sorted(i for i in ids if i is not None))


@torch.no_grad()
def run_batch(model, batch, dev, amp, max_new, stops, ignore_eos=False, clock=None):
    """One batch: staged prefill + greedy KV-cache decode. Returns tokens and stage times (ms)."""
    from torch.profiler import record_function
    c = clock or Clock(dev.type == "cuda")
    c.mark("start")
    with record_function("h2d"):
        b = {k: v.to(dev, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
    c.mark("h2d")
    with torch.autocast(**amp):
        with record_function("vision"):
            feats = model.vision_features(b["pixel_values"])
        c.mark("vision")
        with record_function("fmf"):
            f = feats.float()
            if model.fmf is not None:
                f = model.fmf(f)
        c.mark("fmf")
        with record_function("projector"):
            img = model.mp(f)
        c.mark("projector")
        with record_function("gaca"):
            if model.gaca is not None:
                txt = model.llm.get_input_embeddings()(b["q_ids"])
                img = model.gaca(img, txt.to(img.dtype), b["q_mask"])
        c.mark("gaca")
        with record_function("prefill"):
            emb = model.build_inputs(b["input_ids"], img, b["image_mask"], b["image_pos"])
            am = b["attention_mask"]
            pos = (am.long().cumsum(-1) - 1).clamp_(min=0)
            out = model.llm(inputs_embeds=emb, attention_mask=am, position_ids=pos, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1)
        c.mark("first_token")
        past = out.past_key_values
        B = nxt.shape[0]
        stops = stops.to(dev)
        toks = [nxt]
        done = torch.isin(nxt, stops) if not ignore_eos else torch.zeros(B, dtype=torch.bool, device=dev)
        finish_step = torch.where(done, 0, -1)
        steps = 0
        last_pos = pos[:, -1:]
        for t in range(1, max_new):
            if not ignore_eos and bool(done.all()):  # host sync, like HF generate's stopping check
                break
            with record_function("decode_step"):
                am = torch.cat([am, torch.ones(B, 1, dtype=am.dtype, device=dev)], 1)
                last_pos = last_pos + 1
                out = model.llm(input_ids=nxt[:, None], attention_mask=am, position_ids=last_pos,
                                past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1].argmax(-1)
            steps += 1
            c.mark(f"step{steps}")
            toks.append(nxt)
            if not ignore_eos:
                newly = torch.isin(nxt, stops) & ~done
                finish_step = torch.where(newly, steps, finish_step)
                done = done | newly
    if dev.type == "cuda":
        torch.cuda.synchronize()
    toks = torch.stack(toks, 1).cpu()
    finish_step = torch.where(finish_step < 0, steps, finish_step).cpu()
    names = ["start", "h2d", "vision", "fmf", "projector", "gaca", "first_token"]
    stage = {n: c.ms(a, n) for a, n in zip(names[:-1], names[1:])}
    step_t = [c.ms("first_token", f"step{i}") for i in range(1, steps + 1)]  # cumulative after TTFT
    return toks, finish_step, stage, step_t


def make_batches(ds, coll, bs, n):
    rows = list(range(min(n, len(ds))))
    for s in range(0, len(rows), bs):
        idx = rows[s: s + bs]
        t0 = time.perf_counter()
        items = [ds[i] for i in idx]  # image decode + resize + normalise (CPU)
        batch = coll(items)            # tokenisation + padding (CPU)
        yield idx, batch, (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="trained checkpoint (config.json next to it)")
    p.add_argument("--test", default="data/vqarad/test.jsonl", help="open-ended questions for generation")
    p.add_argument("--mc", default="data/vqarad/test_mc.jsonl", help="MC set for scoring throughput ('' to skip)")
    p.add_argument("--out", default="runs/hw_baseline")
    p.add_argument("--n", type=int, default=200, help="requests per batch size")
    p.add_argument("--batch_sizes", default="1,4,16,64")
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--fixed_len", type=int, default=32,
                   help="extra batch-1 run forcing this many output tokens (stable TPOT); 0 = skip")
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--compile", action="store_true", help="torch.compile the LLM (for 'after' runs)")
    p.add_argument("--peak_tflops", type=float, default=0.0,
                   help="GPU peak dense bf16 TFLOP/s, to report MFU (look up your card)")
    p.add_argument("--no_kernel_profile", action="store_true")
    a = p.parse_args()

    if a.compile:
        os.environ["USE_HUB_KERNELS"] = "0"
    from medfg.model import MedFGVQA
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = dev.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=cuda and a.precision == "bf16")
    cfg = MedFGConfig.load(os.path.join(os.path.dirname(a.ckpt), "config.json"))

    mon = GPUMonitor()
    t_load = time.perf_counter()
    mon.label = "load"
    mon.start()
    model = MedFGVQA(cfg).to(dev).eval()
    model.load_trainable(a.ckpt, map_location=dev)
    if a.compile:
        model.llm = torch.compile(model.llm, dynamic=True)
    if cuda:
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load
    tok = model.tokenizer
    stops = stop_ids(tok)
    coll = Collator(tok, model.num_image_tokens, cfg.max_seq_len, train=False)
    ds = VQADataset(a.test, cfg.image_size)
    wdt = 2 if a.precision == "bf16" else 4

    R = {"meta": {}, "model": {}, "runs": {}}
    R["meta"] = {
        "ckpt": a.ckpt, "precision": a.precision, "compile": a.compile, "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if cuda else platform.processor(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
        "transformers": __import__("transformers").__version__,
        "driver": getattr(mon, "driver", None), "power_limit_w": getattr(mon, "power_limit_w", None),
        "gpu_total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else None,
        "model_load_s": load_s, "config": {k: getattr(cfg, k) for k in
                                           ("splice_mode", "vision_bf16", "use_fmf", "use_gaca", "mp_shuffle_factor")},
    }
    parts = {"vision (frozen SigLIP2)": model.vision, "FMF": model.fmf, "projector": model.mp,
             "GACA": model.gaca, "LLM (SmolLM2)": model.llm}
    R["model"] = {
        "params": {k: n_params(m) for k, m in parts.items()},
        "weight_gib": {k: n_bytes(m) / 2**30 for k, m in parts.items()},
        "image_tokens": model.num_image_tokens,
        "kv_cache_bytes_per_token": kv_bytes_per_token(model, wdt),
        "mem_after_load_gib": torch.cuda.memory_allocated() / 2**30 if cuda else None,
    }

    # ---- warm-up (kernel selection, allocator, compile) ----
    mon.label = "warmup"
    for _, batch, _ in make_batches(ds, coll, 1, a.warmup):
        run_batch(model, batch, dev, amp, a.max_new_tokens, stops)

    def bench(label, bs, ignore_eos=False, max_new=a.max_new_tokens, n=a.n):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        mon.label = label
        reqs, wall0 = [], time.perf_counter()
        total_out = 0
        for idx, batch, cpu_ms in make_batches(ds, coll, bs, n):
            toks, fin, stage, step_t = run_batch(model, batch, dev, amp, max_new, stops, ignore_eos)
            prompt_len = batch["attention_mask"].sum(1).tolist()
            gpu_prefill = sum(stage.values())  # h2d .. first token
            for j in range(len(idx)):
                n_out = int(fin[j]) + 1
                ttft = cpu_ms + gpu_prefill
                e2e = ttft + (step_t[int(fin[j]) - 1] if fin[j] > 0 else 0.0)
                reqs.append({"bs": bs, "tokens_in": prompt_len[j], "tokens_in_image": model.num_image_tokens,
                             "tokens_out": n_out, "preprocess_ms": cpu_ms / len(idx) if bs > 1 else cpu_ms,
                             "batch_preprocess_ms": cpu_ms, **{f"{k}_ms": v for k, v in stage.items()},
                             "ttft_ms": ttft, "e2e_ms": e2e,
                             "tpot_ms": (e2e - ttft) / (n_out - 1) if n_out > 1 else None})
                total_out += n_out
        if cuda:
            torch.cuda.synchronize()
        wall = time.perf_counter() - wall0
        win = mon.window(label)
        out = {
            "batch_size": bs, "requests": len(reqs), "wall_s": wall,
            "requests_per_s": len(reqs) / wall, "output_tokens_per_s": total_out / wall,
            "input_tokens_per_s": sum(r["tokens_in"] for r in reqs) / wall,
            "ttft_ms": summ([r["ttft_ms"] for r in reqs]), "e2e_ms": summ([r["e2e_ms"] for r in reqs]),
            "tpot_ms": summ([r["tpot_ms"] for r in reqs if r["tpot_ms"] is not None]),
            "tokens_in": summ([r["tokens_in"] for r in reqs]), "tokens_out": summ([r["tokens_out"] for r in reqs]),
            "stage_ms_mean": {k: st.mean(r[f"{k}_ms"] for r in reqs) for k in
                              ("batch_preprocess", "h2d", "vision", "fmf", "projector", "gaca", "first_token")},
            "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
            "gpu": win,
        }
        if win.get("energy_j"):
            out["energy_j_per_request"] = win["energy_j"] / len(reqs)
            out["energy_mj_per_output_token"] = 1e3 * win["energy_j"] / max(1, total_out)
        # analytic throughput in TFLOP/s for this batch size
        fl = flop_model(model, out["tokens_in"]["mean"] - model.num_image_tokens, model.num_image_tokens,
                        out["tokens_in"]["mean"] + out["tokens_out"]["mean"] / 2)
        prefill_ms = out["stage_ms_mean"]["vision"] + out["stage_ms_mean"]["first_token"]
        out["achieved_tflops_prefill"] = bs * (fl["vision"] + fl["prefill"]) / (prefill_ms / 1e3) / 1e12
        if out["tpot_ms"]:
            out["achieved_tflops_decode"] = bs * fl["decode_per_token"] / (out["tpot_ms"]["mean"] / 1e3) / 1e12
        if a.peak_tflops:
            out["mfu_prefill_pct"] = 100 * out["achieved_tflops_prefill"] / a.peak_tflops
            if "achieved_tflops_decode" in out:
                out["mfu_decode_pct"] = 100 * out["achieved_tflops_decode"] / a.peak_tflops
        with open(os.path.join(a.out, f"requests_{label}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in reqs)
        print(f"[{label}] {len(reqs)} req | TTFT p50 {out['ttft_ms']['p50']:.1f} ms | "
              f"TPOT p50 {out['tpot_ms'].get('p50', float('nan')):.2f} ms | e2e p50 {out['e2e_ms']['p50']:.1f} ms | "
              f"{out['requests_per_s']:.1f} req/s | {out['output_tokens_per_s']:.0f} out tok/s | "
              f"util {win.get('util_gpu_pct', float('nan')):.0f}% | peak {out['peak_mem_gib'] or 0:.2f} GiB", flush=True)
        return out

    for bs in [int(x) for x in a.batch_sizes.split(",") if x]:
        R["runs"][f"gen_bs{bs}"] = bench(f"gen_bs{bs}", bs)
    if a.fixed_len:
        R["runs"][f"fixed{a.fixed_len}_bs1"] = bench(f"fixed{a.fixed_len}_bs1", 1, ignore_eos=True,
                                                     max_new=a.fixed_len, n=min(a.n, 50))

    # ---- MC scoring throughput (the accuracy-eval workload) ----
    if a.mc:
        from evaluate import run_mc
        mon.label = "mc_scoring"
        mc = MCDataset(a.mc, cfg.image_size)
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        res = run_mc(model, mc, dev, 32, "likelihood")
        dt = time.perf_counter() - t
        R["runs"]["mc_scoring"] = {"questions": res["n"], "seconds": dt, "questions_per_s": res["n"] / dt,
                                   "accuracy_bf16": res["accuracy"], "gpu": mon.window("mc_scoring")}
        print(f"[mc_scoring] {res['n']} questions in {dt:.1f}s ({res['n'] / dt:.0f} q/s), acc {res['accuracy']:.4f}")

    # ---- kernel-level profile of batch-1 requests ----
    if not a.no_kernel_profile:
        from torch.profiler import profile, ProfilerActivity
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        mon.label = "kernel_profile"
        batches = list(make_batches(ds, coll, 1, 3))
        with profile(activities=acts, record_shapes=False) as prof:
            n_dec = 0
            for _, batch, _ in batches:
                toks, fin, _, _ = run_batch(model, batch, dev, amp, a.max_new_tokens, stops)
                n_dec += int(fin[0])
        trace = os.path.join(a.out, "trace_bs1.json")
        prof.export_chrome_trace(trace)
        ka = prof.key_averages()
        try:
            table = ka.table(sort_by="self_cuda_time_total" if cuda else "self_cpu_time_total", row_limit=25)
        except Exception:  # noqa: BLE001
            table = ka.table(sort_by="self_cpu_time_total", row_limit=25)
        stage_rows = {e.key: e for e in ka if e.key in ("h2d", "vision", "fmf", "projector", "gaca",
                                                        "prefill", "decode_step")}
        kinfo = {}
        if cuda:
            kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            kinfo = {"cuda_kernels_total": len(kernels), "requests": len(batches), "decode_steps": n_dec,
                     "gpu_kernel_ms_total": sum((getattr(e, "device_time", None) or getattr(e, "cuda_time", 0) or 0)
                                                for e in kernels) / 1e3}
        kinfo["stage_calls"] = {k: v.count for k, v in stage_rows.items()}
        kinfo["stage_cpu_ms"] = {k: v.cpu_time_total / 1e3 for k, v in stage_rows.items()}
        R["kernel_profile"] = kinfo
        with open(os.path.join(a.out, "kernel_top.txt"), "w") as f:
            f.write(table)
        print(f"[kernel_profile] trace -> {trace}")

    mon.stop()
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(R, f, indent=2, default=str)
    report = render(R)
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write(report)
    print("\n" + report)


def render(R):
    m, meta = R["model"], R["meta"]
    L = [f"# MedFG-VQA inference hardware report", "",
         f"- checkpoint: `{meta['ckpt']}` | precision **{meta['precision']}** | compile {meta['compile']} | "
         f"config {meta['config']}",
         f"- GPU: **{meta['gpu']}** ({meta['gpu_total_gib'] and round(meta['gpu_total_gib'], 1)} GiB, "
         f"driver {meta['driver']}, power limit {meta['power_limit_w']} W) | torch {meta['torch']} "
         f"(CUDA {meta['cuda']}) | transformers {meta['transformers']}",
         f"- model load: {meta['model_load_s']:.1f} s | memory after load: "
         f"{(m['mem_after_load_gib'] or 0):.2f} GiB | image tokens: {m['image_tokens']} | "
         f"KV cache: {m['kv_cache_bytes_per_token'] / 1024:.1f} KiB/token", "",
         "## Model size", "", "| component | params | weights (GiB) |", "|---|---|---|"]
    for k in m["params"]:
        L.append(f"| {k} | {m['params'][k] / 1e6:.1f}M | {m['weight_gib'][k]:.3f} |")
    L.append(f"| **total** | **{sum(m['params'].values()) / 1e6:.1f}M** | **{sum(m['weight_gib'].values()):.3f}** |")

    gens = {k: v for k, v in R["runs"].items() if k.startswith(("gen_", "fixed"))}
    L += ["", "## Latency & throughput (greedy generation, live image encoder)", "",
          "| run | TTFT p50 / p90 / p99 (ms) | TPOT p50 (ms) | E2E p50 / p99 (ms) | tokens in / out (mean) | "
          "req/s | out tok/s | GPU util | power (W) | J/request | peak mem (GiB) | TFLOP/s prefill / decode |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in gens.items():
        g = r["gpu"]
        L.append(
            f"| {k} | {r['ttft_ms']['p50']:.1f} / {r['ttft_ms']['p90']:.1f} / {r['ttft_ms']['p99']:.1f} | "
            f"{r['tpot_ms'].get('p50', float('nan')):.2f} | {r['e2e_ms']['p50']:.1f} / {r['e2e_ms']['p99']:.1f} | "
            f"{r['tokens_in']['mean']:.0f} / {r['tokens_out']['mean']:.1f} | {r['requests_per_s']:.1f} | "
            f"{r['output_tokens_per_s']:.0f} | {g.get('util_gpu_pct', float('nan')):.0f}% | "
            f"{g.get('power_w_mean', float('nan')):.0f} | {r.get('energy_j_per_request', float('nan')):.2f} | "
            f"{(r['peak_mem_gib'] or 0):.2f} | {r['achieved_tflops_prefill']:.1f} / "
            f"{r.get('achieved_tflops_decode', float('nan')):.2f} |")
    b1 = gens.get("gen_bs1")
    if b1:
        s = b1["stage_ms_mean"]
        tot = sum(s.values())
        L += ["", "## Where batch-1 time-to-first-token goes (mean ms)", "",
              "| stage | ms | share |", "|---|---|---|"]
        for k, v in s.items():
            name = {"batch_preprocess": "CPU preprocess (image decode/resize + tokenise)", "h2d": "host→device copy",
                    "vision": "vision encoder (SigLIP2)", "fmf": "FMF", "projector": "modality projector",
                    "gaca": "GACA", "first_token": "LLM prefill + first token"}[k]
            L.append(f"| {name} | {v:.2f} | {100 * v / tot:.0f}% |")
        L.append(f"| **TTFT (mean)** | **{tot:.2f}** | |")
    if "mc_scoring" in R["runs"]:
        r = R["runs"]["mc_scoring"]
        L += ["", f"## MC scoring (accuracy-eval workload)", "",
              f"{r['questions']} questions in {r['seconds']:.1f} s → **{r['questions_per_s']:.0f} questions/s**, "
              f"GPU util {r['gpu'].get('util_gpu_pct', float('nan')):.0f}% (bf16 acc {r['accuracy_bf16']:.4f})"]
    if "kernel_profile" in R:
        k = R["kernel_profile"]
        L += ["", "## Kernel profile (batch 1, 3 requests)", ""]
        if "cuda_kernels_total" in k:
            per = k["cuda_kernels_total"] / max(1, k["requests"] + k["decode_steps"])
            L.append(f"- {k['cuda_kernels_total']} CUDA kernels for {k['requests']} prefills + "
                     f"{k['decode_steps']} decode steps (≈{per:.0f} kernels per forward pass); "
                     f"GPU kernel time {k['gpu_kernel_ms_total']:.1f} ms")
        L.append(f"- top kernels: `kernel_top.txt`; timeline: `trace_bs1.json` (open in https://ui.perfetto.dev)")
    L += ["", "Notes: TTFT = CPU preprocess + GPU work up to the first generated token (batch-level). "
          "TPOT = (E2E − TTFT)/(tokens_out − 1). FLOP/s are analytic estimates (2·params·tokens + attention). "
          "Energy = mean NVML power × window duration (whole-GPU, includes idle draw)."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
