"""Train MedFG-VQA.

Single GPU:   python train.py --train data/train.jsonl --val data/val_mc.jsonl --out runs/medfg
Multi GPU:    torchrun --nproc_per_node 8 train.py ...   (paper: 8x RTX 4090, 2 epochs)
"""
import argparse
import math
import os
import time
import json

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from medfg.config import MedFGConfig
from medfg.data import VQADataset, MCDataset, Collator
from medfg.model import MedFGVQA

from evaluate import run_mc


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", default=None, help="multiple-choice JSONL for periodic eval")
    p.add_argument("--out", default="runs/medfg")
    p.add_argument("--config", default=None, help="JSON config to load (overrides defaults)")
    p.add_argument("--batch_size", type=int, default=16, help="per-device")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--compile", action="store_true", help="torch.compile the LLM")
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing in the LLM")
    # quick ablation switches
    p.add_argument("--no_fmf", action="store_true")
    p.add_argument("--no_gaca", action="store_true")
    p.add_argument("--no_graph", action="store_true", help="GACA = cross-attention only")
    p.add_argument("--no_xattn", action="store_true", help="GACA = graph only (no question->image attention)")
    p.add_argument("--epochs", type=int, default=None, help="override training epochs (paper: 2)")
    p.add_argument("--fmf_transform", choices=["dct", "fft", "none"], default=None)
    p.add_argument("--memory_size", type=int, default=None)
    p.add_argument("--eval_mode", choices=["likelihood", "likelihood_naive", "letter"], default="likelihood")
    # ---- speed switches (model unchanged) ----
    p.add_argument("--no_cache_vision", action="store_true",
                   help="disable the frozen-SigLIP feature cache (on by default; bench run 3: 1.78x)")
    p.add_argument("--cache_max_gib", type=float, default=40.0,
                   help="fall back to the live encoder if the cache would need more GPU memory than this")
    p.add_argument("--cache_dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--vision_bf16", action="store_true", help="store frozen SigLIP in bf16 (off by default)")
    p.add_argument("--no_hub_kernels", action="store_true",
                   help="don't let transformers swap in kernels-community hub kernels (Liger etc.); "
                        "automatically set with --compile, which they break")
    p.add_argument("--splice_mask", action="store_true", help="v2 behaviour: boolean-index image splice")
    p.add_argument("--pad_to", type=int, default=1,
                   help="pad sequence lengths to a multiple of this (use 32-64 with --compile)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr_llm", type=float, default=None, help="override the LLM learning rate (paper: 5e-5)")
    p.add_argument("--fmf_fix", choices=["none", "temp", "full"], default="none",
                   help="temp: learnable retrieval temperature (init 0.07); full: temp + scale-matched retrieval")
    p.add_argument("--llm_fp32", action="store_true",
                   help="load the LLM in fp32 (fp32 master weights for AdamW; compute stays bf16 via autocast)")
    p.add_argument("--eval_fp32", action="store_true", help="score evals in full fp32 (see evaluate.py --fp32)")
    p.add_argument("--profile", action="store_true",
                   help="write a torch.profiler trace (steps 20-25) to <out>/profile/ for Perfetto/TensorBoard")
    return p.parse_args()


def main():
    a = get_args()
    if a.compile or a.no_hub_kernels:
        # transformers reads this when it is first imported (inside MedFGVQA below)
        os.environ["USE_HUB_KERNELS"] = "0"
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main_proc = rank == 0
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if a.eval_fp32:
        import evaluate as _ev
        _ev.EVAL_FP32 = True  # only eval scoring; training keeps bf16 autocast + TF32
    cfg = MedFGConfig.load(a.config) if a.config else MedFGConfig()
    if a.no_fmf: cfg.use_fmf = False
    if a.no_gaca: cfg.use_gaca = False
    if a.no_graph: cfg.gaca_use_graph = False
    if a.no_xattn: cfg.gaca_use_xattn = False
    if a.epochs: cfg.epochs = a.epochs
    if a.fmf_transform: cfg.fmf_transform = a.fmf_transform
    if a.memory_size: cfg.fmf_memory_size = a.memory_size
    if a.vision_bf16: cfg.vision_bf16 = True
    if a.llm_fp32: cfg.llm_dtype = "fp32"
    if a.lr_llm: cfg.lr_llm = a.lr_llm
    if a.fmf_fix in ("temp", "full"):
        cfg.fmf_learn_temp, cfg.fmf_temperature = True, 0.07
    if a.fmf_fix == "full":
        cfg.fmf_scale_match = True
    if a.splice_mask: cfg.splice_mode = "mask"

    model = MedFGVQA(cfg).to(dev)
    if a.grad_ckpt:
        model.llm.gradient_checkpointing_enable()
    if a.compile:
        model.llm = torch.compile(model.llm, dynamic=True)
    if main_proc:
        os.makedirs(a.out, exist_ok=True)
        cfg.save(os.path.join(a.out, "config.json"))
        n_tot = sum(p.numel() for p in model.parameters())
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"params total {n_tot/1e6:.1f}M | trainable {n_tr/1e6:.1f}M | image tokens {model.num_image_tokens}")

    ds = VQADataset(a.train, cfg.image_size)
    val_ds = MCDataset(a.val, cfg.image_size) if a.val else None
    from medfg.cache import build_vision_cache
    train_cache = val_cache = None
    from medfg.cache import cache_gib
    use_cache = not a.no_cache_vision and cfg.freeze_vision
    cdt = torch.bfloat16 if a.cache_dtype == "bf16" else torch.float32
    _p = (lambda m: print(m, flush=True)) if main_proc else (lambda m: None)
    if use_cache:
        need = cache_gib(model, ds, cdt) + (cache_gib(model, val_ds, cdt) if val_ds is not None else 0)
        if need > a.cache_max_gib:
            _p(f"[cache] disabled: would need {need:.1f} GiB > --cache_max_gib {a.cache_max_gib}")
            use_cache = False
    if use_cache:
        train_cache = build_vision_cache(model, ds, dev, workers=a.workers, log=_p, dtype=cdt)
        ds.return_image_ids = True
        if val_ds is not None and main_proc:
            val_cache = build_vision_cache(model, val_ds, dev, workers=a.workers, log=_p, dtype=cdt)
    _p(f"[dtype] llm params {next(model.llm.parameters()).dtype} | vision {next(model.vision.parameters()).dtype}")
    _p(f"[speed] cache_vision={use_cache} vision_bf16={cfg.vision_bf16} splice={cfg.splice_mode} "
       f"compile={a.compile} hub_kernels={os.environ.get('USE_HUB_KERNELS', 'YES')}")
    sampler = DistributedSampler(ds, shuffle=True) if ddp else None
    coll = Collator(model.tokenizer, model.num_image_tokens, cfg.max_seq_len, train=True, pad_to_multiple=a.pad_to)
    # dedicated generator: the shuffle order depends only on --seed, not on how many other
    # RNG draws happened before (e.g. building the cache)
    g = torch.Generator().manual_seed(a.seed)
    dl = DataLoader(ds, a.batch_size, shuffle=sampler is None, sampler=sampler, num_workers=a.workers, generator=g,
                    collate_fn=coll, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)

    opt = torch.optim.AdamW(model.param_groups(), weight_decay=cfg.weight_decay, betas=(0.9, 0.95),
                            fused=dev.type == "cuda")
    total = cfg.epochs * len(dl) // a.grad_accum
    if a.max_steps > 0:
        total = min(total, a.max_steps)
    warm = max(1, int(cfg.warmup_ratio * total))
    base = [g["lr"] for g in opt.param_groups]

    def set_lr(step):
        s = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * s

    fwd = model
    if ddp:
        fwd = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index],
                                                        find_unused_parameters=False)
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    cuda = dev.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    metrics_f = open(os.path.join(a.out, "metrics.jsonl"), "w") if main_proc else None
    log_f = open(os.path.join(a.out, "train_log.txt"), "w") if main_proc else None

    def log(msg, **rec):
        if not main_proc:
            return
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()
        if rec:
            metrics_f.write(json.dumps(rec) + "\n"); metrics_f.flush()

    def do_eval(step):
        t = time.time()
        res = run_mc(model, val_ds, dev, a.batch_size, a.eval_mode, vision_cache=val_cache)
        if cuda: torch.cuda.synchronize()
        log(f"[eval] step {step} acc {res['accuracy']:.4f} groups {res['groups']} ({time.time()-t:.1f}s)",
            kind="eval", step=step, **{k: res[k] for k in ("accuracy", "groups")}, eval_s=time.time() - t)
        model.train()
        return res["accuracy"]

    prof = None
    if a.profile and main_proc:
        from torch.profiler import profile, schedule, ProfilerActivity, tensorboard_trace_handler
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        prof = profile(activities=acts, schedule=schedule(wait=max(1, min(15, total - 6)), warmup=min(5, max(1, total // 4)), active=min(5, max(1, total // 4)), repeat=1),
                       on_trace_ready=tensorboard_trace_handler(os.path.join(a.out, "profile")),
                       record_shapes=True, profile_memory=True, with_stack=False)
        prof.start()

    step, best = 0, -1.0
    win = dict(data=0.0, samples=0, tokens=0, img_tokens=0, txt_tokens=0, ans_tokens=0)
    run_t0 = time.time()
    train_time = 0.0
    model.train()
    sync()
    win_t0 = time.time()
    t_data = time.time()
    for ep in range(cfg.epochs):
        if sampler: sampler.set_epoch(ep)
        for i, batch in enumerate(dl):
            # time spent waiting for the DataLoader (CPU side; no GPU sync needed)
            win["data"] += time.time() - t_data
            # token accounting on the CPU tensors, before the copy -> no device syncs
            n_tok = int(batch["attention_mask"].sum()); n_img = int(batch["image_mask"].sum())
            win["samples"] += batch["input_ids"].shape[0]; win["tokens"] += n_tok
            win["img_tokens"] += n_img; win["txt_tokens"] += n_tok - n_img
            win["ans_tokens"] += int((batch["labels"] != -100).sum())
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            if train_cache is not None:
                batch["vision_feats"] = train_cache[batch.pop("image_idx")]
            with torch.autocast(**amp):
                out = fwd(**batch)
            (out["loss"] / a.grad_accum).backward()
            if (i + 1) % a.grad_accum:
                t_data = time.time()
                continue
            set_lr(step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if prof: prof.step()
            if step % a.log_every == 0:
                sync()  # one sync per log window, not per step
                tot = time.time() - win_t0
                train_time += tot
                alpha = model.fmf.alpha.item() if model.fmf is not None else float("nan")
                peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
                rec = dict(kind="train", step=step, epoch=ep, loss=out["loss"].item(),
                           lm=out["lm_loss"].item(), div=out["div_loss"].item(), alpha=alpha,
                           s_per_step=tot / a.log_every, data_wait_frac=win["data"] / max(tot, 1e-9),
                           samples_per_s=win["samples"] / tot, tokens_per_s=win["tokens"] / tot,
                           img_tokens=win["img_tokens"], txt_tokens=win["txt_tokens"],
                           ans_tokens=win["ans_tokens"], peak_mem_gib=peak,
                           lr_llm=opt.param_groups[0]["lr"])
                log(f"ep {ep} step {step}/{total} loss {rec['loss']:.4f} lm {rec['lm']:.4f} div {rec['div']:.4f} "
                    f"alpha {alpha:.3f} | {rec['s_per_step']:.3f}s/step {rec['samples_per_s']:.0f} samp/s "
                    f"{rec['tokens_per_s']:.0f} tok/s data-wait {100*rec['data_wait_frac']:.0f}% "
                    f"peak {peak:.1f}GiB", **rec)
                win = {k: 0 for k in win}
                win_t0 = time.time()
            if a.val and main_proc and step % a.eval_every == 0:
                acc = do_eval(step)
                if acc > best:
                    best = acc
                    model.save_trainable(os.path.join(a.out, "best.pt"))
                sync(); win_t0 = time.time()  # keep eval time out of the training throughput
                win = {k: 0 for k in win}
            t_data = time.time()
            if step >= total:
                break
        if step >= total:
            break
    if prof:
        prof.stop()
        try:
            table = prof.key_averages().table(
                sort_by="self_cuda_time_total" if cuda else "self_cpu_time_total", row_limit=30)
            log("[profile] top ops (trace files in <out>/profile/):\n" + table)
        except Exception as e:  # noqa: BLE001
            log(f"[profile] no summary ({e})")
    if main_proc:
        model.save_trainable(os.path.join(a.out, "last.pt"))
        if a.val:
            acc = do_eval(step)
            if acc > best:
                best = acc
                model.save_trainable(os.path.join(a.out, "best.pt"))
        log(f"[done] {step} steps in {time.time()-run_t0:.0f}s (logged train windows {train_time:.0f}s) | "
            f"best acc {best:.4f} | peak mem {torch.cuda.max_memory_allocated()/2**30 if cuda else 0:.1f}GiB",
            kind="summary", steps=step, wall_s=time.time() - run_t0, train_s=train_time, best_acc=best)
        metrics_f.close(); log_f.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
