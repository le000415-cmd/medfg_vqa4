"""Score many checkpoints in ONE process (base models loaded once, then each checkpoint's
trainable weights swapped in). ~10x faster than calling evaluate.py per checkpoint.

    python eval_many.py --mc data/vqarad/test_mc.jsonl --fp32 runs/seeds/*/last.pt
Writes <ckpt_dir>/eval_<name>.json next to each checkpoint (skips existing unless --force).
"""
import argparse
import json
import os
import time

import torch

import evaluate as ev
from medfg.config import MedFGConfig
from medfg.data import MCDataset
from medfg.model import MedFGVQA

ARCH_KEYS = ("vision_model", "llm_model", "image_size", "mp_shuffle_factor", "use_fmf", "fmf_memory_size",
             "fmf_transform", "use_gaca", "gaca_heads", "gaca_use_graph", "vision_bf16",
             "fmf_learn_temp", "fmf_scale_match", "gaca_use_xattn")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--mc", required=True)
    p.add_argument("--mode", choices=["likelihood", "likelihood_naive", "letter"], default="likelihood")
    p.add_argument("--fp32", action="store_true",
                   help="fully fp32 scoring: no autocast/TF32 AND the LLM upcast to fp32 (it is stored in bf16 "
                        "by default), so every config is scored with identical numerics")
    p.add_argument("--image_mode", choices=["real", "blank", "shuffle"], default="real",
                   help="Phase 0 control: blank (grey) or shuffled (another question's) images")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--name", default=None, help="output file suffix (default: <mode>[_fp32])")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    name = a.name or (a.mode + ("_fp32full" if a.fp32 else "") + ("" if a.image_mode == "real" else f"_{a.image_mode}"))
    ev.IMAGE_MODE = a.image_mode
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ev.set_eval_fp32(a.fp32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    todo = [c for c in a.ckpts
            if a.force or not os.path.exists(os.path.join(os.path.dirname(c), f"eval_{name}.json"))]
    print(f"{len(todo)} checkpoints to score ({len(a.ckpts) - len(todo)} already done) -> eval_{name}.json")
    if not todo:
        return
    model, arch = None, None
    for c in todo:
        cfg = MedFGConfig.load(os.path.join(os.path.dirname(c), "config.json"))
        key = tuple(getattr(cfg, k) for k in ARCH_KEYS)
        if model is None or key != arch:
            model, arch = MedFGVQA(cfg).to(dev), key
            if a.fp32:
                model.llm.float()  # identical scoring numerics whatever dtype the run trained in
            ds = MCDataset(a.mc, cfg.image_size)
        model.cfg = cfg  # speed-only switches (splice mode etc.) follow each run's config
        model.load_trainable(c, map_location=dev)
        t = time.time()
        res = ev.run_mc(model, ds, dev, a.batch_size, a.mode)
        res.update(mode=a.mode, fp32=a.fp32, image_mode=a.image_mode, ckpt=c,
                   llm_dtype_scored=str(next(model.llm.parameters()).dtype))
        with open(os.path.join(os.path.dirname(c), f"eval_{name}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"{c}: acc {res['accuracy']:.4f} {res['groups']} ({time.time() - t:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
