"""Merge several prepared datasets into one training set (run C: "does more data help?").

    python scripts/prepare_hf_vqa.py --dataset path-vqa --out data/pathvqa   # once (~1 GB download)
    python scripts/make_joint.py --train data/vqarad/train.jsonl data/pathvqa/train.jsonl \
        --out data/joint --subsample_test data/pathvqa/test_mc.jsonl:1000

* image paths are rewritten relative to --out, so the merged JSONL works from anywhere
* each row gets "source" = the parent folder name (vqarad / pathvqa)
* --subsample_test PATH:N writes a fixed, seeded N-question subset next to PATH
  (e.g. test_mc_1000.jsonl) to keep multi-checkpoint scoring fast
"""
import argparse
import json
import os
import random
from collections import Counter


def read(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subsample_test", nargs="*", default=[], help="PATH:N")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out_abs = os.path.abspath(a.out)
    rows = []
    for t in a.train:
        src = os.path.basename(os.path.dirname(os.path.abspath(t)))
        root = os.path.dirname(os.path.abspath(t))
        for r in read(t):
            img = r["image"] if os.path.isabs(r["image"]) else os.path.join(root, r["image"])
            rows.append({**r, "image": os.path.relpath(img, out_abs), "source": src})
    random.Random(a.seed).shuffle(rows)  # the training loader shuffles anyway; this mixes the file
    with open(os.path.join(a.out, "train.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"joint train: {len(rows)} rows", dict(Counter(r["source"] for r in rows)))
    for spec in a.subsample_test:
        path, n = spec.rsplit(":", 1)
        n = int(n)
        rs = read(path)
        sub = random.Random(a.seed).sample(rs, min(n, len(rs)))
        outp = path.replace(".jsonl", f"_{n}.jsonl")
        with open(outp, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in sub)
        print(f"test subset: {outp} ({len(sub)} of {len(rs)})", dict(Counter(r.get("qtype", "?") for r in sub)))


if __name__ == "__main__":
    main()
