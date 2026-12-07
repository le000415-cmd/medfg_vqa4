"""Download a public Med-VQA benchmark from the HF Hub and convert it to MedFG JSONL.

    python scripts/prepare_hf_vqa.py --dataset vqa-rad  --out data/vqarad
    python scripts/prepare_hf_vqa.py --dataset path-vqa --out data/pathvqa
    python scripts/prepare_hf_vqa.py --dataset slake    --out data/slake

Writes train.jsonl / test.jsonl (open-ended) and test_mc.jsonl (multiple choice,
built with the paper's protocol: reference answer + distractors from the train
answer pool; yes/no questions get options [yes, no]).
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from medfg.data import make_mc_from_open  # noqa: E402

HUB = {
    "vqa-rad": ("flaviagiammarino/vqa-rad", "train", "test"),
    "path-vqa": ("flaviagiammarino/path-vqa", "train", "test"),
    "slake": ("BoKelvin/SLAKE", "train", "test"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=HUB, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_options", type=int, default=4)
    a = p.parse_args()
    from datasets import load_dataset

    name, tr, te = HUB[a.dataset]
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    splits = {}
    seen = set()
    for split in (tr, te):
        ds = load_dataset(name, split=split)
        rows = []
        for i, ex in enumerate(ds):
            if a.dataset == "slake" and ex.get("q_lang", "en") != "en":
                continue
            img = ex.get("image")
            if isinstance(img, str):  # SLAKE stores relative paths; images must be fetched separately
                rel = img
            else:
                # de-duplicate: many questions share one image (PathVQA: ~33k QA on ~5k images).
                # One file per distinct image keeps the feature cache small and fast to build.
                im = img.convert("RGB")
                h = hashlib.md5(im.tobytes() + str(im.size).encode()).hexdigest()[:16]
                rel = f"images/{h}.png"
                if rel not in seen:
                    seen.add(rel)
                    if not os.path.exists(os.path.join(a.out, rel)):
                        im.save(os.path.join(a.out, rel))
            ans = str(ex["answer"]).strip()
            rows.append({"image": rel, "question": ex["question"], "answer": ans,
                         "qtype": "closed" if ans.lower() in ("yes", "no") else "open"})
        splits[split] = rows
        with open(os.path.join(a.out, f"{split}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(split, len(rows), "questions,", len({r["image"] for r in rows}), "distinct images")

    test = splits[te]
    closed = [dict(image=r["image"], question=r["question"], options=["yes", "no"],
                   answer_idx=0 if r["answer"].lower() == "yes" else 1, qtype="closed")
              for r in test if r["qtype"] == "closed"]
    open_rows = [r for r in test if r["qtype"] == "open"]
    pool_rows = [r for r in splits[tr] if r["qtype"] == "open"] + open_rows
    mc_open = make_mc_from_open(pool_rows, a.n_options)[-len(open_rows):] if open_rows else []
    with open(os.path.join(a.out, "test_mc.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in closed + mc_open)
    print("test_mc", len(closed) + len(mc_open))

    # train_mixed.jsonl: free-text samples + the same questions as lettered MC items,
    # like SynMedVQA's open/MC mix -> lets you evaluate with --mode letter (paper protocol).
    from medfg.data import format_mc, LETTERS
    train = splits[tr]
    t_closed = [dict(image=r["image"], question=r["question"], options=["yes", "no"],
                     answer_idx=0 if r["answer"].lower() == "yes" else 1)
                for r in train if r["qtype"] == "closed"]
    t_open = make_mc_from_open([r for r in train if r["qtype"] == "open"], a.n_options, seed=1)
    mixed = list(train) + [{"image": m["image"], "question": format_mc(m["question"], m["options"]),
                            "answer": LETTERS[m["answer_idx"]]} for m in t_closed + t_open]
    with open(os.path.join(a.out, "train_mixed.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in mixed)
    print("train_mixed", len(mixed))


if __name__ == "__main__":
    main()
