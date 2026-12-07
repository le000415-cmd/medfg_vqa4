"""Datasets + collator.

Training JSONL (one sample per line):
    {"image": "path/or/relative.png", "question": "...", "answer": "..."}
Multiple-choice eval JSONL:
    {"image": "...", "question": "...", "options": ["...", "..."], "answer_idx": 1}

Sequence layout (SmolLM2 chat template, image tokens spliced in):
    <|im_start|>user\n <img>*N \n QUESTION<|im_end|>\n<|im_start|>assistant\n ANSWER<|im_end|>
"""
import json
import os
import random

import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = STD = (0.5, 0.5, 0.5)  # SigLIP normalisation
LETTERS = "ABCDEFGHIJ"
MC_SUFFIX = "Answer with the option's letter from the given choices directly."


def load_image(path, size):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    t = t.view(size, size, 3).permute(2, 0, 1).float().div_(255)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (t - mean) / std


def format_mc(question, options):
    opts = "\n".join(f"{LETTERS[i]}: {o}" for i, o in enumerate(options))
    return f"{question}\n{opts}\n{MC_SUFFIX}"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class VQADataset(Dataset):
    def __init__(self, jsonl, image_size=384, image_root=None):
        self.rows = read_jsonl(jsonl)
        self.size = image_size
        self.root = image_root or os.path.dirname(os.path.abspath(jsonl))
        # unique images -> integer ids (used by the vision-feature cache)
        self.image_paths = sorted({r["image"] for r in self.rows})
        self.image_id = {p: i for i, p in enumerate(self.image_paths)}
        self.return_image_ids = False  # set True when vision features are cached

    def __len__(self):
        return len(self.rows)

    def _img(self, p):
        return load_image(p if os.path.isabs(p) else os.path.join(self.root, p), self.size)

    def _image_entry(self, r):
        if self.return_image_ids:
            return {"image_idx": self.image_id[r["image"]]}
        return {"pixel_values": self._img(r["image"])}

    def __getitem__(self, i):
        r = self.rows[i]
        return {**self._image_entry(r), "question": r["question"],
                "answer": r.get("answer"), "row": r}


class UniqueImages(Dataset):
    """Iterate each unique image of a VQADataset once (for building the feature cache)."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds.image_paths)

    def __getitem__(self, i):
        return self.ds._img(self.ds.image_paths[i])


class MCDataset(VQADataset):
    def __getitem__(self, i):
        r = self.rows[i]
        return {**self._image_entry(r),
                "question": format_mc(r["question"], r["options"]),
                "answer": None, "answer_idx": r["answer_idx"],
                "n_options": len(r["options"]), "row": r}


class Collator:
    def __init__(self, tokenizer, num_image_tokens, max_len=512, train=True, pad_to_multiple=1):
        self.tok, self.n_img, self.max_len, self.train = tokenizer, num_image_tokens, max_len, train
        self.pad_to_multiple = max(1, pad_to_multiple)  # fewer distinct shapes -> fewer torch.compile recompiles
        enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]
        self.pre = enc("<|im_start|>user\n")
        self.mid = enc("\n")
        self.post = enc("<|im_end|>\n<|im_start|>assistant\n")
        self.eos = enc("<|im_end|>")
        self.enc = enc
        self.pad = tokenizer.pad_token_id

    def __call__(self, batch):
        seqs, labs, imasks, qs = [], [], [], []
        for b in batch:
            q = self.enc(b["question"])[: self.max_len // 2]
            prompt = self.pre + [self.pad] * self.n_img + self.mid + q + self.post
            imask = [0] * len(self.pre) + [1] * self.n_img + [0] * (len(prompt) - len(self.pre) - self.n_img)
            if self.train and b["answer"] is not None:
                a = self.enc(str(b["answer"])) + self.eos
                ids = (prompt + a)[: self.max_len]
                lab = ([-100] * len(prompt) + a)[: self.max_len]
            else:
                ids, lab = prompt, [-100] * len(prompt)
            seqs.append(ids); labs.append(lab); imasks.append(imask + [0] * (len(ids) - len(imask))); qs.append(q)

        L = max(map(len, seqs))
        m = self.pad_to_multiple
        L = -(-L // m) * m
        Lq = max(1, max(map(len, qs)))
        Lq = -(-Lq // m) * m
        # LEFT padding so generation and "next token" scoring work batch-wise.
        def lpad(x, n, v):
            return [v] * (n - len(x)) + x
        # image tokens sit right after the "<|im_start|>user\n" prefix of each (left-padded) row
        start = torch.tensor([L - len(s) + len(self.pre) for s in seqs])
        out = {
            "image_pos": start[:, None] + torch.arange(self.n_img)[None],
            "input_ids": torch.tensor([lpad(s, L, self.pad) for s in seqs]),
            "attention_mask": torch.tensor([lpad([1] * len(s), L, 0) for s in seqs]),
            "image_mask": torch.tensor([lpad(im, L, 0) for im in imasks]).bool(),
            "labels": torch.tensor([lpad(l, L, -100) for l in labs]),
            "q_ids": torch.tensor([q + [self.pad] * (Lq - len(q)) for q in qs]),
            "q_mask": torch.tensor([[1] * len(q) + [0] * (Lq - len(q)) for q in qs]).bool(),
        }
        if "pixel_values" in batch[0]:
            out["pixel_values"] = torch.stack([b["pixel_values"] for b in batch])
        if "image_idx" in batch[0]:
            out["image_idx"] = torch.tensor([b["image_idx"] for b in batch])
        # guard: an all-masked query row would give NaN in SDPA
        out["q_mask"][out["q_mask"].sum(1) == 0, 0] = True
        if "answer_idx" in batch[0]:
            out["answer_idx"] = torch.tensor([b["answer_idx"] for b in batch])
            out["n_options"] = torch.tensor([b["n_options"] for b in batch])
        return out


def make_mc_from_open(rows, n_options=4, seed=0):
    """Paper's protocol for open questions: pair the reference answer with
    distractors sampled from the training answer pool."""
    rng = random.Random(seed)
    pool = sorted({str(r["answer"]).strip() for r in rows})
    out = []
    for r in rows:
        ans = str(r["answer"]).strip()
        cands = [a for a in pool if a.lower() != ans.lower()]
        opts = rng.sample(cands, min(n_options - 1, len(cands))) + [ans]
        rng.shuffle(opts)
        out.append({"image": r["image"], "question": r["question"],
                    "options": opts, "answer_idx": opts.index(ans),
                    **({"qtype": r["qtype"]} if "qtype" in r else {})})
    return out
