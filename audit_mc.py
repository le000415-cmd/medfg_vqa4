"""Audit of the multiple-choice (MC) protocol: can the correct option be found WITHOUT looking at the image?

The MC test sets built by scripts/prepare_hf_vqa.py (the MedFG-VQA / LLaVA-Med style protocol) turn each open
question into 4 options: the reference answer + 3 distractors sampled uniformly from the pool of distinct
open-question answers. Distractors are therefore unrelated to the question type, organ or modality (e.g. "which side
of the heart border is obscured?" -> "horsehoe kidney" / "gi" / "l2-3" / "right"). This script measures how much of
the MC accuracy is reachable by image-free shortcuts:

  1. type uniqueness : the correct option is the only option of its answer type (number, side, modality, plane)
  2. question type   : the question asks for a number / side / modality / plane and only the correct option has that type
  3. word overlap    : pick the option sharing the most words with the question
  4. answer prior    : pick the option that is the most frequent answer in the TRAINING set (no image, no question)
  5. blind LM        : a text-only LM (default SmolLM2-360M-Instruct, MedFG-VQA's own LLM) scores each option given
                       the question only (mean log-prob per option token, as evaluate.py --mode likelihood), no image

    python audit_mc.py --mc data/pathvqa/test_mc.jsonl --train data/pathvqa/train.jsonl [--blind_lm HuggingFaceTB/SmolLM2-360M-Instruct --blind_max 600]

Inputs: --mc rows {question, options, answer_idx, qtype}; --train rows {answer}. Chance = 1 / #options.
"""
import argparse
import collections
import json
import random
import re

NUM = re.compile(r"^\s*(\d+(\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|zero)\b")
Q_TYPES = [("number", r"^how many|^how big|^what size|^how large|measure"),
           ("side", r"which side|left or right|right or left|what side"),
           ("modality", r"modality|what type of (image|imaging|scan)|how was (this|the) image|what kind of (image|scan)|weighting"),
           ("plane", r"plane|orientation|view")]


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def answer_type(a: str) -> str:
    s = a.lower().strip()
    if s in ("yes", "no"):
        return "yesno"
    if NUM.match(s) or re.search(r"\d+\s*(cm|mm)", s):
        return "number"
    if re.fullmatch(r"(the )?(left|right|bilateral|both|midline)( side| lung| kidney| lobe)?", s):
        return "side"
    if re.search(r"\b(ct|mri|mr|x-ray|xray|radiograph|ultrasound|t1|t2|flair|pet)\b", s) and len(s.split()) <= 4:
        return "modality"
    if re.search(r"\b(axial|coronal|sagittal|pa|ap)\b", s) and len(s.split()) <= 3:
        return "plane"
    return "other"


def words(s):
    return set(re.findall(r"[a-z]+", s.lower()))


def argmax_unique(v):
    m = max(v)
    return v.index(m) if v.count(m) == 1 else None


def audit(rows, train_answers):
    """Image-free shortcut accuracies on MC rows. Returns {name: (hits, n)}."""
    freq = collections.Counter(a.strip().lower() for a in train_answers)
    res = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        o, g, q = r["options"], r["answer_idx"], r["question"].lower()
        ts = [answer_type(x) for x in o]
        res["type_unique"][1] += 1
        res["type_unique"][0] += ts[g] != "other" and ts.count(ts[g]) == 1
        for t, pat in Q_TYPES:
            if re.search(pat, q):
                cands = [i for i, x in enumerate(ts) if x == t]
                res["question_type"][1] += 1
                res["question_type"][0] += cands == [g]
                break
        res["word_overlap"][1] += 1
        res["word_overlap"][0] += argmax_unique([len(words(q) & words(x)) for x in o]) == g
        pr = [freq[x.strip().lower()] for x in o]
        res["answer_prior"][1] += 1
        res["answer_prior"][0] += pr.index(max(pr)) == g
    return {k: tuple(v) for k, v in res.items()}


def blind_lm(rows, model_name, max_rows=0, seed=0):
    """Text-only LM option scoring (mean log-prob per option token given the question; no image)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).eval()
    if max_rows and len(rows) > max_rows:
        rows = random.Random(seed).sample(rows, max_rows)

    @torch.no_grad()
    def score(q, opt):
        pre = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        a = tok(pre, add_special_tokens=False)["input_ids"]
        b = tok(pre + opt, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([b])
        lp = torch.log_softmax(lm(ids).logits[0, :-1].float(), -1)
        tgt = ids[0, 1:]
        return lp[torch.arange(len(tgt)), tgt][-(len(b) - len(a)):].mean().item()

    hits = sum(max(range(len(r["options"])), key=lambda i: score(r["question"], r["options"][i])) == r["answer_idx"]
               for r in rows)
    return hits, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--blind_lm", default=None, help="e.g. HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--blind_max", type=int, default=0, help="random subset per question type (0 = all)")
    a = ap.parse_args()
    mc = read_jsonl(a.mc)
    train = [r["answer"] for r in read_jsonl(a.train)]
    for qt in ("open", "closed"):
        rows = [r for r in mc if r.get("qtype", "open") == qt]
        if not rows:
            continue
        chance = 100 / len(rows[0]["options"])
        print(f"== {qt}: {len(rows)} MC questions, chance {chance:.0f}%")
        if qt == "open":
            for k, (h, n) in audit(rows, train).items():
                print(f"   {k:<14} {100 * h / max(1, n):5.1f}%  ({h}/{n})")
        if a.blind_lm:
            h, n = blind_lm(rows, a.blind_lm, a.blind_max)
            print(f"   {'blind_lm':<14} {100 * h / n:5.1f}%  ({h}/{n}, {a.blind_lm}, no image)")


if __name__ == "__main__":
    main()
