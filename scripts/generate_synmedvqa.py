"""Rebuild a SynMedVQA-style dataset with GPT-4o (Sec. 4).

Paper recipe: 11 labelled datasets (BiomedCoOp splits) -> per image, GPT-4o acting
as a "<modality> expert" writes 5 open-ended + 5 multiple-choice Q&A pairs
(~10/image, 205,902 images -> 2.059M pairs). Questions target four aspects:
imaging features, visible anatomy, pathological manifestations, clinical
implications. 75% of MC items: 1 correct + 3 distractors; 25%: 4 distractors and no
correct option (we add "None of the above" as the right answer for those).
Then rule-based checks + random manual inspection.

Input labels CSV:  image,modality,category      (e.g. img.png,chest X-ray,covid_lungs)
Output JSONL (training format): {"image","question","answer","kind","category"}

    export OPENAI_API_KEY=...
    python scripts/generate_synmedvqa.py --labels labels.csv --out synmed.jsonl --workers 16

Cost note: ~200k images x 1 call each. Try a few hundred first.
"""
import argparse
import base64
import csv
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

LETTERS = "ABCDE"
MC_SUFFIX = "Answer with the option's letter from the given choices directly."

SYSTEM = (
    "You are a senior {modality} expert. You create professional, clinically accurate "
    "visual question answering (VQA) items for a given medical image. The ground-truth "
    "category of the image is provided and MUST be treated as correct. Do not invent "
    "findings that contradict the category. Answers should be concise (1-2 sentences)."
)

USER = """I will provide one {modality} image. Its ground-truth category: {category}.

Rules:
- Write exactly 5 open-ended and 5 multiple-choice questions.
- Cover the four aspects: (1) imaging features (signal/density, enhancement, morphology),
  (2) visible anatomical structures, (3) pathological manifestations, (4) clinical implications.
- Emphasise what matters for this disease domain.
- Multiple-choice: 4 options each. For items with "has_correct": true exactly one option is correct;
  for items with "has_correct": false all 4 options are plausible but wrong.
  Make {n_nocorrect} of the 5 MC items "has_correct": false.
- Never mention the dataset name or the word "category".

Return ONLY JSON:
{{"open": [{{"question": str, "answer": str}} x5],
  "mc": [{{"question": str, "options": [str,str,str,str], "has_correct": bool, "correct_index": int|null}} x5]}}"""


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def valid(d):
    """Rule-based quality control."""
    try:
        if len(d["open"]) != 5 or len(d["mc"]) != 5:
            return False
        for o in d["open"]:
            if not o["question"].strip() or not o["answer"].strip():
                return False
        for m in d["mc"]:
            if len(m["options"]) != 4 or len(set(map(str.lower, m["options"]))) != 4:
                return False
            if m["has_correct"] and not (isinstance(m["correct_index"], int) and 0 <= m["correct_index"] < 4):
                return False
        return True
    except (KeyError, TypeError):
        return False


def to_rows(d, img, category, rng):
    rows = [{"image": img, "question": o["question"], "answer": o["answer"],
             "kind": "open", "category": category} for o in d["open"]]
    for m in d["mc"]:
        opts = list(m["options"])
        correct = opts[m["correct_index"]] if m["has_correct"] else None
        rng.shuffle(opts)
        opts.append("None of the above")
        idx = opts.index(correct) if correct is not None else 4
        q = m["question"] + "\n" + "\n".join(f"{LETTERS[i]}: {o}" for i, o in enumerate(opts)) + "\n" + MC_SUFFIX
        rows.append({"image": img, "question": q, "answer": LETTERS[idx], "kind": "mc",
                     "category": category, "options": opts, "answer_idx": idx})
    return rows


def call(client, model, row, image_root, rng, retries=3):
    path = row["image"] if os.path.isabs(row["image"]) else os.path.join(image_root, row["image"])
    ext = os.path.splitext(path)[1].lstrip(".").lower().replace("jpg", "jpeg") or "png"
    n_nc = 1 if rng.random() < 0.75 else 2  # ~25% of MC items without a correct answer
    for _ in range(retries):
        r = client.chat.completions.create(
            model=model, temperature=0.7, response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM.format(modality=row["modality"])},
                {"role": "user", "content": [
                    {"type": "text", "text": USER.format(modality=row["modality"], category=row["category"], n_nocorrect=n_nc)},
                    {"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64(path)}"}},
                ]},
            ])
        try:
            d = json.loads(r.choices[0].message.content)
        except json.JSONDecodeError:
            continue
        if valid(d):
            return to_rows(d, row["image"], row["category"], rng)
    return []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--image_root", default=".")
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=-1)
    a = p.parse_args()
    from openai import OpenAI
    client = OpenAI()
    with open(a.labels) as f:
        rows = list(csv.DictReader(f))
    if a.limit > 0:
        rows = rows[: a.limit]
    done = set()
    if os.path.exists(a.out):  # resume
        with open(a.out) as f:
            done = {json.loads(l)["image"] for l in f}
    todo = [r for r in rows if r["image"] not in done]
    print(f"{len(todo)} images to process ({len(done)} done)")
    with open(a.out, "a") as fout, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(call, client, a.model, r, a.image_root, random.Random(hash(r["image"]))): r for r in todo}
        for i, fu in enumerate(as_completed(futs)):
            try:
                for row in fu.result():
                    fout.write(json.dumps(row) + "\n")
            except Exception as e:  # noqa: BLE001
                print("failed", futs[fu]["image"], e)
            if i % 100 == 0:
                fout.flush(); print(i, flush=True)


if __name__ == "__main__":
    main()
