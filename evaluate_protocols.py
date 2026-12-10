"""Evaluate a MedFG-VQA checkpoint with the MediX-R1 and ClinFusion protocols (free-form generation + judge),
next to the paper's multiple-choice protocol (evaluate.py). See protocols/medix.py and protocols/clinfusion.py.

  # 1. test items (HF test splits; ClinFusion items need ClinFusion's own question file)
  python evaluate_protocols.py prep --task vqa_rad --out data/protocols/vqa_rad \
      --clinfusion_jsonl ClinFusion/eval/Evaluation/datasets/general_eval_data_with_tags_v1.jsonl
  # 2. generation with the MedFG model (greedy)
  python evaluate_protocols.py gen --protocol medix --items data/protocols/vqa_rad/medix.jsonl \
      --ckpt runs/x/best.pt --out runs/x/vqa_rad_medix_gen.jsonl
  python evaluate_protocols.py gen --protocol clinfusion --items data/protocols/vqa_rad/clinfusion.jsonl \
      --ckpt runs/x/best.pt --out runs/x/vqa_rad_clinfusion_gen.jsonl
  # 3. judge (any OpenAI-compatible server; MediX-R1: Qwen/Qwen3-14B served by vLLM; ClinFusion: gpt-4.1)
  python evaluate_protocols.py judge --protocol medix --gen runs/x/vqa_rad_medix_gen.jsonl \
      --base_url http://localhost:8005/v1 --judge_model Qwen/Qwen3-14B
  python evaluate_protocols.py judge --protocol clinfusion --gen runs/x/vqa_rad_clinfusion_gen.jsonl \
      --base_url https://api.openai.com/v1 --judge_model gpt-4.1 --api_key_env OPENAI_API_KEY
  # 4. report (all / closed / open)
  python evaluate_protocols.py report runs/x/*_eval.jsonl
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protocols import clinfusion as CF  # noqa: E402
from protocols import medix as MX  # noqa: E402

HF = {"vqa_rad": ("flaviagiammarino/vqa-rad", "test"), "path_vqa": ("flaviagiammarino/path-vqa", "test"),
      "slake": ("BoKelvin/SLAKE", "test")}
CF_SOURCE = {"vqa_rad": "vqa_rad", "path_vqa": "path_vqa", "slake": "slake"}


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def wj(p, rows):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def qtype_of(answer):
    return "closed" if norm(answer) in ("yes", "no") else "open"


# ----------------------------------------------------------------------------------------------- prep
def prep(a):
    from datasets import load_dataset
    from PIL import Image
    name, split = HF[a.task]
    ds = load_dataset(name, split=split)
    img_dir = os.path.join(a.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    slake_root = None
    if a.task == "slake":  # SLAKE on the Hub stores relative paths; images are in imgs.zip (as MediX-R1 does)
        import zipfile
        from huggingface_hub import hf_hub_download
        slake_root = os.path.join(a.out, "slake_imgs")
        if not os.path.isdir(os.path.join(slake_root, "imgs")):
            zipfile.ZipFile(hf_hub_download(name, "imgs.zip", repo_type="dataset")).extractall(slake_root)

    def image_of(i, ex):
        img = ex["image"] if "image" in ex else None
        if isinstance(img, str) or img is None:
            rel = ex.get("img_name") or img
            return Image.open(os.path.join(slake_root, "imgs", rel)).convert("RGB")
        return img.convert("RGB")

    medix, full = [], []
    for i, ex in enumerate(ds):
        im = image_of(i, ex)
        png = os.path.join(img_dir, f"{a.task}_{i}.png")
        jpg = os.path.join(img_dir, f"{a.task}_{i}.jpg")
        if not os.path.exists(png):
            im.save(png)
        full.append({"index": i, "question": ex["question"], "answer": str(ex["answer"]), "png": png,
                     "lang": ex.get("q_lang", "en")})
        if a.task == "slake" and ex.get("q_lang") != "en":  # MediX-R1: SLAKE English only
            continue
        if not os.path.exists(jpg):  # MediX-R1 sends the image as JPEG
            im.save(jpg, format="JPEG")
        medix.append({"id": f"{a.task}_{i}", "image": jpg, "question": ex["question"], "answer": str(ex["answer"]),
                      "qtype": qtype_of(ex["answer"])})
    wj(os.path.join(a.out, "medix.jsonl"), medix)
    print(a.task, "MediX-R1 items:", len(medix))
    if a.clinfusion_jsonl:
        rows = [r for r in rj(a.clinfusion_jsonl) if r["source"] == CF_SOURCE[a.task]]
        out, bad = [], 0
        for r in rows:
            f = full[r["index"]] if r["index"] < len(full) else None
            if f is None or norm(f["question"]) != norm(r["question"]):
                bad += 1
                continue
            prompt = (CF.mcq_prompt(r["question"], r["options"]) if r["eval_method"] == "mcq"
                      else CF.open_prompt(r["question"]))
            out.append({"id": f"{a.task}_cf_{r['index']}", "image": f["png"], "eval_method": r["eval_method"],
                        "language": r.get("language", "english"), "question": r["question"],
                        "options": r.get("options"), "ground_truth": r["ground_truth"], "prompt": prompt,
                        "qtype": "closed" if r["eval_method"] == "mcq" else "open"})
        wj(os.path.join(a.out, "clinfusion.jsonl"), out)
        print(a.task, "ClinFusion items:", len(out), "| not matched to the HF test split by index+question:", bad)


# ----------------------------------------------------------------------------------------------- gen
def gen(a):
    import torch
    from evaluate import generate_answers
    from medfg.config import MedFGConfig
    from medfg.data import VQADataset
    from medfg.model import MedFGVQA
    items = rj(a.items)
    cfg = MedFGConfig.load(a.config or os.path.join(os.path.dirname(a.ckpt), "config.json"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MedFGVQA(cfg).to(dev)
    model.load_trainable(a.ckpt, map_location=dev)
    model.cfg.max_seq_len = max(model.cfg.max_seq_len, a.max_seq_len)  # the collator keeps max_seq_len // 2 question tokens
    text = (lambda it: it["question"]) if a.protocol == "medix" else (lambda it: it["prompt"])
    tok = model.tokenizer
    cut = sum(len(tok(text(it), add_special_tokens=False)["input_ids"]) > model.cfg.max_seq_len // 2 for it in items)
    if cut:
        print(f"WARNING: {cut} prompts longer than {model.cfg.max_seq_len // 2} tokens will be truncated (raise --max_seq_len)")
    tmp = a.out + ".input.jsonl"
    wj(tmp, [{"image": os.path.abspath(it["image"]), "question": text(it)} for it in items])
    max_new = a.max_new_tokens or (MX.GEN_KWARGS if a.protocol == "medix" else CF.GEN_KWARGS)["max_new_tokens"]
    outs = generate_answers(model, VQADataset(tmp, cfg.image_size), dev, a.batch_size, max_new_tokens=max_new)
    os.remove(tmp)
    wj(a.out, [dict(it, response=o) for it, o in zip(items, outs)])
    print("wrote", a.out, len(items), "generations, max_new_tokens", max_new)


# ----------------------------------------------------------------------------------------------- judge
def judge(a):
    rows = rj(a.gen)
    client = None
    if a.protocol == "medix" or any(r["eval_method"] == "open" for r in rows):
        from openai import OpenAI
        client = OpenAI(base_url=a.base_url, api_key=os.environ.get(a.api_key_env, "EMPTY"), timeout=180)
    model = a.judge_model or (MX.JUDGE_MODEL if a.protocol == "medix" else CF.JUDGE_MODEL)

    def one(r):
        for _ in range(3):  # retries on transport / parse errors; then counted as failed (score None)
            try:
                if a.protocol == "medix":
                    return dict(r, score=MX.judge(client, r["question"], r["answer"], r["response"], model))
                if r["eval_method"] == "mcq":
                    res = CF.score_mcq(r["response"], r["options"], r["ground_truth"])
                else:
                    res = CF.judge_open(client, r["question"], r["ground_truth"], r["response"], model)
                return dict(r, score=res["accuracy"], eval_details=res)
            except Exception as e:  # noqa: BLE001
                err = repr(e)
        return dict(r, score=None, error=err)

    with ThreadPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, rows))
    dst = a.out or a.gen.replace("_gen.jsonl", "_eval.jsonl")
    wj(dst, out)
    print("wrote", dst, "| failed:", sum(r["score"] is None for r in out))


# ----------------------------------------------------------------------------------------------- report
def report(a):
    print(f"{'file':<48} {'all':>6} {'closed':>7} {'open':>6} {'n':>6} {'failed':>7} {'format_err':>10}")
    for p in a.files:
        rs = rj(p)
        sc = lambda f: [float(r["score"] or 0) for r in rs if f(r)]
        pct = lambda v: f"{100 * sum(v) / len(v):5.1f}" if v else "   - "
        fe = sum(bool((r.get("eval_details") or {}).get("format_error")) for r in rs)
        print(f"{os.path.basename(p):<48} {pct(sc(lambda r: True)):>6} {pct(sc(lambda r: r['qtype'] == 'closed')):>7} "
              f"{pct(sc(lambda r: r['qtype'] == 'open')):>6} {len(rs):>6} {sum(r['score'] is None for r in rs):>7} {fe:>10}")
    print("Accuracy in %. closed/open: MediX-R1 items split on the reference being yes/no; ClinFusion items on "
          "eval_method (mcq/open). failed = judge errors (counted as 0). format_err = ClinFusion MCQ answers without "
          "a valid <answer>X</answer> (scored by the regex fallback).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prep"); p.add_argument("--task", choices=HF, required=True); p.add_argument("--out", required=True)
    p.add_argument("--clinfusion_jsonl", default=None)
    p = sub.add_parser("gen"); p.add_argument("--protocol", choices=["medix", "clinfusion"], required=True)
    p.add_argument("--items", required=True); p.add_argument("--ckpt", required=True); p.add_argument("--config")
    p.add_argument("--out", required=True); p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=0, help="0 = the protocol's value (MediX 2048, ClinFusion 4096)")
    p.add_argument("--max_seq_len", type=int, default=2048)
    p = sub.add_parser("judge"); p.add_argument("--protocol", choices=["medix", "clinfusion"], required=True)
    p.add_argument("--gen", required=True); p.add_argument("--out"); p.add_argument("--base_url", default="http://localhost:8005/v1")
    p.add_argument("--judge_model"); p.add_argument("--api_key_env", default="OPENAI_API_KEY")
    p.add_argument("--workers", type=int, default=32)
    p = sub.add_parser("report"); p.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"prep": prep, "gen": gen, "judge": judge, "report": report}[a.stage](a)
