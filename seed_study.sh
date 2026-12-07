#!/usr/bin/env bash
# Paired multi-seed comparison of training configs. The FIRST config in CONFIGS is the
# baseline every other config is compared against.
#   Phase 0:  GPU=1 CONFIGS="v4compile nofmf nogaca none llmfp32" bash seed_study.sh
#   Phase 1:  GPU=1 BLANK=1 CONFIGS="nogaca ng_fmftemp ng_fmffix ng_fp32_lr2e5 ng_fp32_lr1e5" bash seed_study.sh
#   Run A:    GPU=1 BLANK=1 CONFIGS="v4compile gaca_xonly gaca_gonly nogaca" bash seed_study.sh
#   Run B:    GPU=1 BLANK=1 CONFIGS="nogaca ng_ep4 ng_ep8" bash seed_study.sh
#   Run C:    GPU=1 BLANK=1 CONFIGS="v4compile nogaca j_full j_nogaca" \
#               EVALS="vqarad=data/vqarad/test_mc.jsonl pathvqa=data/pathvqa/test_mc_1000.jsonl" \
#               PAIRS="j_full:v4compile j_nogaca:nogaca j_nogaca:j_full nogaca:v4compile" bash seed_study.sh
# (originally: is the fast (v4 + compile) training faithful to the v2 settings?)
# Trains each config for each seed (2 epochs, no in-loop eval), then scores every final
# checkpoint with the SAME evaluation (fast likelihood, full fp32) and compares seed by seed.
# Resumable: finished runs/evals are skipped, so seeds 0-2 from run 5 are reused.
#
#   GPU=3 bash seed_study.sh                 # seeds 0-7, configs v2 + v4compile (~15 min)
#   GPU=3 SEEDS="0 1 2 3 4 5 6 7 8 9" CONFIGS="v2 v4 v4compile" bash seed_study.sh
set -uo pipefail
GPU=${GPU:-0}; SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7"}; CONFIGS=${CONFIGS:-"v2 v4compile"}
BLANK=${BLANK:-0}   # 1 = also score every model with blank images (grounding gap = real - blank)
JOINT=${JOINT:-data/joint/train.jsonl}
# comparisons "a:b ..." meaning a - b, paired by seed; default = every config vs the first
PAIRS=${PAIRS:-""}
TRAIN=${TRAIN:-data/vqarad/train.jsonl}; VAL=${VAL:-data/vqarad/test_mc.jsonl}
# test sets to score: "name=path ..."; the first is the primary one (and keeps the legacy file names)
EVALS=${EVALS:-"vqarad=$VAL"}
export CUDA_VISIBLE_DEVICES=$GPU
R=runs/seeds; mkdir -p "$R"

flags() {
  case $1 in
    v2)        echo "--no_cache_vision --splice_mask" ;;
    v4)        echo "" ;;
    v4fp32)    echo "--cache_dtype fp32" ;;
    v4compile) echo "--compile --pad_to 32" ;;
    nofmf)     echo "--compile --pad_to 32 --no_fmf" ;;            # Phase 0 ablations
    nogaca)    echo "--compile --pad_to 32 --no_gaca" ;;
    none)      echo "--compile --pad_to 32 --no_fmf --no_gaca" ;;
    llmfp32)   echo "--compile --pad_to 32 --llm_fp32" ;;          # fp32 master weights for the LLM
    # Phase 1, on the no-GACA model (current best)
    ng_fmftemp)    echo "--compile --pad_to 32 --no_gaca --fmf_fix temp" ;;
    ng_fmffix)     echo "--compile --pad_to 32 --no_gaca --fmf_fix full" ;;
    ng_fp32_lr2e5) echo "--compile --pad_to 32 --no_gaca --llm_fp32 --lr_llm 2e-5" ;;
    ng_fp32_lr1e5) echo "--compile --pad_to 32 --no_gaca --llm_fp32 --lr_llm 1e-5" ;;
    # Run A: which half of GACA matters?   Run B: training length   Run C: more data
    gaca_xonly) echo "--compile --pad_to 32 --no_graph" ;;                 # cross-attention only
    gaca_gonly) echo "--compile --pad_to 32 --no_xattn" ;;                 # graph only
    ng_ep4)     echo "--compile --pad_to 32 --no_gaca --epochs 4" ;;
    ng_ep8)     echo "--compile --pad_to 32 --no_gaca --epochs 8" ;;
    j_full)     echo "--compile --pad_to 32 --train $JOINT" ;;             # later --train wins
    j_nogaca)   echo "--compile --pad_to 32 --no_gaca --train $JOINT" ;;
    *) echo "unknown config $1" >&2; exit 1 ;;
  esac
}

for s in $SEEDS; do
  for c in $CONFIGS; do
    out="$R/${c}_s$s"
    if [[ -f "$out/last.pt" ]]; then echo "skip $c seed $s (exists)"; continue; fi
    echo "train $c seed $s"
    python train.py --train "$TRAIN" --out "$out" --seed "$s" --workers 4 --log_every 20 $(flags "$c") \
      > "$out.stdout.txt" 2>&1 || { echo "  FAILED: see $out.stdout.txt"; tail -3 "$out.stdout.txt"; }
  done
done

ckpts=()
for c in $CONFIGS; do for s in $SEEDS; do
  [[ -f "$R/${c}_s$s/last.pt" ]] && ckpts+=("$R/${c}_s$s/last.pt")
done; done
first=1
for ev in $EVALS; do
  name=${ev%%=*}; path=${ev#*=}
  suf=""; [[ $first -eq 0 ]] && suf="_$name"
  echo "scoring ${#ckpts[@]} checkpoints on $name ($path), fully fp32"
  python eval_many.py --mc "$path" --fp32 --name "likelihood_fp32full$suf" "${ckpts[@]}" 2>&1 \
    | grep -E "checkpoints|Error|Traceback"
  if [[ "$BLANK" == "1" ]]; then
    python eval_many.py --mc "$path" --fp32 --image_mode blank --name "likelihood_fp32full_blank$suf" \
      "${ckpts[@]}" 2>&1 | grep -E "checkpoints|Error|Traceback"
  fi
  first=0
done

python - "$R" "$CONFIGS" "$SEEDS" "$EVALS" "$PAIRS" <<'EOF'
import json, os, sys, statistics as st, math
R, configs, seeds = sys.argv[1], sys.argv[2].split(), [int(x) for x in sys.argv[3].split()]
evals = [e.split("=", 1)[0] for e in sys.argv[4].split()]
pairs = [tuple(p.split(":")) for p in sys.argv[5].split()] or [(c, configs[0]) for c in configs[1:]]
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23,
       11: 2.20, 12: 2.18, 14: 2.14, 15: 2.13, 19: 2.09}


def load(c, s, name):
    p = os.path.join(R, f"{c}_s{s}", f"eval_{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


lines = []
for k, ev in enumerate(evals):
    suf = "" if k == 0 else f"_{ev}"
    lines += [f"## Test set: {ev}", "",
              "| config | n | mean ± sd | closed | open | blank-image acc | grounding gap (real − blank) | per seed |",
              "|---|---|---|---|---|---|---|---|"]
    acc = {}
    for c in configs:
        rs = {s: load(c, s, f"likelihood_fp32full{suf}") for s in seeds}
        bs = {s: load(c, s, f"likelihood_fp32full_blank{suf}") for s in seeds}
        v = [rs[s]["accuracy"] for s in seeds if rs[s]]
        for s in seeds:
            if rs[s]:
                acc[(c, s)] = rs[s]["accuracy"]
        if not v:
            continue

        def g(key):
            return st.mean(rs[s]["groups"].get(key, float("nan")) for s in seeds if rs[s])

        bl = [bs[s]["accuracy"] for s in seeds if bs[s]]
        gap = [rs[s]["accuracy"] - bs[s]["accuracy"] for s in seeds if rs[s] and bs[s]]
        sd = st.stdev(v) if len(v) > 1 else 0.0
        bl_s = f"{st.mean(bl):.4f}" if bl else "–"
        gap_s = f"{st.mean(gap):+.4f}" if gap else "–"
        lines.append(f"| {c} | {len(v)} | {st.mean(v):.4f} ± {sd:.4f} | {g('closed'):.3f} | {g('open'):.3f} | "
                     f"{bl_s} | {gap_s} | " + ", ".join(f"{x:.3f}" for x in v) + " |")
    for a_, b_ in pairs:
        d = [acc[(a_, s)] - acc[(b_, s)] for s in seeds if (a_, s) in acc and (b_, s) in acc]
        if len(d) < 2:
            continue
        m, sd = st.mean(d), st.stdev(d)
        se = sd / math.sqrt(len(d))
        t = T95.get(len(d) - 1, 2.0)
        lo, hi = m - t * se, m + t * se
        verdict = ("no detectable difference (CI includes 0)" if lo <= 0 <= hi
                   else ("LOWER than " if hi < 0 else "HIGHER than ") + b_)
        lines += ["", f"**{a_} − {b_} [{ev}], paired by seed (n={len(d)}):** mean {m:+.4f}, "
                      f"95% CI [{lo:+.4f}, {hi:+.4f}], {sum(x < 0 for x in d)}/{len(d)} seeds lower → {verdict}",
                  "per-seed diffs: " + ", ".join(f"{x:+.3f}" for x in d)]
    lines.append("")
out = "\n".join(lines)
print("\n" + out)
tag = "_".join(configs)[:120]
open(os.path.join(R, f"seed_study_{tag}.md"), "w").write(out + "\n")
print("(1 question = 0.0022 accuracy on VQA-RAD. A difference counts as real only if the CI excludes 0. "
      "With several comparisons, treat a CI that only just excludes 0 as 'promising, confirm with new seeds'.)")
EOF
