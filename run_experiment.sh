#!/usr/bin/env bash
# One-shot experiment: GPU logger + train + eval, everything saved under runs/<name>/
#
#   GPU=3 NAME=vqarad_full bash run_experiment.sh --train data/vqarad/train.jsonl --val data/vqarad/test_mc.jsonl
#   GPU=3 NAME=vqarad_base bash run_experiment.sh --train ... --val ... --no_fmf --no_gaca
#
# Env vars: GPU (physical index, default 0), NAME (run name), TIMEOUT (default 25m),
#           EVAL_MODE (likelihood|letter, default likelihood)
set -uo pipefail
GPU=${GPU:-0}; NAME=${NAME:-run_$(date +%m%d_%H%M)}; TIMEOUT=${TIMEOUT:-25m}
EVAL_MODE=${EVAL_MODE:-likelihood}
OUT="runs/$NAME"; mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=$GPU

# extract --val path for the final evaluation
VAL=""; prev=""
for x in "$@"; do [[ "$prev" == "--val" ]] && VAL="$x"; prev="$x"; done

nvidia-smi -i "$GPU" -l 1 --format=csv \
  --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu \
  > "$OUT/gpu_usage.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null' EXIT

echo "== run $NAME on physical GPU $GPU -> $OUT"
timeout "$TIMEOUT" python train.py --out "$OUT" --eval_mode "$EVAL_MODE" --log_every 10 --eval_every 50 --workers 4 "$@" \
  2>&1 | tee "$OUT/stdout.txt"

if [[ -n "$VAL" && -f "$OUT/best.pt" ]]; then
  python evaluate.py --ckpt "$OUT/best.pt" --mc "$VAL" --mode "$EVAL_MODE" --out "$OUT/eval.json" 2>&1 \
    | grep -v -E "UNEXPECTED|^text_model|^Key|^---|LOAD REPORT|^Notes|can be ignored|^$"
fi

python - "$OUT" <<'EOF'
import csv, json, sys, statistics as st
out = sys.argv[1]
tr = [json.loads(l) for l in open(f"{out}/metrics.jsonl") if '"kind": "train"' in l]
steady = tr[1:] or tr            # drop first window (warm-up / kernel compile)
def m(k): return st.mean(r[k] for r in steady)
gpu = []
try:
    for r in csv.DictReader(open(f"{out}/gpu_usage.csv"), skipinitialspace=True):
        gpu.append(float(r["utilization.gpu [%]"].split()[0]))
except Exception:
    pass
busy = [g for g in gpu if g > 0]
print("\n== summary")
print(f"steady-state: {m('s_per_step'):.3f} s/step | {m('samples_per_s'):.0f} samples/s | "
      f"{m('tokens_per_s'):.0f} tokens/s | data-wait {100*m('data_wait_frac'):.0f}% | "
      f"peak mem {max(r['peak_mem_gib'] for r in tr):.1f} GiB")
if busy:
    print(f"GPU util (nvidia-smi, nonzero samples): mean {st.mean(busy):.0f}% | median {st.median(busy):.0f}%")
EOF
