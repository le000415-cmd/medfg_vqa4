#!/usr/bin/env bash
# v4 speed benchmark (~12 min on one GPU).
#
#   GPU=3 bash bench.sh
#
# Part 1: 100-step training throughput, one change at a time (same model, data, seed).
# Part 2: two FULL runs (2 epochs + 5 evals): old v2 settings vs new v4 defaults ->
#         real end-to-end speed-up and same-day accuracy comparison.
# Results: runs/bench4/<variant>/ ; table printed and saved to runs/bench4/summary.md
set -uo pipefail
GPU=${GPU:-0}; STEPS=${STEPS:-100}
TRAIN=${TRAIN:-data/vqarad/train.jsonl}; VAL=${VAL:-data/vqarad/test_mc.jsonl}
export CUDA_VISIBLE_DEVICES=$GPU
B=${B:-runs/bench4}; mkdir -p "$B"

run() {  # name, extra args...
  local name=$1; shift
  local out="$B/$name"; mkdir -p "$out"
  echo "== $name: $*"
  nvidia-smi -i "$GPU" -lms 200 --format=csv,noheader,nounits --query-gpu=utilization.gpu,memory.used \
    > "$out/gpu_usage.csv" &
  local smi=$!
  local t0=$(date +%s)
  python train.py --train "$TRAIN" --out "$out" --log_every 10 --workers 4 --seed 0 "$@" \
    > "$out/stdout.txt" 2>&1
  local rc=$?
  echo "$(( $(date +%s) - t0 ))" > "$out/process_seconds.txt"
  kill $smi 2>/dev/null; wait $smi 2>/dev/null
  if [[ $rc -ne 0 ]]; then echo "   FAILED (see $out/stdout.txt)"; tail -4 "$out/stdout.txt"; fi
}

# ---- part 1: throughput (no eval) ----
run A_v2_baseline   --max_steps "$STEPS" --no_cache_vision --splice_mask
run C_v3_scatter    --max_steps "$STEPS" --no_cache_vision
run D_v4_default    --max_steps "$STEPS"                              # cache on
run H_no_hub_kernels --max_steps "$STEPS" --no_hub_kernels            # isolates compile's own effect
run E_compile       --max_steps "$STEPS" --compile --pad_to 32
run F_bs64          --max_steps "$STEPS" --batch_size 64              # changes optimisation
run G_bs64_compile  --max_steps "$STEPS" --batch_size 64 --compile --pad_to 32

# ---- part 2: full runs, same day, same GPU ----
run FULL_v2 --val "$VAL" --eval_every 50 --no_cache_vision --splice_mask --eval_mode likelihood_naive
run FULL_v4 --val "$VAL" --eval_every 50

python - "$B" <<'EOF'
import json, os, sys, statistics as st
B = sys.argv[1]

def load(name):
    p = os.path.join(B, name, "metrics.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.isfile(p) else []

def util(name):
    try:
        u = [float(l.split(",")[0]) for l in open(os.path.join(B, name, "gpu_usage.csv")) if l.strip()]
        u = [x for x in u if x > 0]
        return st.mean(u) if u else float("nan")
    except Exception:
        return float("nan")

lines = ["## Part 1: training throughput (100 steps, no eval)", "",
         "| variant | s/step | samples/s | speed-up vs A | GPU util | peak GiB | lm loss @ step 100 |",
         "|---|---|---|---|---|---|---|"]
names = [n for n in sorted(os.listdir(B)) if not n.startswith("FULL") and os.path.isdir(os.path.join(B, n))]
base = None
for n in names:
    tr = [r for r in load(n) if r.get("kind") == "train"]
    if not tr:
        lines.append(f"| {n} | FAILED | | | | | |"); continue
    steady = tr[1:] or tr
    sps = st.mean(r["samples_per_s"] for r in steady)
    base = base or (sps if n.startswith("A_") else None) or sps
    at100 = next((r["lm"] for r in tr if r["step"] == 100), None)
    lines.append(f"| {n} | {st.mean(r['s_per_step'] for r in steady):.3f} | {sps:.0f} | "
                 f"{sps / base:.2f}x | {util(n):.0f}% | {max(r['peak_mem_gib'] for r in tr):.1f} | "
                 + (f"{at100:.4f}" if at100 is not None else f"n/a (bs64: {tr[-1]['lm']:.4f} @ {tr[-1]['step']})") + " |")

lines += ["", "## Part 2: full run (2 epochs + evals every 50 steps)", "",
          "| run | wall time | train time | eval time | best acc | final eval groups |", "|---|---|---|---|---|---|"]
full = {}
for n in ("FULL_v2", "FULL_v4"):
    recs = load(n)
    summ = next((r for r in recs if r.get("kind") == "summary"), None)
    evals = [r for r in recs if r.get("kind") == "eval"]
    if not summ:
        lines.append(f"| {n} | FAILED | | | | |"); continue
    proc = open(os.path.join(B, n, "process_seconds.txt")).read().strip()
    ev = sum(r["eval_s"] for r in evals)
    full[n] = float(proc)
    lines.append(f"| {n} | {proc}s (in-loop {summ['wall_s']:.0f}s) | {summ['train_s']:.0f}s | {ev:.0f}s "
                 f"({len(evals)} evals) | {summ['best_acc']:.4f} | {evals[-1]['groups'] if evals else ''} |")
if len(full) == 2:
    lines.append(f"\nEnd-to-end speed-up (whole process incl. model loading): {full['FULL_v2'] / full['FULL_v4']:.2f}x")
out = "\n".join(lines)
print("\n" + out)
open(os.path.join(B, "summary.md"), "w").write(out + "\n")
print("\nChecks: A, C, D, H should show nearly the same loss at step 100 (D now uses the same data order). "
      "FULL_v2 and FULL_v4 accuracy should agree within ~0.01.")
EOF
