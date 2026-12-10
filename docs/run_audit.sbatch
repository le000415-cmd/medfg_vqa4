#!/bin/bash
#SBATCH -J mc-audit
#SBATCH -p msismall
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o /scratch.global/radke149/medfg_vqa4_fork/docs/audit_%j.out
# A) our MC files (scripts/mc_loglik.py builder) ; B) the repo's OWN builder scripts/prepare_hf_vqa.py, unmodified.
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache OMP_NUM_THREADS=16; unset HF_HUB_ENABLE_HF_TRANSFER
cd /scratch.global/radke149/medfg_vqa4_fork
PY=/scratch.global/radke149/envs/slake-vllm/bin/python; D=/scratch.global/radke149/opd_cf2medix
LM="--blind_lm HuggingFaceTB/SmolLM2-360M-Instruct"
F() { grep -v -i "warn\|Loading weights\|it/s\]"; }
echo "### B) repo builder: scripts/prepare_hf_vqa.py (unmodified)"
for ds in vqa-rad path-vqa; do
  [ -s data/audit_${ds}/test_mc.jsonl ] || $PY scripts/prepare_hf_vqa.py --dataset $ds --out data/audit_${ds} 2>&1 | F
done
echo "### B) VQA-RAD, repo files";  $PY audit_mc.py --mc data/audit_vqa-rad/test_mc.jsonl  --train data/audit_vqa-rad/train.jsonl  $LM 2>&1 | F
echo "### B) PathVQA, repo files";  $PY audit_mc.py --mc data/audit_path-vqa/test_mc.jsonl --train data/audit_path-vqa/train.jsonl $LM --blind_max 600 2>&1 | F
echo "### A) VQA-RAD, our files";   $PY audit_mc.py --mc $D/results/mc_loglik/rad_vqa_mc.jsonl  --train $D/data/train_prompts_rad_vqa_all.jsonl  $LM 2>&1 | F
echo "### A) PathVQA, our files";   $PY audit_mc.py --mc $D/results/mc_loglik/path_vqa_mc.jsonl --train $D/data/train_prompts_path_vqa_full.jsonl $LM --blind_max 600 2>&1 | F
echo AUDIT_DONE
