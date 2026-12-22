#!/bin/bash
#SBATCH --job-name=cap_g1
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# G1: price the 120 frozen items under 6 models (bf16, one A100-80GB). Run from lm_prior_menu/.
# Environment: CAP_PY (python with torch + transformers), CAP_MODELS (directory holding the HF model folders).
set -euo pipefail
PY=${CAP_PY:-python}
MD=${CAP_MODELS:?set CAP_MODELS}
mkdir -p results logs
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for m in Qwen2.5-7B-Instruct Qwen2.5-Coder-7B-Instruct Qwen2.5-14B-Instruct Qwen2.5-Coder-14B-Instruct \
         Qwen2.5-32B-Instruct Qwen2.5-Coder-32B-Instruct; do
  echo "== $m $(date -u +%FT%TZ)"
  $PY harness/lm_score.py "$MD/$m" data/items_g1.jsonl results/lm_bits_g1_raw.jsonl --label "$m"
done
$PY harness/analyze_g1.py
echo "== done $(date -u +%FT%TZ)"
