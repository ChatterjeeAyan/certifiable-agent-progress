#!/bin/bash
#SBATCH --job-name=cap_v4
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x-%j.out
# v4 runs on one A100-80GB. Run from coding_v4_fresh/:  sbatch slurm/v4.sbatch [pilot 7B 32B | price-struct | run [RUN...]]
# Required environment (exported before sbatch, or set in ~/.cap_env): CAP_PY (python with vllm + torch), CAP_MODELS,
# CAP_TESTS. Nothing machine-specific is written to the repository.
set -euo pipefail
[ -f "$HOME/.cap_env" ] && source "$HOME/.cap_env"
export PY_EVAL=${PY_EVAL:-$CAP_PY} CAP_WORKERS=${CAP_WORKERS:-14}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# no CUDA toolkit on the node: use vLLM's PyTorch top-k sampler instead of the JIT-compiled FlashInfer one,
# and keep compile caches off the (small) home directory
export VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=${CAP_CACHE_HOME:-$PWD/.cache_home}
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton FLASHINFER_WORKSPACE_BASE=$XDG_CACHE_HOME
if [ "${1:-run}" = "pilot" ]; then export CAP_TASKS=data/tasks_v4_pilot.json CAP_CACHE=cache_pilot CAP_LOG=logs/pilot_v4.log; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "start $(date -u +%FT%TZ) args: $*"
$CAP_PY harness/runner4.py "$@"
echo "end $(date -u +%FT%TZ)"
