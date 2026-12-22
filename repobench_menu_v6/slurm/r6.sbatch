#!/bin/bash
#SBATCH --job-name=r6
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# sbatch slurm/r6.sbatch AGENT MODEL pilot|main      (from repobench_menu_v6/)
set -euo pipefail
[ -f "$HOME/.cap_env" ] && source "$HOME/.cap_env"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=${CAP_CACHE_HOME:-$PWD/.cache_home}; export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "start $(date -u +%FT%TZ) $*"
$CAP_PY harness/run6.py "$1" "$2" data/pool_r6.jsonl results "$3"
