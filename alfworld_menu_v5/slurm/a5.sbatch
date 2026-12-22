#!/bin/bash
#SBATCH --job-name=a5
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/%x-%j.out
# Study A5 (ALFWorld menu study). Run from alfworld_menu_v5/:
#   sbatch [--gres=gpu:2] slurm/a5.sbatch AGENT MODEL_DIR TP STAGE [SEEDS...]
#   STAGE: pilot | price | main (search -> select -> sealed for each seed)
# Required environment (~/.cap_env): CAP_PY (python with vllm), CAP_MODELS, ALFW_PY (python with alfworld), ALFWORLD_DATA.
set -euo pipefail
[ -f "$HOME/.cap_env" ] && source "$HOME/.cap_env"
AGENT=$1; MODEL=$2; TP=$3; STAGE=$4; shift 4; SEEDS=${*:-0 1 2}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=${CAP_CACHE_HOME:-$PWD/.cache_home}
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton FLASHINFER_WORKSPACE_BASE=$XDG_CACHE_HOME
mkdir -p logs results
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
URL=http://127.0.0.1:$PORT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "start $(date -u +%FT%TZ) agent=$AGENT model=$MODEL tp=$TP stage=$STAGE seeds=$SEEDS"
$CAP_PY -m vllm.entrypoints.openai.api_server --model "$CAP_MODELS/$MODEL" --served-model-name agent \
  --dtype "${A5_DTYPE:-bfloat16}" --tensor-parallel-size "$TP" --max-model-len "${A5_MAXLEN:-32768}" --gpu-memory-utilization 0.92 \
  --enable-prefix-caching --host 127.0.0.1 --port $PORT --seed 0 --max-num-seqs 256 --generation-config vllm \
  > "logs/vllm_${AGENT}_${SLURM_JOB_ID:-x}.log" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null || true' EXIT
for i in $(seq 1 360); do
  if curl -sf $URL/v1/models > /dev/null; then break; fi
  kill -0 $VPID 2>/dev/null || { echo "vLLM died"; tail -50 "logs/vllm_${AGENT}_${SLURM_JOB_ID:-x}.log"; exit 1; }
  sleep 10
done
echo "server up $(date -u +%FT%TZ)"
W=${A5_WORKERS:-48}
case $STAGE in
  pilot) $ALFW_PY harness/run5.py pilot --agent "$AGENT" --url $URL --workers $W ;;
  price) $ALFW_PY harness/price5.py --url $URL --scorer "$MODEL" ;;
  main)
    # outcome-blind text pricing (prereg Sec. 4) runs once, in the 7B job, before its first search episode
    if [ "$MODEL" = "Qwen2.5-7B-Instruct" ] && [ ! -s data/lm_bits_a5.jsonl ]; then
      $ALFW_PY harness/price5.py --url $URL --scorer "$MODEL"
    fi
    for s in $SEEDS; do
      $ALFW_PY harness/run5.py search --agent "$AGENT" --seed $s --url $URL --workers $W
      $ALFW_PY harness/run5.py select --agent "$AGENT" --seed $s
      $ALFW_PY harness/run5.py sealed --agent "$AGENT" --seed $s --url $URL --workers $W
    done ;;
esac
echo "end $(date -u +%FT%TZ)"
