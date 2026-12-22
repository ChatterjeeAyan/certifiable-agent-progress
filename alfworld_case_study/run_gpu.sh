#!/bin/bash
# GPU stages for the local-agent certification experiment. Usage: bash run_gpu.sh <stage>
#   pilot  : throughput benchmark of 3 models + 24-episode agent pilot (~15-25 min)
#   main   : round-1 proposals, evaluation, round-2 proposals, evaluation (long; runs in background)
set -e
cd "$(dirname "$0")"
export ALFWORLD_DATA="$PWD/alfworld_data" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY="$PWD/venv_mlx/bin/python"
STAGE="${1:-pilot}"
MODEL="${MODEL:-models/Qwen2.5-7B-Instruct-4bit}"
CONC="${CONC:-16}"
mkdir -p logs
if [ "$STAGE" = "pilot" ]; then
  {
    for m in Qwen2.5-7B-Instruct-4bit Qwen2.5-14B-Instruct-4bit Qwen3-14B-4bit; do
      echo "=== $m"; $PY harness/search.py pilot --model models/$m --concurrency 16 --max_tasks 24 2>&1 | grep -v -i warning
    done
    echo PILOT_DONE
  } > logs/pilot.log 2>&1
  echo "pilot finished; see logs/pilot.log"
elif [ "$STAGE" = "main" ]; then
  nohup bash -c "
    set -e
    $PY harness/search.py propose --model $MODEL --round 1 --n ${N1:-8} --concurrency $CONC
    $PY harness/search.py evaluate --model $MODEL --ids all --concurrency $CONC --log_every 50
    $PY harness/search.py propose --model $MODEL --round 2 --n ${N2:-6} --concurrency $CONC
    $PY harness/search.py evaluate --model $MODEL --ids all --concurrency $CONC --log_every 50
    echo MAIN_DONE
  " > logs/main.log 2>&1 &
  echo "main started in background (pid $!); progress in logs/main.log"
fi
