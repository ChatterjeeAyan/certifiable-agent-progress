#!/bin/bash
# Main CPU pipeline (resumable): evaluate round 0+1 scaffolds on all 539 tasks, propose round 2 from
# dev-split (A_task ∩ A_scene) feedback, evaluate round 2.
set -e
cd "$(dirname "$0")"
export ALFWORLD_DATA="$PWD/alfworld_data" PYTHONUNBUFFERED=1
PY="$PWD/venv_mlx/bin/python"; G=gguf/Qwen2.5-7B-Instruct-Q4_0.gguf
FILTER='necessary|wall-clock|Translat|Done!|Simplif|Writing|Building|Comput|Normaliz|Instantiat|Generat|Finding|Detect|Parsing|Prepar|Process|Reorder|Checking|llama_|load|print_info|sched|graph|tensor|kleidiai|gguf|ggml|^\s*$|Simplified|Removing|variables|mutex|operators|axiom|Ordering|Peak|Fluent|Translator|Instantiating'
mkdir -p logs
$PY harness/search_cpu.py evaluate --gguf $G --ids h000_baseline,h001_human,r1 --slots 12 --threads 16 --log_every 25 2>&1 | grep --line-buffered -avE "$FILTER" >> logs/main_cpu.log
N2=$(grep -c '"round": 2' data/scaffolds.jsonl || true)
if [ "$N2" -lt 4 ]; then $PY harness/search_cpu.py propose --round 2 --n $((4 - N2)) --threads 16 2>&1 | grep -aE "^h0|accepted|rror" >> logs/main_cpu.log; fi
$PY harness/search_cpu.py evaluate --gguf $G --ids r2 --slots 12 --threads 16 --log_every 25 2>&1 | grep --line-buffered -avE "$FILTER" >> logs/main_cpu.log
echo MAIN_DONE >> logs/main_cpu.log
