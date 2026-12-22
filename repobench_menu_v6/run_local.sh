#!/bin/bash
# Study R6 on a GPU server without Slurm. Run from repobench_menu_v6/.  Needs python with vllm, pandas, scipy, pyarrow, huggingface_hub.
#   ./run_local.sh data                    download RepoBench (pinned revision), rebuild data/pool_r6.jsonl, check its hash
#   ./run_local.sh models                  download the three models (about 85 GB)
#   ./run_local.sh pilot AGENT [GPU]       pilot, 147 tasks x 16 configurations
#   ./run_local.sh power                   design calculation from the pilots -> fill prereg/ (see README.md)
#   ./run_local.sh freeze                  hashes and time stamp -> prereg/hashes_r6.txt
#   ./run_local.sh main AGENT [GPU]        3 blocks: search, logged selection, sealed (refuses to start before the freeze)
#   ./run_local.sh analysis                every registered endpoint
# AGENT: starcoder2-7b | deepseek-6.7b | qwen3coder-30b.  GPU: e.g. 0, or 0,1 with R6_TP=2.  Interrupted runs resume with the same command.
set -euo pipefail
cd "$(dirname "$0")"; PY=${CAP_PY:-python}; mkdir -p logs results data/raw
export TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0
model() { case $1 in starcoder2-7b) echo bigcode/starcoder2-7b;; deepseek-6.7b) echo deepseek-ai/deepseek-coder-6.7b-base;; qwen3coder-30b) echo Qwen/Qwen3-Coder-30B-A3B-Instruct;; *) echo "unknown agent $1" >&2; exit 1;; esac; }
check() { echo "955907df34f12d00705dc6ff63bd478ce832c80f3495335469d5262b0f74fc85  data/pool_r6.jsonl" | (sha256sum -c - 2>/dev/null || shasum -a 256 -c -); }
case ${1:-help} in
  data) $PY harness/get_data6.py data/raw; $PY harness/prep6.py data/raw data; check ;;
  models) for a in starcoder2-7b deepseek-6.7b qwen3coder-30b; do $PY -c "import sys; sys.path.insert(0, 'harness'); from run6 import REV; from huggingface_hub import snapshot_download as d; print(d('$(model $a)', revision=REV['$a'], ignore_patterns=['*.bin', '*.pth', '*.pt', '*.gguf', 'original/*']))"; done ;;
  pilot|main) check; if [ "$1" = main ] && [ ! -s prereg/hashes_r6.txt ]; then echo "freeze the protocol first"; exit 1; fi
    CUDA_VISIBLE_DEVICES=${3:-0} $PY harness/run6.py "$2" "$(model "$2")" data/pool_r6.jsonl results "$1" 2>&1 | tee -a "logs/$1_$2.log" ;;
  power) $PY harness/power6.py results/pilot_*.jsonl ;;
  freeze) $PY harness/freeze6.py ;;
  analysis) $PY harness/analysis6.py ;;
  *) sed -n 2,11p "$0" ;;
esac
