#!/usr/bin/env bash
# Generate 1,000 images per model in parallel, then merge the shards. Needs an env with diffusers.
# Usage: [PY=/path/to/python] bash run_gen.sh [pgan] [ddpm] [ldm]
#        no arguments = all three; the GPU ids below assume GPUs 1-7 are idle, edit them for your machine
# The native 1000-step DDPM sampler dominates the runtime: about 40 minutes on 7 RTX 6000 Ada.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir -p logs data/shards
WHAT="${*:-pgan ddpm ldm}"

run() { CUDA_VISIBLE_DEVICES=$1 $PY gen_data.py --model "$2" --start "$3" --n "$4" --bs "$5" > "logs/gen_$2_$3.log" 2>&1 & }

for m in $WHAT; do rm -f data/shards/${m}_*.npy; done
if [[ " $WHAT " == *" pgan "* ]]; then
  run 1 pgan 0 1000 100
fi
if [[ " $WHAT " == *" ddpm "* ]]; then
  run 1 ddpm 0   150 25
  run 2 ddpm 150 150 25
  run 3 ddpm 300 150 25
  run 4 ddpm 450 150 25
  run 5 ddpm 600 150 25
  run 6 ddpm 750 125 25
  run 7 ddpm 875 125 25
fi
if [[ " $WHAT " == *" ldm "* ]]; then
  run 6 ldm 0   500 50
  run 7 ldm 500 500 50
fi
wait

for m in $WHAT; do $PY gen_data.py --model "$m" --n 1000 --merge; done
