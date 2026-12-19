#!/usr/bin/env bash
# Ablation: repeat the gate and the framing suite against a colour-normalised defender (outputs in out_cn/).
# Usage: CUDA_VISIBLE_DEVICES=<gpu> [PY=/path/to/python] bash run_ablation_cn.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
export FP_OUT="$PWD/out_cn" FP_LADDER=finetune_cn FP_NO_GATE=1
mkdir -p "$FP_OUT" logs
$PY build_defender.py 2>&1 | grep -v -i warn | tee logs/cn_build_defender.log
$PY run_framing.py    2>&1 | grep -v -i warn > logs/cn_run_framing.log
$PY colour_shift.py   2>&1 | grep -v -i warn | tee logs/cn_colour_shift.log
$PY make_report.py    > logs/cn_make_report.log 2>&1
