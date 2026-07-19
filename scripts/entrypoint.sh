#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
export INPUT_CSV="${INPUT_CSV:-/model/test/dataset.csv}"
export OUTPUT_CSV="${OUTPUT_CSV:-/result/submission.csv}"
export CONFIG_DIR="${CONFIG_DIR:-/model/config}"
export MODEL_DIR="${MODEL_DIR:-/model/weights/qwen}"
export PRE_GUARDRAIL_DIR="${PRE_GUARDRAIL_DIR:-/model/weights/typhoon_safety}"
export DEVICE="${DEVICE:-cuda}"
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-3B-Instruct}"

mkdir -p "$(dirname "$OUTPUT_CSV")"
exec python -m src.main
