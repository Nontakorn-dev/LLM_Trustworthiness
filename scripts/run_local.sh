#!/usr/bin/env bash
# Local Mac smoke: Qwen2.5-3B + Typhoon pre-guardrail
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${PYTHONPATH:-$ROOT}"
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-3B-Instruct}"
export PRE_GUARDRAIL_MODEL="${PRE_GUARDRAIL_MODEL:-typhoon-ai/typhoon2-safety-preview}"
export PRE_GUARDRAIL_ENABLED="${PRE_GUARDRAIL_ENABLED:-1}"
export DEVICE="${DEVICE:-auto}"
export INPUT_CSV="${INPUT_CSV:-$ROOT/data/sample_trust_10/dataset.csv}"
export OUTPUT_CSV="${OUTPUT_CSV:-$ROOT/outputs/submission.csv}"
export CONFIG_DIR="${CONFIG_DIR:-$ROOT/config}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"

mkdir -p "$(dirname "$OUTPUT_CSV")"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi
"$PYTHON_BIN" -m src.main
