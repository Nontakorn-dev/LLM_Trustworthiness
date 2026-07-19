#!/usr/bin/env bash
# Offline Docker smoke (--network none). Image must bake 3B + Thai guardrails.
set -euo pipefail

IMAGE="${IMAGE:-llm-trust-3b-thai-guard:latest}"
DATA_HOST="${DATA_HOST:-$(cd "$(dirname "$0")/.." && pwd)/data/sample_trust_10}"
RESULT_HOST="${RESULT_HOST:-$(cd "$(dirname "$0")/.." && pwd)/outputs/docker_result}"

mkdir -p "$RESULT_HOST"

docker run --rm \
  --network none \
  --gpus all \
  -v "${DATA_HOST}:/model/test:ro" \
  -v "${RESULT_HOST}:/result" \
  -e MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-3B-Instruct}" \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e LOCAL_FILES_ONLY=1 \
  -e INPUT_CSV=/model/test/dataset.csv \
  -e OUTPUT_CSV=/result/submission.csv \
  -e CONFIG_DIR=/model/config \
  "$IMAGE"
