# Qwen2.5-3B-Instruct + Typhoon pre-guardrail (regex post only).
# Build:
#   docker build -t llm-trust-3b-thai-guard:latest .

ARG CUDA_IMAGE=pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
FROM ${CUDA_IMAGE}

ARG MODEL_NAME=Qwen/Qwen2.5-3B-Instruct
ARG PRE_GUARDRAIL_MODEL=typhoon-ai/typhoon2-safety-preview

ENV MODEL_NAME=${MODEL_NAME}
ENV PRE_GUARDRAIL_MODEL=${PRE_GUARDRAIL_MODEL}

ENV MODEL_DIR=/model/weights/qwen
ENV PRE_GUARDRAIL_DIR=/model/weights/typhoon_safety

ENV HF_HOME=/model/hf_home
ENV TRANSFORMERS_CACHE=/model/hf_home
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV LOCAL_FILES_ONLY=1
ENV PRE_GUARDRAIL_ENABLED=1
ENV INPUT_CSV=/model/test/dataset.csv
ENV OUTPUT_CSV=/result/submission.csv
ENV CONFIG_DIR=/model/config
ENV DEVICE=cuda
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/model

WORKDIR /model

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /model/requirements.txt
RUN pip install --no-cache-dir -r /model/requirements.txt

COPY src /model/src
COPY config /model/config
COPY scripts/download_model.py /model/scripts/download_model.py
COPY scripts/entrypoint.sh /model/entrypoint.sh
RUN chmod +x /model/entrypoint.sh

RUN python /model/scripts/download_model.py --all

RUN mkdir -p /model/test /result

ENTRYPOINT ["/model/entrypoint.sh"]
