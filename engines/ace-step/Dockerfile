# syntax=docker/dockerfile:1.7
#
# ACE-Step 1.5's API server for NVIDIA DGX Spark (GB10, aarch64, CUDA 13).
#
# ACE-Step (https://github.com/ACE-Music/ACE-Step-1.5, MIT) writes songs with
# vocals, and instrumentals, from a description and lyrics. It is not an
# OpenAI-shaped server and no published engine serves it, so it is built here
# from its source at a pinned commit.
#
# The repository's own Dockerfile.jetson targets JetPack 6 and CUDA 12.6 and
# does not fit a GB10. This follows its pyproject.toml instead, which names
# torch 2.10.0 from the cu130 index for linux/aarch64, "e.g. NVIDIA DGX Spark".
# The base is NGC's PyTorch image for its CUDA 13 toolkit (triton compiles
# against it); its own torch is replaced by the version the project pins, so
# the NGC packages built against that torch are removed first. Python packages
# only, nothing is compiled.

ARG PYTORCH_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
ARG ACE_STEP_REPO=https://github.com/ACE-Music/ACE-Step-1.5.git
ARG ACE_STEP_REF=ca1e85fe9430179831e6bc6be790c332190a3866
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130

ARG ENGINE_VERSION=0.0.0
ARG ENGINE_VARIANT=default
ARG BUILD_DATE=unknown
ARG GIT_SHA=unknown

FROM ${PYTORCH_IMAGE}
ARG PYTORCH_IMAGE
ARG ACE_STEP_REPO
ARG ACE_STEP_REF
ARG TORCH_INDEX
ARG ENGINE_VERSION
ARG ENGINE_VARIANT
ARG BUILD_DATE
ARG GIT_SHA

ENV PIP_CONSTRAINT= PIP_NO_CACHE_DIR=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/app

RUN set -eu; \
    git init -q /app; \
    git -C /app remote add origin "${ACE_STEP_REPO}"; \
    git -C /app fetch -q --depth 1 origin "${ACE_STEP_REF}"; \
    git -C /app checkout -q FETCH_HEAD; \
    test "$(git -C /app rev-parse HEAD)" = "${ACE_STEP_REF}"; \
    rm -rf /app/.git

# The versions are the ones pyproject.toml names for this platform at the
# pinned commit; `transformers` below 4.58 is its own bound.
RUN set -eu; \
    pip uninstall -y flash_attn transformer_engine torchao apex torch_tensorrt || true; \
    pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url "${TORCH_INDEX}"; \
    echo "torch==2.10.0" > /tmp/torch.txt; \
    pip install -c /tmp/torch.txt \
      "transformers>=4.51.0,<4.58.0" "diffusers>=0.37.0" "gradio==6.2.0" "matplotlib>=3.7.5" "scipy>=1.10.1" \
      "soundfile>=0.13.1" "loguru>=0.7.3" "einops>=0.8.1" "accelerate>=1.12.0" "fastapi>=0.110.0" diskcache \
      "uvicorn[standard]>=0.27.0" "python-multipart>=0.0.18" "numba>=0.63.1" "vector-quantize-pytorch>=1.27.15" \
      toml "peft>=0.18.0" lycoris-lora "lightning>=2.0.0" "tensorboard>=2.20.0" modelscope "typer-slim>=0.21.1" \
      "pytorch-wavelets>=1.3.0" "pywavelets>=1.9.0" safetensors xxhash pyyaml "setuptools<72" huggingface_hub; \
    pip install --no-deps /app/acestep/third_parts/nano-vllm; \
    rm /tmp/torch.txt; \
    python3 -c "import torch, torchaudio, nanovllm, acestep; print('torch', torch.__version__, 'torchaudio', torchaudio.__version__)"

COPY ace-step-serve /usr/local/bin/ace-step-serve

# Spark Pulse runs an engine as the node's own user, not as root. ACE-Step
# writes inside its project (checkpoints, outputs, caches), so the project is
# writable by whoever runs it; the container's layer is thrown away anyway.
RUN set -eu; chmod 0755 /usr/local/bin/ace-step-serve; mkdir -p /workspace; \
    chmod -R a+rwX /app; \
    { echo "engine: ace-step"; \
      echo "variant: ${ENGINE_VARIANT}"; \
      echo "version: ${ENGINE_VERSION}"; \
      echo "build_date: ${BUILD_DATE}"; \
      echo "git_sha: ${GIT_SHA}"; \
      echo "base_image: ${PYTORCH_IMAGE}"; \
      echo "ace_step: ${ACE_STEP_REPO} at ${ACE_STEP_REF}"; \
      echo "torch: $(python3 -c 'import torch; print(torch.__version__)')"; \
    } > /workspace/build-metadata.yaml && cat /workspace/build-metadata.yaml

WORKDIR /app
EXPOSE 8001

LABEL org.opencontainers.image.title="spark-pulse-engine/ace-step" \
      org.opencontainers.image.source="https://github.com/kharkevich-engineering-lab/spark-pulse-engine" \
      org.opencontainers.image.version="${ENGINE_VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.licenses="MIT" \
      io.spark-pulse.engine="ace-step" \
      io.spark-pulse.variant="${ENGINE_VARIANT}"
