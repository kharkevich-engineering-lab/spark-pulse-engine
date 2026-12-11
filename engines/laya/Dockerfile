# syntax=docker/dockerfile:1.7
#
# Laya's decision server for NVIDIA DGX Spark (GB10, aarch64, CUDA 13).
#
# Laya (https://huggingface.co/convaiinnovations/laya, Apache-2.0) is a System
# 1 decision model: a ModernBERT or mmBERT encoder with a decision head that
# answers typed questions about a state with probabilities in one forward
# pass, through a Jev-compatible `POST /v1/systemone`. Its server is the
# `laya` package's `laya-serve`, from PyPI; no published engine serves it.
#
# The base is NGC's PyTorch image for its CUDA 13 torch. torch and numpy are
# pinned to the versions in it before `laya` is installed, and compared after:
# the build fails if pip moved them. The base has no transformers; it and
# huggingface_hub are pinned to the versions this was built and run with.
# Python packages only, nothing is compiled.

ARG PYTORCH_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
ARG LAYA_VERSION=0.6.0
ARG VEGAML_VERSION=0.20.8
ARG TRANSFORMERS_VERSION=5.27.0
ARG HF_HUB_VERSION=2.7.0

ARG ENGINE_VERSION=0.0.0
ARG ENGINE_VARIANT=default
ARG BUILD_DATE=unknown
ARG GIT_SHA=unknown

FROM ${PYTORCH_IMAGE}
ARG PYTORCH_IMAGE
ARG LAYA_VERSION
ARG VEGAML_VERSION
ARG TRANSFORMERS_VERSION
ARG HF_HUB_VERSION
ARG ENGINE_VERSION
ARG ENGINE_VARIANT
ARG BUILD_DATE
ARG GIT_SHA

ENV PIP_CONSTRAINT= PIP_NO_CACHE_DIR=1 TOKENIZERS_PARALLELISM=false

RUN set -eu; \
    keep='^(torch|numpy)=='; \
    pip freeze | grep -iE "$keep" > /tmp/pinned.txt; \
    cat /tmp/pinned.txt; \
    pip install -c /tmp/pinned.txt "laya[serve]==${LAYA_VERSION}" "vegaml==${VEGAML_VERSION}" \
      "transformers==${TRANSFORMERS_VERSION}" "huggingface_hub==${HF_HUB_VERSION}"; \
    pip freeze | grep -iE "$keep" | diff /tmp/pinned.txt -; \
    python3 -c "import laya.serve, torch; print('laya', '${LAYA_VERSION}', 'torch', torch.__version__)"; \
    rm /tmp/pinned.txt

COPY laya-serve-model /usr/local/bin/laya-serve-model

RUN set -eu; chmod 0755 /usr/local/bin/laya-serve-model; mkdir -p /workspace; \
    { echo "engine: laya"; \
      echo "variant: ${ENGINE_VARIANT}"; \
      echo "version: ${ENGINE_VERSION}"; \
      echo "build_date: ${BUILD_DATE}"; \
      echo "git_sha: ${GIT_SHA}"; \
      echo "base_image: ${PYTORCH_IMAGE}"; \
      echo "laya: $(python3 -c 'import importlib.metadata as m; print(m.version("laya"))')"; \
      echo "vegaml: $(python3 -c 'import importlib.metadata as m; print(m.version("vegaml"))')"; \
      echo "torch: $(python3 -c 'import torch; print(torch.__version__)')"; \
    } > /workspace/build-metadata.yaml && cat /workspace/build-metadata.yaml

WORKDIR /tmp
EXPOSE 8020

LABEL org.opencontainers.image.title="spark-pulse-engine/laya" \
      org.opencontainers.image.source="https://github.com/kharkevich-engineering-lab/spark-pulse-engine" \
      org.opencontainers.image.version="${ENGINE_VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.spark-pulse.engine="laya" \
      io.spark-pulse.variant="${ENGINE_VARIANT}"
