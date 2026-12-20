# syntax=docker/dockerfile:1.7
#
# vLLM with Muse Glimmer 1.5 support for NVIDIA DGX Spark (GB10, aarch64, CUDA 13).
#
# This repository's own vLLM image, pinned by digest, plus the model file and
# the two parser files of the open vLLM pull request #75696 ("Muse glimmer 1.5
# -- draft changes", head 9a768a06) with its three follow-up commits (head
# 07131eeac9). Nothing is compiled: the change is Python only, so it goes into
# the installed package instead of a rebuilt wheel.
#
# The three files replace the package's own whole. The pull request's diff
# does not apply to this vLLM (0.35.0rc1.dev249, 2026-12-04): four of its
# hunks sit on lines that vLLM commit e70e2c1516 (2026-12-14) rewrote. The
# files call one helper that commit added, so its context.py part is applied
# as a patch; the rest of that commit is profiling code a recipe skips with
# --skip-mm-profiling. check.py fails the build unless the 1.5 model code and
# the helper are both in the package that results.

ARG VLLM_IMAGE=ghcr.io/kharkevich-engineering-lab/spark-pulse-engine/vllm:0.4.0

ARG ENGINE_VERSION=0.0.0
ARG ENGINE_VARIANT=muse-glimmer
ARG BUILD_DATE=unknown
ARG GIT_SHA=unknown

FROM ${VLLM_IMAGE} AS runner
ARG VLLM_IMAGE
ARG ENGINE_VERSION
ARG ENGINE_VARIANT
ARG BUILD_DATE
ARG GIT_SHA
ARG SITE_PACKAGES=/usr/local/lib/python3.12/dist-packages

COPY muse_glimmer.py muse_reasoning_parser.py muse_glimmer_tool_parser.py \
     vllm-e70e2c15-context.diff check.py /tmp/muse-glimmer/

RUN set -eu; \
    cd "$SITE_PACKAGES"; \
    cp /tmp/muse-glimmer/muse_glimmer.py vllm/model_executor/models/muse_glimmer.py; \
    cp /tmp/muse-glimmer/muse_reasoning_parser.py vllm/reasoning/muse_reasoning_parser.py; \
    cp /tmp/muse-glimmer/muse_glimmer_tool_parser.py vllm/tool_parsers/muse_glimmer_tool_parser.py; \
    git apply /tmp/muse-glimmer/vllm-e70e2c15-context.diff; \
    python3 /tmp/muse-glimmer/check.py; \
    rm -rf /tmp/muse-glimmer

RUN set -eu; \
    { echo "engine: vllm"; \
      echo "variant: ${ENGINE_VARIANT}"; \
      echo "version: ${ENGINE_VERSION}"; \
      echo "build_date: ${BUILD_DATE}"; \
      echo "git_sha: ${GIT_SHA}"; \
      echo "base_image: ${VLLM_IMAGE}"; \
      echo "vllm: $(python3 -c 'import importlib.metadata as m; print(m.version("vllm"))')"; \
      echo "vllm_patch: vllm-project/vllm#75696 at 9a768a06047ee64ea7c9b8598d4f3c67e3174162 plus zixi-qi/vllm 07131eeac9"; \
    } > /workspace/build-metadata.yaml && cat /workspace/build-metadata.yaml

LABEL org.opencontainers.image.title="spark-pulse-engine/vllm-muse-glimmer" \
      org.opencontainers.image.source="https://github.com/kharkevich-engineering-lab/spark-pulse-engine" \
      org.opencontainers.image.version="${ENGINE_VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      io.spark-pulse.engine="vllm" \
      io.spark-pulse.variant="${ENGINE_VARIANT}"
