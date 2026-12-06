# syntax=docker/dockerfile:1.7
#
# vLLM with GigaChat4 support for NVIDIA DGX Spark (GB10, aarch64, CUDA 13).
#
# This repository's own vLLM image, pinned by digest, plus the Python part of
# the open vLLM pull request #69762 ("[Feature] Add GigaChat4 support", head
# c0c9083). Nothing is compiled: the pull request adds a model class, its MTP
# and DFlash2 drafters, a renderer, parsers and a config, all Python, so it is
# applied to the installed package instead of rebuilding the wheel. A source
# build would be the cleaner shape and is the one no hosted runner finishes
# (see build-vllm.yml).
#
# Only files under vllm/ are applied; the pull request's docs and tests are
# not part of an installed package. Four hunks are rejected because registry
# lists moved since the pull request was written; fixup.py inserts those
# lines by their neighbours, and check.py fails the build unless GigaChat4 is
# registered as a model, a renderer and a config. The count of rejects is
# checked too: a different number means the base image changed and the patch
# needs to be looked at again, not forced.

ARG VLLM_IMAGE=ghcr.io/kharkevich-engineering-lab/spark-pulse-engine/vllm:0.4.0

ARG ENGINE_VERSION=0.0.0
ARG ENGINE_VARIANT=gigachat4
ARG BUILD_DATE=unknown
ARG GIT_SHA=unknown

FROM ${VLLM_IMAGE} AS runner
ARG VLLM_IMAGE
ARG ENGINE_VERSION
ARG ENGINE_VARIANT
ARG BUILD_DATE
ARG GIT_SHA
ARG SITE_PACKAGES=/usr/local/lib/python3.12/dist-packages
ARG EXPECTED_REJECTS=4

COPY vllm-pr-69762-c0c9083.diff fixup.py check.py /tmp/gigachat4/

RUN set -eu; \
    cd "$SITE_PACKAGES"; \
    git apply --reject --include='vllm/*' /tmp/gigachat4/vllm-pr-69762-c0c9083.diff || true; \
    rejects=$(find vllm -name '*.rej' | wc -l); \
    if [ "$rejects" != "$EXPECTED_REJECTS" ]; then \
      echo "expected $EXPECTED_REJECTS rejected files, got $rejects:"; find vllm -name '*.rej'; exit 1; \
    fi; \
    python3 /tmp/gigachat4/fixup.py .; \
    find vllm -name '*.rej' -delete; \
    python3 /tmp/gigachat4/check.py; \
    rm -rf /tmp/gigachat4

RUN set -eu; \
    { echo "engine: vllm"; \
      echo "variant: ${ENGINE_VARIANT}"; \
      echo "version: ${ENGINE_VERSION}"; \
      echo "build_date: ${BUILD_DATE}"; \
      echo "git_sha: ${GIT_SHA}"; \
      echo "base_image: ${VLLM_IMAGE}"; \
      echo "vllm: $(python3 -c 'import importlib.metadata as m; print(m.version("vllm"))')"; \
      echo "vllm_patch: vllm-project/vllm#69762 at c0c90837262bf3059b3d7b20bf120ffbe197a785"; \
    } > /workspace/build-metadata.yaml && cat /workspace/build-metadata.yaml

LABEL org.opencontainers.image.title="spark-pulse-engine/vllm-gigachat4" \
      org.opencontainers.image.source="https://github.com/kharkevich-engineering-lab/spark-pulse-engine" \
      org.opencontainers.image.version="${ENGINE_VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      io.spark-pulse.engine="vllm" \
      io.spark-pulse.variant="${ENGINE_VARIANT}"
