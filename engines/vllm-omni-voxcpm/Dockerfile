# syntax=docker/dockerfile:1.7
#
# vLLM-Omni plus the `voxcpm` package, for VoxCPM2 on a DGX Spark (GB10,
# aarch64, CUDA 13).
#
# vLLM-Omni 0.34.0 serves VoxCPM2 through its own model class, which imports
# OpenBMB's `voxcpm` package (Apache-2.0) for the audio tokenizer; the image
# the vLLM project publishes does not carry it, and a VoxCPM2 run stops at
# start without it. This is that image, pinned by digest, with the package
# added and nothing else changed.
#
# The packages the server is made of are pinned to the versions already in
# the image before `voxcpm` is installed, and compared after: the build fails
# if pip moved torch, its audio and video packages, transformers, numpy, vLLM
# or vLLM-Omni. `voxcpm` brings its own dependencies beside them (funasr,
# librosa, gradio, datasets and theirs); none of them is imported by the
# server except through `voxcpm`.

ARG VLLM_OMNI_IMAGE=docker.io/vllm/vllm-omni:v0.34.0
ARG VOXCPM_VERSION=2.0.3

ARG ENGINE_VERSION=0.0.0
ARG ENGINE_VARIANT=voxcpm
ARG BUILD_DATE=unknown
ARG GIT_SHA=unknown

FROM ${VLLM_OMNI_IMAGE}
ARG VLLM_OMNI_IMAGE
ARG VOXCPM_VERSION
ARG ENGINE_VERSION
ARG ENGINE_VARIANT
ARG BUILD_DATE
ARG GIT_SHA

RUN set -eu; \
    keep='^(torch|torchaudio|torchcodec|torchvision|transformers|numpy|vllm|vllm-omni|vllm_omni)=='; \
    pip freeze | grep -iE "$keep" > /tmp/pinned.txt; \
    cat /tmp/pinned.txt; \
    pip install --no-cache-dir -c /tmp/pinned.txt "voxcpm==${VOXCPM_VERSION}"; \
    pip freeze | grep -iE "$keep" | diff /tmp/pinned.txt -; \
    python3 -c "import voxcpm.core; print('voxcpm', '${VOXCPM_VERSION}', 'imports')"; \
    rm /tmp/pinned.txt

RUN set -eu; mkdir -p /workspace; \
    { echo "engine: vllm-omni"; \
      echo "variant: ${ENGINE_VARIANT}"; \
      echo "version: ${ENGINE_VERSION}"; \
      echo "build_date: ${BUILD_DATE}"; \
      echo "git_sha: ${GIT_SHA}"; \
      echo "base_image: ${VLLM_OMNI_IMAGE}"; \
      echo "vllm_omni: $(python3 -c 'import importlib.metadata as m; print(m.version("vllm-omni"))')"; \
      echo "voxcpm: $(python3 -c 'import importlib.metadata as m; print(m.version("voxcpm"))')"; \
    } > /workspace/build-metadata.yaml && cat /workspace/build-metadata.yaml

LABEL org.opencontainers.image.title="spark-pulse-engine/vllm-omni-voxcpm" \
      org.opencontainers.image.source="https://github.com/kharkevich-engineering-lab/spark-pulse-engine" \
      org.opencontainers.image.version="${ENGINE_VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      io.spark-pulse.engine="vllm-omni" \
      io.spark-pulse.variant="${ENGINE_VARIANT}"
