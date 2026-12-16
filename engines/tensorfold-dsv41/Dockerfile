# syntax=docker/dockerfile:1
# TensorFold's Zig engine for DeepSeek-V4.1-Flash on two GB10 nodes: the dsv41 family of bertholomus/TensorFold
# (branch deepseek-v41-zig-tp2), built from source at a pinned commit, with its kernel kit and chat template from
# bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10. Everything is fetched first; the compile runs without network.
ARG BUILD_IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04
ARG RUNTIME_IMAGE=nvidia/cuda:13.3.1-runtime-ubuntu24.04
ARG TENSORFOLD_REPO=https://github.com/bertholomus/TensorFold.git
ARG TENSORFOLD_REF=e100ee8b1d806a9f516d7a01cbcbf06ae98d77e1
ARG RECIPE_REPO=https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10.git
ARG RECIPE_REF=2f252f4a6c254242c374a40f38d7e5cb979db862
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
# The kit's five files git does not hold, from the author's own copy of the kit, pinned by revision and checked
# against kit/MANIFEST by kit/verify_kit.sh: the four RoPE tables (computed once with PyTorch on the CPU; the engine
# needs their exact last bits) and the image routing bias (43 small f32 tensors of DeepSeek's weights, MIT, byte for
# byte the same in the 1017 and the 1214 checkpoints).
ARG KIT_REPO=https://huggingface.co/bertholomus/DeepSeek-V4.1-Flash-TensorFold-TP2-2xGB10
ARG KIT_REF=28550e066c262cfe9acd3655866f90b2415c6765
ARG TOKENIZERS_VERSION=0.23.1
ARG PILLOW_VERSION=12.3.0
ARG ENGINE_VERSION=0.0.0
ARG ENGINE_VARIANT=dsv41
ARG BUILD_DATE=unknown
ARG GIT_SHA=unknown

FROM ${BUILD_IMAGE} AS build
ARG TENSORFOLD_REPO
ARG TENSORFOLD_REF
ARG RECIPE_REPO
ARG RECIPE_REF
ARG ZIG_VERSION
ARG ZIG_SHA256
ARG KIT_REPO
ARG KIT_REF
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils && rm -rf /var/lib/apt/lists/*
WORKDIR /b
RUN set -eu; \
    curl -fsSL -o zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"; echo "$ZIG_SHA256  zig.tar.xz" | sha256sum -c -; \
    mkdir zig && tar -xJf zig.tar.xz -C zig --strip-components=1 && rm zig.tar.xz; \
    git clone -q "$TENSORFOLD_REPO" src && git -C src checkout -q "$TENSORFOLD_REF"; \
    [ "$(git -C src rev-parse HEAD)" = "$TENSORFOLD_REF" ]; \
    git clone -q "$RECIPE_REPO" recipe && git -C recipe checkout -q "$RECIPE_REF"; \
    [ "$(git -C recipe rev-parse HEAD)" = "$RECIPE_REF" ]; \
    for f in rope-plain-cos.f32 rope-plain-sin.f32 rope-compressed-cos.f32 rope-compressed-sin.f32 vision/gate_bias_vl.safetensors; do \
      curl -fsSL -o "recipe/kit/$f" "$KIT_REPO/resolve/$KIT_REF/kit/$f"; done
# The first of two source changes: the RDMA ring's GID index was the literal 5 (where the author's link has its RoCE v2
# address); it is now TF_RDMA_GID_INDEX, 5 when unset. The count guards against a silent no-op on another commit.
RUN set -eu; cd src; \
    n=$(grep -rl '\.gid_index = 5 }' zig/src/families/dsv41/layer_main.zig zig/src/families/dsv41/model.zig | wc -l); [ "$n" = 2 ]; \
    sed -i 's/\.gid_index = 5 }/.gid_index = if (std.c.getenv("TF_RDMA_GID_INDEX")) |v| (std.fmt.parseInt(u8, std.mem.span(v), 10) catch 5) else 5 }/g' \
      zig/src/families/dsv41/layer_main.zig zig/src/families/dsv41/model.zig; \
    [ "$(grep -c 'TF_RDMA_GID_INDEX' zig/src/families/dsv41/layer_main.zig zig/src/families/dsv41/model.zig | awk -F: '{s+=$2} END {print s}')" = 3 ]
# The second: the rank cache widened only F16 tensors to F32, and nixlab's Obliterated pack keeps the Engram q/k weights
# in BF16 (UnsupportedConversion). A BF16 value is the upper half of the F32 one, so the widening is exact.
RUN set -eu; cd src; f=zig/src/families/dsv41/checkpoint.zig; \
    sed -i 's/^\( *\)if (from == \.f16 and k\.dtype\.? == \.f32) return widenHalf(t\.bytes, out);$/&\n\1if (from == .bf16 and k.dtype.? == .f32) {\n\1    for (0..t.bytes.len \/ 2) |i| std.mem.writeInt(u32, out[4 * i ..][0..4], @as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16, .little);\n\1    return;\n\1}/' "$f"; \
    [ "$(grep -c 'from == \.bf16' "$f")" = 1 ]
RUN --network=none set -eu; cd src; \
    HOME=/tmp ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache /b/zig/zig build install native \
      -Dtarget=aarch64-linux-gnu.2.28 -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121; \
    mkdir -p /opt/dsv41/engine /opt/dsv41/chat; \
    cp zig-out/native/bin/tensorfold-native zig-out/bin/tf-dsv41-lanes zig-out/bin/tf-dsv41-rank-cache /opt/dsv41/engine/; \
    cp tools/dsv41-zig/inputs/make_token_map.py /opt/dsv41/engine/; \
    f=$(find zig-out .zig-cache \( -name 'rdma_gather*.fatbin' -o -name 'dsv41_rdma*.fatbin' \) | head -n 1); [ -n "$f" ]; \
    cp "$f" /opt/dsv41/engine/rdma_gather.fatbin; \
    cp LICENSE /opt/dsv41/LICENSE-TensorFold; cp -r LICENSES /opt/dsv41/LICENSES-TensorFold
RUN --network=none set -eu; \
    cp -r recipe/kit /opt/dsv41/kit; \
    : 'verify_kit.sh wants a model config only to make the RoPE tables; they are here, so any file stands in'; \
    /opt/dsv41/kit/verify_kit.sh --kit /opt/dsv41/kit /opt/dsv41/kit/rope.json; \
    cp recipe/chat/chat_template.jinja /opt/dsv41/chat/; \
    cp recipe/LICENSE /opt/dsv41/LICENSE-recipe; cp recipe/NOTICE recipe/ATTRIBUTION.md /opt/dsv41/

FROM ${RUNTIME_IMAGE} AS runner
ARG RUNTIME_IMAGE
ARG TOKENIZERS_VERSION
ARG PILLOW_VERSION
ARG TENSORFOLD_REF
ARG RECIPE_REF
ARG ENGINE_VERSION
ARG ENGINE_VARIANT
ARG BUILD_DATE
ARG GIT_SHA
ENV DEBIAN_FRONTEND=noninteractive
# What the static engine opens at run time and the base does not have: the verbs libraries for the RDMA ring and
# NCCL's IB transport, libturbojpeg, and a Python with Pillow (the engine's child that decodes images other than
# PNG) and `tokenizers` (the token map, made once). cuBLAS and NCCL 2.30.7 are the base's own.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl procps python3 python3-pip \
      libibverbs1 ibverbs-providers rdma-core libturbojpeg && \
    python3 -m pip install --no-cache-dir --break-system-packages "tokenizers==${TOKENIZERS_VERSION}" "pillow==${PILLOW_VERSION}" && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/dsv41/ /opt/dsv41/
COPY dsv41-serve /opt/dsv41/bin/dsv41-serve
ENV PATH=/opt/dsv41/bin:${PATH}
RUN set -eu; chmod 0755 /opt/dsv41/bin/dsv41-serve; mkdir -p /workspace; \
    { echo "engine: tensorfold"; echo "variant: ${ENGINE_VARIANT}"; echo "version: ${ENGINE_VERSION}"; \
      echo "build_date: ${BUILD_DATE}"; echo "git_sha: ${GIT_SHA}"; echo "base_image: ${RUNTIME_IMAGE}"; \
      echo "tensorfold_ref: ${TENSORFOLD_REF}"; echo "recipe_ref: ${RECIPE_REF}"; } > /opt/dsv41/engine-info.yaml
WORKDIR /workspace
