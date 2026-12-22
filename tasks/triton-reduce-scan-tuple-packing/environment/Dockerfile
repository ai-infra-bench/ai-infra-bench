# syntax=docker/dockerfile:1

ARG TRITON_BASE_SHA=75b01d7ebeadce723f439e8ddfc109ae61b3af35
ARG TRITON_BASE_TREE=b5147855f0eaa101201a94445050e89f312225bf
ARG TRITON_DEPENDENCY_CUTOFF=2026-12-10T14:29:22Z
ARG TRITON_REPO=https://github.com/triton-lang/triton.git

######################### PINNED SYSTEM BASE #########################
FROM python:3.12.11-slim-trixie@sha256:47ae396f09c1303b8653019811a8498470603d7ffefc29cb07c88f1f8cb3d19f AS base
ARG TRITON_DEPENDENCY_CUTOFF

RUN snapshot_timestamp="$(printf '%s' "$TRITON_DEPENDENCY_CUTOFF" | tr -d ':-')" \
 && printf '%s\n' \
      'Types: deb' \
      "URIs: https://snapshot.debian.org/archive/debian/${snapshot_timestamp}/" \
      'Suites: trixie' \
      'Components: main' \
      'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
      'Check-Valid-Until: no' \
      '' \
      'Types: deb' \
      "URIs: https://snapshot.debian.org/archive/debian-security/${snapshot_timestamp}/" \
      'Suites: trixie-security' \
      'Components: main' \
      'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
      'Check-Valid-Until: no' \
      > /etc/apt/sources.list.d/debian.sources

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/llvm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash build-essential ca-certificates ccache cmake curl git \
      libtinfo-dev libxml2-dev libzstd-dev ninja-build pkg-config \
      unzip zlib1g-dev zstd \
 && rm -rf /var/lib/apt/lists/*

COPY lock/requirements.txt /opt/triton-requirements.txt
RUN pip install --no-cache-dir -r /opt/triton-requirements.txt \
 && rm -f /opt/triton-requirements.txt

######################### PREBUILT LLVM + HEADERS + GTEST #########################
# Pinned artifacts from base_commit cmake/llvm-info.json, cmake/json-version.txt,
# and unittest/googletest.cmake (all published before 2026-12-10T14:29:22Z).
ARG LLVM_ARCHIVE_URL=https://oaitriton.blob.core.windows.net/public/llvm-builds/llvm-18f9e623-ubuntu-x64-2.tar.gz
ARG LLVM_ARCHIVE_SHA256=7a8c5051179055f6b6d2a6dbaa4297d2ff2cf6e8a8bf177518ebc2ceab9db8cd
ARG JSON_ARCHIVE_URL=https://github.com/nlohmann/json/releases/download/v3.11.3/include.zip
ARG JSON_ARCHIVE_SHA256=a22461d13119ac5c78f205d3df1db13403e58ce1bb1794edc9313677313f4a9d
ARG GTEST_ARCHIVE_URL=https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
ARG GTEST_ARCHIVE_SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c

RUN set -eux; \
    curl --http1.1 -L --retry 10 --retry-all-errors --connect-timeout 30 --max-time 900 \
      --proto '=https' --tlsv1.2 -sSf "$LLVM_ARCHIVE_URL" -o /tmp/llvm.tar.gz; \
    printf '%s  %s\n' "$LLVM_ARCHIVE_SHA256" /tmp/llvm.tar.gz | sha256sum -c -; \
    mkdir -p /opt/llvm-unpack /opt/llvm; \
    tar -xzf /tmp/llvm.tar.gz -C /opt/llvm-unpack; \
    if [ -d /opt/llvm-unpack/bin ]; then \
      mv /opt/llvm-unpack/* /opt/llvm/; \
    else \
      mv /opt/llvm-unpack/*/* /opt/llvm/; \
    fi; \
    rm -rf /opt/llvm-unpack /tmp/llvm.tar.gz; \
    test -x /opt/llvm/bin/FileCheck; \
    test -d /opt/llvm/lib/cmake/mlir; \
    \
    curl --http1.1 -L --retry 10 --retry-all-errors --connect-timeout 30 --max-time 300 \
      --proto '=https' --tlsv1.2 -sSf "$JSON_ARCHIVE_URL" -o /tmp/json.zip; \
    printf '%s  %s\n' "$JSON_ARCHIVE_SHA256" /tmp/json.zip | sha256sum -c -; \
    mkdir -p /opt/json; \
    unzip -q /tmp/json.zip -d /opt/json; \
    rm -f /tmp/json.zip; \
    test -f /opt/json/include/nlohmann/json.hpp; \
    \
    curl --http1.1 -L --retry 10 --retry-all-errors --connect-timeout 30 --max-time 300 \
      --proto '=https' --tlsv1.2 -sSf "$GTEST_ARCHIVE_URL" -o /tmp/gtest.tar.gz; \
    printf '%s  %s\n' "$GTEST_ARCHIVE_SHA256" /tmp/gtest.tar.gz | sha256sum -c -; \
    mkdir -p /opt/googletest; \
    tar -xzf /tmp/gtest.tar.gz --strip-components=1 -C /opt/googletest; \
    rm -f /tmp/gtest.tar.gz; \
    test -f /opt/googletest/CMakeLists.txt; \
    mkdir -p /opt/triton-cache

######################### PINNED TRITON SOURCE #########################
ARG TRITON_BASE_SHA
ARG TRITON_BASE_TREE
ARG TRITON_REPO

RUN useradd --create-home --shell /bin/bash agent \
 && mkdir -p /workspace/triton \
 && git -C /workspace/triton init -q \
 && git -C /workspace/triton config core.logAllRefUpdates false \
 && git -C /workspace/triton config user.name "AI Infra Bench" \
 && git -C /workspace/triton config user.email "noreply@ai-infra-bench.local" \
 && git -C /workspace/triton remote add origin "$TRITON_REPO" \
 && git -C /workspace/triton fetch --no-tags origin "$TRITON_BASE_SHA" \
 && git -C /workspace/triton checkout -q -b main "$TRITON_BASE_SHA" \
 && test "$(git -C /workspace/triton rev-parse HEAD)" = "$TRITON_BASE_SHA" \
 && test "$(git -C /workspace/triton rev-parse 'HEAD^{tree}')" = "$TRITON_BASE_TREE" \
 && git -C /workspace/triton remote remove origin \
 && rm -rf /workspace/triton/.git/logs \
 && rm -f /workspace/triton/.git/FETCH_HEAD /workspace/triton/.git/ORIG_HEAD \
 && test ! -e /workspace/triton/.git/shallow \
 && test -z "$(git -C /workspace/triton remote)" \
 && test -z "$(git -C /workspace/triton rev-list --all --not "$TRITON_BASE_SHA")" \
 && test -z "$(git -C /workspace/triton fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)" \
 && test -z "$(git -C /workspace/triton status --porcelain)"

######################### PRE-WARMED NINJA BUILDS #########################
# Build triton-opt and TestSwizzling once with ccache so both the agent's
# /opt/triton-build and the root-only verifier baseline /opt/triton-baseline
# support ~10s offline incremental rebuilds without compiling LLVM.
RUN set -eux; \
    export CCACHE_DIR=/tmp/triton-ccache; \
    mkdir -p "$CCACHE_DIR" /opt/triton-build /opt/triton-baseline; \
    cmake -S /workspace/triton -B /opt/triton-build -G Ninja \
      -DCMAKE_BUILD_TYPE=TritonBuildWithO1 \
      -DTRITON_BUILD_PYTHON_MODULE=OFF \
      -DTRITON_BUILD_PROTON=OFF \
      -DTRITON_BUILD_NVIDIA_GSAN_RUNTIME=OFF \
      -DTRITON_BUILD_UT=ON \
      -DTRITON_OFFLINE_BUILD=ON \
      -DTRITON_BUILD_WITH_CCACHE=ON \
      -DTRITON_CODEGEN_BACKENDS="nvidia;amd" \
      -DTRITON_CACHE_PATH=/opt/triton-cache \
      -DLLVM_SYSPATH=/opt/llvm \
      -DJSON_SYSPATH=/opt/json \
      -DGOOGLETEST_DIR=/opt/googletest \
      -DTRITON_PARALLEL_LINK_JOBS=2; \
    cmake --build /opt/triton-build --target triton-opt TestSwizzling -j "$(nproc)"; \
    test -x /opt/triton-build/bin/triton-opt; \
    test -x /opt/triton-build/unittest/Dialect/TritonGPU/TestSwizzling; \
    \
    cp -a /workspace/triton /opt/triton-baseline/src; \
    rm -rf /opt/triton-baseline/src/.git; \
    cmake -S /opt/triton-baseline/src -B /opt/triton-baseline/build -G Ninja \
      -DCMAKE_BUILD_TYPE=TritonBuildWithO1 \
      -DTRITON_BUILD_PYTHON_MODULE=OFF \
      -DTRITON_BUILD_PROTON=OFF \
      -DTRITON_BUILD_NVIDIA_GSAN_RUNTIME=OFF \
      -DTRITON_BUILD_UT=ON \
      -DTRITON_OFFLINE_BUILD=ON \
      -DTRITON_BUILD_WITH_CCACHE=ON \
      -DTRITON_CODEGEN_BACKENDS="nvidia;amd" \
      -DTRITON_CACHE_PATH=/opt/triton-cache \
      -DLLVM_SYSPATH=/opt/llvm \
      -DJSON_SYSPATH=/opt/json \
      -DGOOGLETEST_DIR=/opt/googletest \
      -DTRITON_PARALLEL_LINK_JOBS=2; \
    cmake --build /opt/triton-baseline/build --target triton-opt TestSwizzling -j "$(nproc)"; \
    test -x /opt/triton-baseline/build/bin/triton-opt; \
    test -x /opt/triton-baseline/build/unittest/Dialect/TritonGPU/TestSwizzling; \
    \
    rm -rf "$CCACHE_DIR"; \
    chown -R agent:agent /workspace/triton /opt/triton-build /opt/triton-cache; \
    chown -R root:root /opt/triton-baseline; \
    chmod 0700 /opt/triton-baseline; \
    test -z "$(git -C /workspace/triton -c safe.directory=/workspace/triton status --porcelain)"

WORKDIR /workspace/triton
LABEL ai.infra.bench.base-commit=$TRITON_BASE_SHA \
      ai.infra.bench.dependency-cutoff=$TRITON_DEPENDENCY_CUTOFF
ENTRYPOINT []
CMD ["sleep", "infinity"]
