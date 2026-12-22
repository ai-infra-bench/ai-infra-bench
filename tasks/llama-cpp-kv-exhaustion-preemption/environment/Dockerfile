FROM ubuntu:24.04

ARG LLAMA_BASE=5dc06f60e3f02e04ff3a571343f91a11529229d3
ARG LLAMA_TREE=ee11c4e78622cca99f15e4be9fdec174a41092c9

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER root
WORKDIR /workspace/llama.cpp

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        ccache \
        cmake \
        curl \
        git \
        ninja-build \
        procps \
        python3 \
        ripgrep; \
    rm -rf /var/lib/apt/lists/*; \
    useradd --create-home --shell /bin/bash agent

RUN set -eux; \
    git init -q .; \
    git config core.logAllRefUpdates false; \
    git config user.name "AI Infra Bench"; \
    git config user.email "noreply@ai-infra-bench.local"; \
    git remote add origin https://github.com/ggml-org/llama.cpp.git; \
    git fetch --no-tags --depth=1 origin "$LLAMA_BASE"; \
    git checkout -q -b benchmark-base "$LLAMA_BASE"; \
    test "$(git rev-parse HEAD)" = "$LLAMA_BASE"; \
    test "$(git rev-parse 'HEAD^{tree}')" = "$LLAMA_TREE"; \
    git remote remove origin; \
    rm -rf .git/logs; \
    rm -f .git/FETCH_HEAD .git/ORIG_HEAD; \
    test -z "$(git remote)"; \
    test -z "$(git rev-list --all --not "$LLAMA_BASE")"; \
    test -z "$(git fsck --full --no-reflogs --unreachable --no-progress)"; \
    test -z "$(git status --porcelain)"; \
    cp -a /workspace/llama.cpp /opt/llama-work; \
    export CCACHE_DIR=/tmp/llama-ccache; \
    cmake -S /opt/llama-work -B /opt/llama-work/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DGGML_CUDA=OFF \
        -DGGML_METAL=OFF \
        -DGGML_VULKAN=OFF \
        -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_TESTS=ON \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_CURL=OFF; \
    cmake --build /opt/llama-work/build --target test-server-component llama-server -j"$(nproc)"; \
    mv /opt/llama-work /opt/llama-baseline; \
    chmod 700 /opt/llama-baseline; \
    cmake -S /workspace/llama.cpp -B /workspace/llama.cpp/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DGGML_CUDA=OFF \
        -DGGML_METAL=OFF \
        -DGGML_VULKAN=OFF \
        -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_TESTS=ON \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_CURL=OFF; \
    cmake --build /workspace/llama.cpp/build --target test-server-component llama-server -j"$(nproc)"; \
    rm -rf /tmp/llama-ccache; \
    chown -R agent:agent /workspace/llama.cpp

USER agent
CMD ["sleep", "infinity"]
