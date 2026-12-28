FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

ARG LLAMA_BASE=26c4f74c721af944961d61e71f27a9ad41021027

ENV DEBIAN_FRONTEND=noninteractive

USER root
WORKDIR /workspace/llama.cpp

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates; \
    printf '%s\n' 'Types: deb' 'URIs: https://snapshot.ubuntu.com/ubuntu/20261222T000000Z/' \
        'Suites: noble noble-updates noble-security' 'Components: main universe' \
        'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg' \
        > /etc/apt/sources.list.d/ubuntu.sources; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        ninja-build \
        ocl-icd-opencl-dev \
        python3; \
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
    git remote remove origin; \
    rm -rf .git/logs; \
    rm -f .git/FETCH_HEAD .git/ORIG_HEAD; \
    test -z "$(git remote)"; \
    test -z "$(git rev-list --all --not "$LLAMA_BASE")"; \
    test -z "$(git fsck --full --no-reflogs --unreachable --no-progress)"; \
    test -z "$(git status --porcelain)"; \
    chown -R agent:agent /workspace/llama.cpp

USER agent
CMD ["sleep", "infinity"]
