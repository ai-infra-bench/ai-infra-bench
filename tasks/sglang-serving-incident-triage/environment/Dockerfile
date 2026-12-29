FROM alpine/git:2.49.1@sha256:c0280cf9572316299b08544065d3bf35db65043d5e3963982ec50647d2746e26 AS source

ARG SGLANG_UPSTREAM_SHA=bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2
ARG SGLANG_UPSTREAM_TREE=97df44b4fd1f3d4e27cf21fe0c35446fa608d9dd

COPY ops /tmp/ops

RUN set -eux; \
    git init -q /src/sglang; \
    git -C /src/sglang config core.logAllRefUpdates false; \
    git -C /src/sglang remote add origin https://github.com/sgl-project/sglang.git; \
    git -C /src/sglang fetch --depth=1 --no-tags origin "${SGLANG_UPSTREAM_SHA}"; \
    git -C /src/sglang checkout -q FETCH_HEAD; \
    test "$(git -C /src/sglang rev-parse HEAD)" = "${SGLANG_UPSTREAM_SHA}"; \
    test "$(git -C /src/sglang rev-parse 'HEAD^{tree}')" = "${SGLANG_UPSTREAM_TREE}"; \
    rm -rf /src/sglang/.git; \
    cp -a /tmp/ops /src/sglang/ops; \
    chmod 0755 /src/sglang/ops/launch_server.py /src/sglang/ops/repro_incident.py; \
    rm -rf /tmp/ops; \
    git init -q /src/sglang; \
    git -C /src/sglang config core.logAllRefUpdates false; \
    git -C /src/sglang config user.name "SGLang Ops"; \
    git -C /src/sglang config user.email "ops@sglang.local"; \
    git -C /src/sglang add -A; \
    GIT_AUTHOR_DATE="2026-02-23T05:10:33Z" \
    GIT_COMMITTER_DATE="2026-02-23T05:10:33Z" \
    git -C /src/sglang commit -q -m "Initialize production serving workspace"; \
    git -C /src/sglang branch -M main; \
    rm -rf /src/sglang/.git/logs; \
    rm -f /src/sglang/.git/FETCH_HEAD /src/sglang/.git/ORIG_HEAD; \
    test -z "$(git -C /src/sglang remote)"; \
    test -z "$(git -C /src/sglang for-each-ref --format='%(refname)' refs/remotes refs/tags)"; \
    test "$(git -C /src/sglang rev-list --all --count)" = 1; \
    test -z "$(git -C /src/sglang status --porcelain)"; \
    test -z "$(git -C /src/sglang fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)"

FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime@sha256:28fb54912f51b59d80f696da9e551ac1da601ce761195f5ff8dd59dccdcd1516

USER root

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH=/workspace/sglang/python

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gcc \
        git \
        libc6-dev \
        libnuma1 \
        lsof \
        procps \
        ripgrep \
        util-linux; \
    rm -rf /var/lib/apt/lists/*

COPY lock/requirements.txt /opt/sglang-requirements.txt
RUN set -eux; \
    pip install --no-cache-dir --require-hashes --no-deps -r /opt/sglang-requirements.txt; \
    rm -rf /opt/conda/lib/python3.11/site-packages/deep_gemm*

COPY build_tiny_model.py /tmp/build_tiny_model.py
RUN set -eux; \
    python3 /tmp/build_tiny_model.py; \
    rm -f /tmp/build_tiny_model.py

COPY --from=source /src/sglang /workspace/sglang

RUN set -eux; \
    if ! id -u agent >/dev/null 2>&1; then \
        useradd --create-home --shell /bin/bash agent; \
    fi; \
    chown -R root:root /opt/models /opt/sglang-requirements.txt; \
    chmod -R go-w /opt/models /opt/sglang-requirements.txt; \
    find /opt/conda/lib/python3.11/site-packages -perm /022 -exec chmod go-w {} +; \
    chown -R agent:agent /workspace/sglang; \
    rm -f /root/.bash_history /home/agent/.bash_history

USER agent
WORKDIR /workspace/sglang
CMD ["/bin/bash"]
