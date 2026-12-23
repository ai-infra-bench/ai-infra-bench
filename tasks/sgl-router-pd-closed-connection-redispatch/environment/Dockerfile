# syntax=docker/dockerfile:1
FROM rust:1.92.0-bookworm@sha256:e90e846de4124376164ddfbaab4b0774c7bdeef5e738866295e5a90a34a307a2

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/opt/cargo \
    CARGO_TARGET_DIR=/home/agent/sgl-router-target \
    CARGO_PROFILE_DEV_DEBUG=0 \
    CARGO_PROFILE_TEST_DEBUG=0 \
    CARGO_INCREMENTAL=0

RUN apt-get -o Acquire::Retries=5 update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates git jq pkg-config procps protobuf-compiler python3 ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -s /bin/bash -u 1000 agent \
 && install -d -o agent -g agent /home/agent/sgl-router-target \
 && mkdir -p /workspace/sglang

WORKDIR /workspace/sglang

RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git remote add origin https://github.com/sgl-project/sglang.git \
 && git fetch --depth=1 --no-tags origin 8c191bdd1bd60c30d8aabaeb89595d35b036fb04 \
 && git checkout -q -b main 8c191bdd1bd60c30d8aabaeb89595d35b036fb04 \
 && git remote remove origin \
 && rm -rf .git/logs && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && test "$(git rev-parse HEAD)" = 8c191bdd1bd60c30d8aabaeb89595d35b036fb04 \
 && test -z "$(git remote)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1 \
 && echo '572d1f9fc48f452413a98cefeaf2cfc2a322abee18ecfa9e35e912d427864ed1  sgl-router/Cargo.lock' | sha256sum -c -

WORKDIR /workspace/sglang/sgl-router

RUN mkdir -p /opt/cargo /opt/cargo-vendor /opt/sgl-router-baseline /opt/sgl-router-target \
 && CARGO_HOME=/tmp/cargo-vendor-home cargo vendor --locked /opt/cargo-vendor > /opt/cargo/config.toml \
 && printf '\n[net]\noffline = true\n' >> /opt/cargo/config.toml \
 && rm -rf /tmp/cargo-vendor-home \
 && CARGO_TARGET_DIR=/opt/sgl-router-target cargo test --locked --offline --test proxy --no-run \
 && cp -a /workspace/sglang/sgl-router /opt/sgl-router-baseline/sgl-router \
 && cp -a /workspace/sglang/rust /opt/sgl-router-baseline/rust \
 && chown -R root:root /opt/cargo /opt/cargo-vendor /opt/sgl-router-baseline /opt/sgl-router-target \
 && chmod -R a+rX,go-w /opt/cargo /opt/cargo-vendor /opt/sgl-router-baseline /opt/sgl-router-target \
 && chown -R agent:agent /workspace/sglang /home/agent/sgl-router-target

WORKDIR /workspace/sglang

RUN --network=none su agent -s /bin/bash -c 'test -z "$(git status --porcelain --untracked-files=no)"'

LABEL ai.infra.bench.base-commit="8c191bdd1bd60c30d8aabaeb89595d35b036fb04" \
      ai.infra.bench.dependency-cutoff="2026-12-09T03:12:38Z" \
      ai.infra.bench.project="sgl-project/sglang"

CMD ["sleep", "infinity"]
