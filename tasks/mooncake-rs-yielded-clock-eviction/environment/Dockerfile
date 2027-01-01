# syntax=docker/dockerfile:1
FROM rust:1.93.1-bookworm@sha256:1d33950f982ca6411f5e0ee4850be46e03f066f1a9efaeb41922a0e59497c9c2

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_BUILD_JOBS=4 \
    MOONCAKE_SKIP_NATIVE_BUILD=1 \
    CARGO_PROFILE_DEV_DEBUG=0 \
    CARGO_PROFILE_TEST_DEBUG=0 \
    CARGO_INCREMENTAL=0 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80retries \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates git libnuma-dev protobuf-compiler \
      procps python3 python3-pip ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -s /bin/bash -u 1000 agent

RUN <<'INSTALL_EOF'
set -eu
cat > /tmp/requirements.lock <<'REQUIREMENTS_EOF'
# Locked Python tooling dependencies for mooncake-rs-yielded-clock-eviction.
# Resolved for CPython 3.11 (linux/amd64) with upload date <= 2026-12-16T08:48:57Z.
typing-extensions==4.12.2 \
    --hash=sha256:04e5ca0351e0f3f85c6853954072df659d0d13fac324d0072316b67d7794700d \
    --hash=sha256:1a7ead55c7e559dd4dee8856e3a88b41225abfe1ce8df57b7c13915fe121ffb8
REQUIREMENTS_EOF
pip3 install --break-system-packages --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.lock
rm -f /tmp/requirements.lock
chmod -R go-w /usr/local/lib/python3.11/dist-packages /usr/lib/python3/dist-packages
INSTALL_EOF

WORKDIR /workspace/mooncake

ARG MOONCAKE_BASE=b57d8769200acf703be4c082eac17ba798f59d5f
ARG MOONCAKE_TREE=cc29fd22279aa77016740cda695ec19b2a2fb063

RUN set -eu \
 && git init -q \
 && git config core.logAllRefUpdates false \
 && git config http.version HTTP/1.1 \
 && git remote add origin https://github.com/kvcache-ai/Mooncake.git \
 && git fetch --no-tags origin "$MOONCAKE_BASE" \
 && git checkout -q -b main "$MOONCAKE_BASE" \
 && git remote remove origin \
 && rm -rf .git/logs && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && test ! -e .git/shallow \
 && test "$(git rev-parse --is-shallow-repository)" = "false" \
 && test "$(git rev-parse HEAD)" = "$MOONCAKE_BASE" \
 && test "$(git rev-parse 'HEAD^{tree}')" = "$MOONCAKE_TREE" \
 && test -z "$(git remote)" \
 && test -z "$(git rev-list --all --not "$MOONCAKE_BASE")" \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)" \
 && echo '38f1272a1f959393f2b5e8b125af0a51ff3cf0e226f0f4860b6ae4758417bf45  mooncake-store-rs/Cargo.lock' | sha256sum -c - \
 && mkdir -p /opt/cargo-vendor /tmp/cargo-build-home \
 && CARGO_HOME=/tmp/cargo-build-home \
      cargo vendor --locked --manifest-path mooncake-store-rs/Cargo.toml /opt/cargo-vendor > /opt/cargo-vendor.config.toml \
 && rm -rf /tmp/cargo-build-home

RUN set -eu \
 && mkdir -p /opt/mooncake-baseline /opt/mooncake-target /tmp/cargo-prewarm-home \
 && cp /opt/cargo-vendor.config.toml /tmp/cargo-prewarm-home/config.toml \
 && CARGO_HOME=/tmp/cargo-prewarm-home CARGO_BUILD_JOBS=4 CARGO_TARGET_DIR=/opt/mooncake-target \
      cargo test --release --locked --offline --no-run \
      --manifest-path mooncake-store-rs/Cargo.toml \
      -p mooncake-store-client --lib \
 && CARGO_HOME=/tmp/cargo-prewarm-home CARGO_BUILD_JOBS=4 CARGO_TARGET_DIR=/opt/mooncake-target \
      cargo build --release --locked --offline \
      --manifest-path mooncake-store-rs/Cargo.toml \
      -p mooncake-store-client -p mooncake-store-rs-metadata -p mooncake-store-test-utils \
 && rm -rf /tmp/cargo-prewarm-home /opt/mooncake-target/release/deps/mooncake_store_client-* \
 && cp -a mooncake-store-rs /opt/mooncake-baseline/mooncake-store-rs \
 && (cd /opt/mooncake-baseline/mooncake-store-rs \
      && find . -type f \( -name 'Cargo.toml' -o -name 'Cargo.lock' -o -name 'build.rs' \) \
         | LC_ALL=C sort | xargs sha256sum) > /opt/mooncake-baseline/manifests.sha256 \
 && mkdir -p /home/agent/.cargo \
 && cp /opt/cargo-vendor.config.toml /home/agent/.cargo/config.toml \
 && chown -R agent:agent /workspace/mooncake /home/agent/.cargo \
 && chmod -R a+rX,go-w /opt/cargo-vendor /opt/cargo-vendor.config.toml /opt/mooncake-target \
 && chmod -R u+rX,go-rwx /opt/mooncake-baseline

RUN --network=none su agent -s /bin/bash -c 'test -z "$(git status --porcelain --untracked-files=no)"'

LABEL ai.infra.bench.base-commit="b57d8769200acf703be4c082eac17ba798f59d5f" \
      ai.infra.bench.dependency-cutoff="2026-12-16T08:48:57Z" \
      ai.infra.bench.project="kvcache-ai/Mooncake"

USER agent
