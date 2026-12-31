# syntax=docker/dockerfile:1
FROM rust:1.93.1-bookworm@sha256:1d33950f982ca6411f5e0ee4850be46e03f066f1a9efaeb41922a0e59497c9c2

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_BUILD_JOBS=4 \
    CARGO_PROFILE_DEV_DEBUG=0 \
    CARGO_PROFILE_TEST_DEBUG=0 \
    CARGO_INCREMENTAL=0 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80retries \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates git pkg-config procps \
      python3 python3-pip ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -s /bin/bash -u 1000 agent

RUN <<'INSTALL_EOF'
set -eu
cat > /tmp/requirements.lock <<'REQUIREMENTS_EOF'
# Locked Python tooling dependencies for vllm-rust-incremental-byte-detokenizer.
# Resolved for CPython 3.11 (linux/amd64) with upload date <= 2026-12-17T11:28:24Z.
typing-extensions==4.12.2 \
    --hash=sha256:04e5ca0351e0f3f85c6853954072df659d0d13fac324d0072316b67d7794700d \
    --hash=sha256:1a7ead55c7e559dd4dee8856e3a88b41225abfe1ce8df57b7c13915fe121ffb8
REQUIREMENTS_EOF
pip3 install --break-system-packages --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.lock
rm -f /tmp/requirements.lock
chmod -R go-w /usr/local/lib/python3.11/dist-packages /usr/lib/python3/dist-packages
INSTALL_EOF

WORKDIR /workspace/vllm

ARG VLLM_BASE=778527c5c04e4f0a69cd4760296a33ce92c48db9
ARG VLLM_TREE=ed56fb112c772e083c93d5fb26c24777762cd192

RUN set -eu \
 && git init -q \
 && git config core.logAllRefUpdates false \
 && git config http.version HTTP/1.1 \
 && git remote add origin https://github.com/vllm-project/vllm.git \
 && git fetch --no-tags origin "$VLLM_BASE" \
 && git checkout -q -b main "$VLLM_BASE" \
 && git remote remove origin \
 && rm -rf .git/logs && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && test ! -e .git/shallow \
 && test "$(git rev-parse --is-shallow-repository)" = "false" \
 && test "$(git rev-parse HEAD)" = "$VLLM_BASE" \
 && test "$(git rev-parse 'HEAD^{tree}')" = "$VLLM_TREE" \
 && test -z "$(git remote)" \
 && test -z "$(git rev-list --all --not "$VLLM_BASE")" \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)" \
 && echo 'e5f6ed1a92224db0fbf73e47f9ac3e38e1627e2621dae39ad7dc6f01f466a67f  rust/Cargo.lock' | sha256sum -c - \
 && mkdir -p /opt/cargo-vendor /tmp/cargo-build-home \
 && CARGO_HOME=/tmp/cargo-build-home \
      cargo vendor --locked --manifest-path rust/Cargo.toml /opt/cargo-vendor > /opt/cargo-vendor.config.toml \
 && rm -rf /tmp/cargo-build-home

RUN set -eu \
 && mkdir -p /opt/vllm-baseline /opt/vllm-tokenizer-target /tmp/cargo-prewarm-home \
 && cp /opt/cargo-vendor.config.toml /tmp/cargo-prewarm-home/config.toml \
 && CARGO_HOME=/tmp/cargo-prewarm-home CARGO_BUILD_JOBS=4 CARGO_TARGET_DIR=/opt/vllm-tokenizer-target \
      cargo test --release --locked --offline --no-run \
      --manifest-path rust/Cargo.toml \
      -p vllm-tokenizer --lib \
 && CARGO_HOME=/tmp/cargo-prewarm-home CARGO_BUILD_JOBS=4 CARGO_TARGET_DIR=/opt/vllm-tokenizer-target \
      cargo build --release --locked --offline \
      --manifest-path rust/Cargo.toml \
      -p vllm-tokenizer \
 && rm -rf /tmp/cargo-prewarm-home \
      /opt/vllm-tokenizer-target/release/deps/vllm_tokenizer-* \
      /opt/vllm-tokenizer-target/release/deps/libvllm_tokenizer* \
 && cp -a rust /opt/vllm-baseline/rust \
 && (cd /opt/vllm-baseline/rust \
      && find . -type f \( -name 'Cargo.toml' -o -name 'Cargo.lock' -o -name 'build.rs' \) \
         | LC_ALL=C sort | xargs sha256sum) > /opt/vllm-baseline/manifests.sha256 \
 && mkdir -p /home/agent/.cargo \
 && cp /opt/cargo-vendor.config.toml /home/agent/.cargo/config.toml \
 && chown -R agent:agent /workspace/vllm /home/agent/.cargo \
 && chmod -R a+rX,go-w /opt/cargo-vendor /opt/cargo-vendor.config.toml /opt/vllm-tokenizer-target \
 && chmod -R u+rX,go-rwx /opt/vllm-baseline

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
