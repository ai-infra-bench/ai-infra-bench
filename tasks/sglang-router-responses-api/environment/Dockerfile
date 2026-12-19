# syntax=docker/dockerfile:1
ARG SGLANG_BASE_SHA=a3fd615a9714a11f389ce9ca114dc15f27a07bb9
ARG SGLANG_DEPENDENCY_CUTOFF=2026-11-19T22:28:09Z
ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git

FROM python:3.12.11-slim-trixie@sha256:47ae396f09c1303b8653019811a8498470603d7ffefc29cb07c88f1f8cb3d19f
ARG SGLANG_BASE_SHA
ARG SGLANG_DEPENDENCY_CUTOFF
ARG SGLANG_REPO
ARG TARGETARCH
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# System packages come from the Debian snapshot taken at the task cutoff.
RUN snapshot_timestamp="$(printf '%s' "$SGLANG_DEPENDENCY_CUTOFF" | tr -d ':-')" \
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
      > /etc/apt/sources.list.d/debian.sources \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl git jq less lsof pkg-config procps protobuf-compiler ripgrep \
      util-linux \
 && rm -rf /var/lib/apt/lists/*

ARG RUSTUP_VERSION=1.29.0
ARG RUST_TOOLCHAIN=1.92.0
RUN case "$TARGETARCH" in \
      amd64) rust_target=x86_64-unknown-linux-gnu; rustup_sha=4acc9acc76d5079515b46346a485974457b5a79893cfb01112423c89aeb5aa10 ;; \
      arm64) rust_target=aarch64-unknown-linux-gnu; rustup_sha=9732d6c5e2a098d3521fca8145d826ae0aaa067ef2385ead08e6feac88fa5792 ;; \
      *) echo "Unsupported architecture: $TARGETARCH" >&2; exit 1 ;; \
    esac \
 && curl --http1.1 -L --retry 10 --retry-all-errors --connect-timeout 30 --max-time 600 \
      --proto '=https' --tlsv1.2 -sSf \
      "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/${rust_target}/rustup-init" \
      -o /usr/local/bin/rustup-init \
 && printf '%s  %s\n' "$rustup_sha" /usr/local/bin/rustup-init | sha256sum -c - \
 && chmod 0755 /usr/local/bin/rustup-init \
 && useradd --create-home --shell /bin/bash agent \
 && install -d -o agent -g agent /workspace /workspace/sglang /home/agent/.cargo

# Toolchain and vendored crates are root-owned so the agent can build with them
# but cannot alter what the verifier later builds against.
ENV RUSTUP_HOME=/opt/rustup \
    RUSTUP_TOOLCHAIN=1.92.0 \
    CARGO_HOME=/home/agent/.cargo \
    CARGO_TARGET_DIR=/home/agent/sgl-router-target \
    PATH=/opt/cargo/bin:$PATH

RUN export CARGO_HOME=/opt/cargo \
 && rustup-init -y --no-modify-path --profile minimal --default-toolchain none \
 && rustup toolchain install "$RUST_TOOLCHAIN" --profile minimal --component rustfmt,clippy \
 && rustup default "$RUST_TOOLCHAIN" \
 && rm -rf /opt/rustup/downloads /opt/rustup/tmp \
 && rustc --version && cargo --version

# Base is the parent of sgl-project/sglang#42314, fetched as a single commit.
USER agent
WORKDIR /workspace/sglang
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch -q --depth=1 --no-tags "$SGLANG_REPO" "$SGLANG_BASE_SHA" \
 && git checkout -q -b main "$SGLANG_BASE_SHA" \
 && rm -f .git/FETCH_HEAD \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1

# Vendor the locked crates once, then build offline. Build outputs live outside the checkout.
USER root
WORKDIR /workspace/sglang/sgl-router
RUN CARGO_HOME=/tmp/cargo-vendor-home cargo vendor --locked /opt/cargo-vendor > /home/agent/.cargo/config.toml \
 && printf '\n[net]\noffline = true\n' >> /home/agent/.cargo/config.toml \
 && chown agent:agent /home/agent/.cargo/config.toml \
 && install -o root -g root -m 644 /home/agent/.cargo/config.toml /opt/cargo-vendor-config.toml \
 && chmod -R a+rX /opt/cargo-vendor \
 && rm -rf /tmp/cargo-vendor-home
USER agent
RUN cargo build --locked --offline \
 && cargo test --locked --offline --test proxy --no-run \
 && rm -rf /home/agent/.cargo/registry /home/agent/.cargo/git \
      /home/agent/.cargo/.global-cache /home/agent/.cargo/.package-cache \
      /home/agent/.cargo/.package-cache-mutate

# A root-owned copy of the router's Base test suite: the verifier builds its test tree from it.
USER root
WORKDIR /workspace/sglang
RUN test -z "$(git -c safe.directory=/workspace/sglang status --porcelain -- sgl-router/tests)" \
 && cp -a sgl-router/tests /opt/sgl-router-base-tests \
 && chown -R root:root /opt/sgl-router-base-tests \
 && chmod -R a+rX,go-w /opt/sgl-router-base-tests
LABEL ai.infra.bench.base-commit=$SGLANG_BASE_SHA \
      ai.infra.bench.dependency-cutoff=$SGLANG_DEPENDENCY_CUTOFF
CMD ["sleep", "infinity"]
