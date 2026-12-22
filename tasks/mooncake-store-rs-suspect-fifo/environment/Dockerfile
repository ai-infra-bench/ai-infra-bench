# syntax=docker/dockerfile:1
FROM rust:1.93.1-bookworm@sha256:1d33950f982ca6411f5e0ee4850be46e03f066f1a9efaeb41922a0e59497c9c2

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/opt/cargo \
    MOONCAKE_SKIP_NATIVE_BUILD=1 \
    CARGO_PROFILE_DEV_DEBUG=0 \
    CARGO_PROFILE_TEST_DEBUG=0 \
    CARGO_INCREMENTAL=0

RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf '%s\n' \
    'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261218T083923Z bookworm main' \
    'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian-security/20261218T083923Z bookworm-security main' \
    > /etc/apt/sources.list \
 && apt-get -o Acquire::Check-Valid-Until=false update \
 && apt-get install -y --no-install-recommends bash ca-certificates git libnuma-dev protobuf-compiler python3 procps ripgrep \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -s /bin/bash -u 1000 agent

WORKDIR /workspace/mooncake

RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git remote add origin https://github.com/kvcache-ai/Mooncake.git \
 && git fetch --depth=1 --no-tags origin e00a697535b0ad8beed70e7022cd4e4831a328b8 \
 && git checkout -q -b main e00a697535b0ad8beed70e7022cd4e4831a328b8 \
 && git remote remove origin \
 && rm -rf .git/logs && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && test "$(git rev-parse HEAD)" = e00a697535b0ad8beed70e7022cd4e4831a328b8 \
 && test -z "$(git remote)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)" \
 && echo '7d32d62d47194ce619dfc8f821204fd5d9b3522b17895e09952b8a07c8e433c1  mooncake-store-rs/Cargo.lock' | sha256sum -c - \
 && mkdir -p /opt/cargo /opt/mooncake-baseline /opt/mooncake-target \
 && cargo fetch --locked --manifest-path mooncake-store-rs/Cargo.toml \
 && CARGO_TARGET_DIR=/opt/mooncake-target cargo test --locked --offline --no-run \
      --manifest-path mooncake-store-rs/Cargo.toml \
      -p mooncake-store-authority \
      -p mooncake-store-route \
      -p mooncake-store-client \
 && cp -a mooncake-store-rs /opt/mooncake-baseline/mooncake-store-rs \
 && chown -R agent:agent /workspace/mooncake \
 && chmod -R a+rX,go-w /opt/cargo /opt/mooncake-baseline /opt/mooncake-target

RUN --network=none su agent -s /bin/bash -c 'test -z "$(git status --porcelain --untracked-files=no)"'

LABEL ai.infra.bench.base-commit="e00a697535b0ad8beed70e7022cd4e4831a328b8" \
      ai.infra.bench.dependency-cutoff="2026-12-18T08:39:23Z" \
      ai.infra.bench.project="kvcache-ai/Mooncake"
