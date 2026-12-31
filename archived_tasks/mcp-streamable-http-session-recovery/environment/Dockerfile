# syntax=docker/dockerfile:1
# Adapted from templates/pi-harbor-node: pinned source, root-owned toolchain,
# an unprivileged agent and empty build context. No Pi-specific model catalog.
FROM node:22.19.0-bookworm-slim@sha256:4a4884e8a44826194dff92ba316264f392056cbe243dcc9fd3551e71cea02b90
ENV DEBIAN_FRONTEND=noninteractive CI=1 npm_config_update_notifier=false
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf '%s\n' \
    'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20260224T215352Z bookworm main' \
    'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian-security/20260224T215352Z bookworm-security main' \
    > /etc/apt/sources.list \
 && apt-get -o Acquire::Check-Valid-Until=false update \
 && apt-get install -y --no-install-recommends bash ca-certificates git python3 procps ripgrep \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace/mcp
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git remote add origin https://github.com/modelcontextprotocol/typescript-sdk.git \
 && git fetch --depth=32 --no-tags origin 4faa8c899c069a98f8a0c3f804ec1a50dc2bae64 \
 && git checkout -q -b main 4faa8c899c069a98f8a0c3f804ec1a50dc2bae64 \
 && git remote remove origin \
 && rm -rf .git/logs && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && test "$(git rev-parse HEAD)" = 4faa8c899c069a98f8a0c3f804ec1a50dc2bae64 \
 && test -z "$(git remote)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)" \
 && echo '7a7de715fb1972bb16677ede7ac7a5b170a55fe05d9525e0f3d77c6b268440b0  package-lock.json' | sha256sum -c - \
 && npm ci --ignore-scripts --include=optional --no-audit --no-fund \
 && npm cache clean --force \
 && mkdir -p /opt/mcp-toolchain /opt/mcp-baseline \
 && mv node_modules /opt/mcp-toolchain/node_modules \
 && ln -s /opt/mcp-toolchain/node_modules node_modules \
 && printf "node_modules\n" >> .git/info/exclude \
 && cp -a src test package.json package-lock.json tsconfig*.json vitest.config.ts vitest.setup.ts /opt/mcp-baseline/ \
 && ln -s /opt/mcp-toolchain/node_modules /opt/mcp-baseline/node_modules \
 && chown -R node:node /workspace/mcp \
 && chmod -R go-w /opt/mcp-toolchain /opt/mcp-baseline
RUN --network=none su node -s /bin/bash -c 'npm run build' \
 && install -d -o node -g node /tmp/mcp-baseline-run /opt/mcp-toolchain/node_modules/.vite-temp /opt/mcp-toolchain/node_modules/.vite \
 && su node -s /bin/bash -c 'node /opt/mcp-toolchain/node_modules/vitest/vitest.mjs run test/client/streamableHttp.test.ts test/client/index.test.ts test/shared/protocol.test.ts --reporter=junit --outputFile=/tmp/mcp-baseline-run/upstream.xml > /tmp/mcp-baseline-run/upstream.log 2>&1' \
 && cp /tmp/mcp-baseline-run/upstream.* /opt/mcp-baseline/ \
 && python3 -c 'import xml.etree.ElementTree as E; r=E.parse("/opt/mcp-baseline/upstream.xml").getroot(); c=r.findall(".//testcase"); assert len(c)==238 and all(x.find("failure") is None and x.find("error") is None and x.find("skipped") is None for x in c)' \
 && rm -rf /tmp/mcp-baseline-run \
 && test -z "$(su node -c 'git status --porcelain --untracked-files=no')"
LABEL ai.infra.bench.base-commit="4faa8c899c069a98f8a0c3f804ec1a50dc2bae64" \
      ai.infra.bench.dependency-cutoff="2026-02-24T21:53:52Z" \
      ai.infra.bench.project="modelcontextprotocol/typescript-sdk"
