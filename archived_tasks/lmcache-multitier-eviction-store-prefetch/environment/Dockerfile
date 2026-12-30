# syntax=docker/dockerfile:1

ARG TARGET_BASE_SHA=7296a2692f911b12722648ee504164ffcac5e8ec
ARG TARGET_DEPENDENCY_CUTOFF=2026-12-03T04:15:08Z
ARG TARGET_GIT_URL=https://github.com/LMCache/LMCache.git

######################### PINNED NON-SHALLOW SOURCE #########################
FROM alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc AS source
ARG TARGET_BASE_SHA
ARG TARGET_GIT_URL
RUN test -n "$TARGET_BASE_SHA" \
 && apk add --no-cache ca-certificates git \
 && mkdir -p /src/repo \
 && git -C /src/repo init -q \
 && git -C /src/repo config core.logAllRefUpdates false \
 && git -C /src/repo remote add origin "$TARGET_GIT_URL" \
 && git -C /src/repo fetch --no-tags origin "$TARGET_BASE_SHA" \
 && git -C /src/repo checkout -q -b main "$TARGET_BASE_SHA" \
 && test "$(git -C /src/repo rev-parse HEAD)" = "$TARGET_BASE_SHA" \
 && git -C /src/repo remote remove origin \
 && rm -rf /src/repo/.git/logs \
 && rm -f /src/repo/.git/FETCH_HEAD /src/repo/.git/ORIG_HEAD \
 && test "$(git -C /src/repo branch --show-current)" = main \
 && test "$(git -C /src/repo rev-list --all --count)" -gt 1 \
 && test ! -e /src/repo/.git/shallow \
 && test -z "$(git -C /src/repo remote)" \
 && test -z "$(git -C /src/repo for-each-ref --format='%(refname)' refs/remotes refs/tags)" \
 && test ! -e /src/repo/.git/logs \
 && test ! -e /src/repo/.git/FETCH_HEAD \
 && test ! -e /src/repo/.git/ORIG_HEAD \
 && fsck_out="$(git -C /src/repo fsck --full --no-reflogs --unreachable --no-progress 2>&1)" \
 && test -z "$fsck_out" \
 && test -z "$(git -C /src/repo status --porcelain)"

######################### NON-ROOT PYTHON ENVIRONMENT #########################
FROM python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=500

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates curl g++-12 git libgomp1 procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.1

# Exact task dependency lock (sha256:36b30f326645a0ae73b4028a97e1472eca4118f9bedb56c21db091b213fb2316) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.1 for LMCache/LMCache (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-12-03T04:15:08Z were excluded during resolution.
blake3==1.0.11
    # via -r environment/lock/extras.in
cachetools==8.0.5
    # via -r environment/lock/extras.in
cffi==2.1.1
    # via cryptography
cryptography==51.0.0
    # via -r environment/lock/extras.in
filelock==4.3.2
    # via torch
fsspec==2026.9.0
    # via torch
grpcio==1.86.0
    # via
    #   -r environment/lock/extras.in
    #   grpcio-tools
grpcio-tools==1.81.2
    # via -r environment/lock/extras.in
iniconfig==2.3.1
    # via pytest
jinja2==3.1.6
    # via torch
llvmlite==0.50.0
    # via numba
markupsafe==3.0.4
    # via jinja2
mpmath==1.3.0
    # via sympy
msgspec==0.23.0
    # via -r environment/lock/extras.in
networkx==3.7
    # via torch
numba==0.68.1
    # via -r environment/lock/extras.in
numpy==2.2.6
    # via
    #   -r environment/lock/extras.in
    #   numba
opentelemetry-api==1.45.3
    # via
    #   -r environment/lock/extras.in
    #   opentelemetry-sdk
    #   opentelemetry-semantic-conventions
opentelemetry-sdk==1.45.3
    # via -r environment/lock/extras.in
opentelemetry-semantic-conventions==0.66b3
    # via opentelemetry-sdk
packaging==26.4
    # via pytest
pluggy==1.7.0
    # via pytest
prometheus-client==0.24.1
    # via -r environment/lock/extras.in
protobuf==6.33.6
    # via
    #   -r environment/lock/extras.in
    #   grpcio-tools
psutil==7.2.2
    # via -r environment/lock/extras.in
py-cpuinfo==9.0.0
    # via -r environment/lock/extras.in
pycparser==3.12
    # via cffi
pygments==2.21.0
    # via pytest
pytest==9.2.0
    # via
    #   -r environment/lock/extras.in
    #   pytest-asyncio
    #   pytest-mock
pytest-asyncio==1.5.0
    # via -r environment/lock/extras.in
pytest-mock==3.17.0
    # via -r environment/lock/extras.in
pyyaml==6.0.4
    # via -r environment/lock/extras.in
pyzmq==27.3.0
    # via -r environment/lock/extras.in
setuptools==80.10.2
    # via
    #   -r environment/lock/extras.in
    #   grpcio-tools
    #   torch
sortedcontainers==2.4.0
    # via -r environment/lock/extras.in
sympy==1.14.0
    # via torch
torch==2.10.0+cpu
    # via -r environment/lock/extras.in
typing-extensions==4.16.0
    # via
    #   grpcio
    #   opentelemetry-api
    #   opentelemetry-sdk
    #   opentelemetry-semantic-conventions
    #   pytest-asyncio
    #   torch
xxhash==4.1.0
    # via -r environment/lock/extras.in
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cpu -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

COPY --from=source /src/repo/ /workspace/LMCache/
WORKDIR /workspace/LMCache

# Build CPU native extension (Bitmap/fold/unfold/TTLLock) and gRPC schema bindings from locked deps.
# Restore tracked .pyi type stubs after protoc generation so the git worktree stays clean.
RUN g++-12 -std=c++20 -O1 -fPIC -shared -pthread $(python3-config --includes) \
      -I/usr/local/lib/python3.12/site-packages/torch/include -Icsrc -Icsrc/lmcache_native \
      csrc/lmcache_native/*.cpp -o lmcache/lmcache_native$(python3-config --extension-suffix) \
 && python3 lmcache/v1/transport/grpc/_proto_gen/_generate.py \
 && git checkout -- . \
 && test -z "$(git status --porcelain)"

# Preserve pristine root-only baseline snapshot for trusted verifier diff and Mode A baseline execution.
RUN install -d -o root -g root -m 700 /opt/lmcache-orig \
 && cp -a /workspace/LMCache/lmcache /opt/lmcache-orig/lmcache \
 && chown -R root:root /opt/lmcache-orig

# Lock down system site-packages as root-owned non-writable and hand only workdir to the non-root agent.
RUN test -z "$(find /usr/local/lib/python3.12/site-packages \( ! -user root -o ! -type l -perm /022 \) -print -quit)" \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/LMCache

ENV PYTHONPATH=/workspace/LMCache \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1

LABEL ai.infra.bench.environment-template=python-harbor-nonroot \
      ai.infra.bench.repository=LMCache/LMCache \
      ai.infra.bench.base-commit=7296a2692f911b12722648ee504164ffcac5e8ec \
      ai.infra.bench.dependency-cutoff=2026-12-03T04:15:08Z \
      ai.infra.bench.requirements-sha256=36b30f326645a0ae73b4028a97e1472eca4118f9bedb56c21db091b213fb2316

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
