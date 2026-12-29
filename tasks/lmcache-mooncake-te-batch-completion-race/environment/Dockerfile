# syntax=docker/dockerfile:1
# Adapted from python-harbor-nonroot to compile the Base native CPU primitives.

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
      bash ca-certificates curl git libgomp1 procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.1

# Exact task dependency lock (sha256:1900c46a6a0fcc0cf29a06b7e3a0de7fafbe6a875f8255579a8c5cebcf723da4) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.1 for LMCache/LMCache (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-12-03T04:15:08Z were excluded during resolution.
# Generated with uv 0.13.1 for LMCache/LMCache (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-12-03T04:15:08Z were excluded during resolution.
aiofile==3.12.3
    # via -r environment/lock/extras.in
aiofiles==25.1.0
    # via -r environment/lock/extras.in
aiohappyeyeballs==2.7.1
    # via aiohttp
aiohttp==3.14.5
    # via -r environment/lock/extras.in
aiosignal==1.4.0
    # via aiohttp
annotated-doc==0.0.7
    # via
    #   fastapi
    #   typer
annotated-types==0.8.0
    # via pydantic
anyio==4.16.0
    # via
    #   fastapi
    #   httpx
    #   httpx2
    #   starlette
attrs==26.1.0
    # via aiohttp
awscrt==0.38.2
    # via -r environment/lock/extras.in
blake3==1.0.11
    # via -r environment/lock/extras.in
cachetools==8.0.5
    # via -r environment/lock/extras.in
caio==0.12.10
    # via aiofile
certifi==2026.11.20
    # via
    #   httpcore
    #   httpx
    #   requests
cffi==2.1.1
    # via cryptography
charset-normalizer==3.5.3
    # via requests
click==8.5.1
    # via
    #   huggingface-hub
    #   uvicorn
cryptography==51.0.0
    # via
    #   -r environment/lock/extras.in
    #   google-auth
fastapi==0.165.0
    # via -r environment/lock/extras.in
filelock==4.3.2
    # via
    #   huggingface-hub
    #   torch
frozenlist==1.8.0
    # via
    #   aiohttp
    #   aiosignal
fsspec==2026.9.0
    # via
    #   huggingface-hub
    #   torch
google-api-core==2.45.0
    # via
    #   google-cloud-bigtable
    #   google-cloud-core
    #   google-cloud-monitoring
google-auth==2.63.2
    # via
    #   google-api-core
    #   google-cloud-bigtable
    #   google-cloud-core
    #   google-cloud-monitoring
google-cloud-bigtable==2.50.2
    # via -r environment/lock/extras.in
google-cloud-core==2.8.0
    # via google-cloud-bigtable
google-cloud-monitoring==2.32.0
    # via google-cloud-bigtable
google-crc32c==1.9.0
    # via google-cloud-bigtable
googleapis-common-protos==1.76.0
    # via
    #   google-api-core
    #   grpc-google-iam-v1
    #   grpcio-status
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
grpc-google-iam-v1==0.14.6
    # via google-cloud-bigtable
grpcio==1.86.0
    # via
    #   -r environment/lock/extras.in
    #   google-api-core
    #   google-cloud-bigtable
    #   google-cloud-monitoring
    #   googleapis-common-protos
    #   grpc-google-iam-v1
    #   grpcio-observability
    #   grpcio-status
    #   opentelemetry-exporter-otlp-proto-grpc
grpcio-observability==1.86.0
    # via -r environment/lock/extras.in
grpcio-status==1.86.0
    # via google-api-core
h11==0.16.0
    # via
    #   httpcore
    #   httpcore2
    #   uvicorn
hf-xet==1.8.0
    # via huggingface-hub
httpcore==1.0.9
    # via httpx
httpcore2==2.17.0
    # via httpx2
httptools==0.9.0
    # via -r environment/lock/extras.in
httpx==0.29.0
    # via -r environment/lock/extras.in
httpx2==2.17.0
    # via huggingface-hub
huggingface-hub==2.5.0
    # via
    #   kernels
    #   tokenizers
    #   transformers
idna==3.20
    # via
    #   anyio
    #   httpx
    #   httpx2
    #   requests
    #   yarl
iniconfig==2.3.1
    # via pytest
jinja2==3.1.6
    # via torch
kernels==0.19.1
    # via transformers
llvmlite==0.50.0
    # via numba
markdown-it-py==4.3.0
    # via rich
markupsafe==3.0.4
    # via jinja2
mdurl==0.1.2
    # via markdown-it-py
mpmath==1.3.0
    # via sympy
msgspec==0.23.0
    # via -r environment/lock/extras.in
multidict==7.2.1
    # via
    #   aiohttp
    #   yarl
networkx==3.7
    # via torch
numba==0.68.1
    # via -r environment/lock/extras.in
numpy==2.2.6
    # via
    #   -r environment/lock/extras.in
    #   numba
    #   transformers
nvtx==0.2.17
    # via -r environment/lock/extras.in
opentelemetry-api==1.45.3
    # via
    #   -r environment/lock/extras.in
    #   fastapi
    #   google-api-core
    #   google-cloud-bigtable
    #   grpcio-observability
    #   opentelemetry-exporter-http-transport
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
    #   opentelemetry-exporter-prometheus
    #   opentelemetry-sdk
    #   opentelemetry-semantic-conventions
opentelemetry-exporter-http-transport==0.66b3
    # via opentelemetry-exporter-otlp-proto-http
opentelemetry-exporter-otlp==1.45.3
    # via -r environment/lock/extras.in
opentelemetry-exporter-otlp-common==0.66b3
    # via
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
opentelemetry-exporter-otlp-proto-common==1.45.3
    # via
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
opentelemetry-exporter-otlp-proto-grpc==1.45.3
    # via opentelemetry-exporter-otlp
opentelemetry-exporter-otlp-proto-http==1.45.3
    # via opentelemetry-exporter-otlp
opentelemetry-exporter-prometheus==0.66b3
    # via -r environment/lock/extras.in
opentelemetry-proto==1.45.3
    # via
    #   opentelemetry-exporter-otlp-proto-common
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
opentelemetry-sdk==1.45.3
    # via
    #   -r environment/lock/extras.in
    #   google-cloud-bigtable
    #   opentelemetry-exporter-otlp-common
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
    #   opentelemetry-exporter-prometheus
opentelemetry-semantic-conventions==0.66b3
    # via opentelemetry-sdk
packaging==26.4
    # via
    #   huggingface-hub
    #   kernels
    #   pytest
    #   transformers
pluggy==1.7.0
    # via pytest
prometheus-client==0.24.1
    # via
    #   -r environment/lock/extras.in
    #   opentelemetry-exporter-prometheus
propcache==0.5.4
    # via
    #   aiohttp
    #   yarl
proto-plus==1.29.0
    # via
    #   google-api-core
    #   google-cloud-bigtable
    #   google-cloud-monitoring
protobuf==6.33.6
    # via
    #   -r environment/lock/extras.in
    #   google-api-core
    #   google-cloud-bigtable
    #   google-cloud-monitoring
    #   googleapis-common-protos
    #   grpc-google-iam-v1
    #   grpcio-status
    #   opentelemetry-proto
    #   proto-plus
psutil==7.2.2
    # via -r environment/lock/extras.in
py-cpuinfo==9.0.0
    # via -r environment/lock/extras.in
pyasn1==0.6.5
    # via pyasn1-modules
pyasn1-modules==0.4.2
    # via google-auth
pycparser==3.12
    # via cffi
pydantic==2.14.4
    # via
    #   fastapi
    #   typer
pydantic-core==2.50.5
    # via pydantic
pygments==2.21.0
    # via
    #   pytest
    #   rich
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
    # via
    #   -r environment/lock/extras.in
    #   huggingface-hub
    #   kernels
    #   transformers
pyzmq==27.3.0
    # via -r environment/lock/extras.in
redis==8.2.0
    # via -r environment/lock/extras.in
regex==2026.12.2
    # via transformers
requests==2.34.2
    # via
    #   google-api-core
    #   opentelemetry-exporter-http-transport
    #   opentelemetry-exporter-otlp-proto-http
rich==15.0.0
    # via typer
safetensors==0.8.0
    # via
    #   -r environment/lock/extras.in
    #   transformers
setuptools==80.10.2
    # via
    #   -r environment/lock/extras.in
    #   torch
shellingham==1.5.4
    # via typer
sortedcontainers==2.4.0
    # via -r environment/lock/extras.in
starlette==1.10.0
    # via fastapi
sympy==1.14.0
    # via torch
tokenizers==0.23.3
    # via transformers
tomlkit==0.15.3
    # via kernels
torch==2.10.0+cpu
    # via -r environment/lock/extras.in
tqdm==4.70.1
    # via
    #   huggingface-hub
    #   transformers
transformers==5.25.1
    # via -r environment/lock/extras.in
truststore==0.10.5
    # via
    #   httpcore2
    #   httpx2
typer==0.29.3
    # via transformers
typing-extensions==4.16.0
    # via
    #   aiohttp
    #   aiosignal
    #   anyio
    #   fastapi
    #   grpcio
    #   httpx2
    #   huggingface-hub
    #   opentelemetry-api
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
    #   opentelemetry-sdk
    #   opentelemetry-semantic-conventions
    #   pydantic
    #   pydantic-core
    #   pytest-asyncio
    #   starlette
    #   torch
    #   typing-inspection
typing-inspection==0.4.5
    # via
    #   fastapi
    #   pydantic
urllib3==2.8.0
    # via requests
uvicorn==0.55.0
    # via -r environment/lock/extras.in
xxhash==4.1.0
    # via -r environment/lock/extras.in
yarl==1.25.1
    # via aiohttp
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cpu -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

COPY --from=source /src/repo/ /workspace/LMCache/
WORKDIR /workspace/LMCache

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
      ai.infra.bench.requirements-sha256=1900c46a6a0fcc0cf29a06b7e3a0de7fafbe6a875f8255579a8c5cebcf723da4

# Build just the CPU primitives used by MP, including real TTL locks and bitmaps.
RUN apt-get update && apt-get install -y --no-install-recommends g++-12 && rm -rf /var/lib/apt/lists/* \
 && g++-12 -std=c++20 -O1 -fPIC -shared -pthread $(python3-config --includes) \
      -I/usr/local/lib/python3.12/site-packages/torch/include -Icsrc -Icsrc/lmcache_native \
      csrc/lmcache_native/*.cpp -o lmcache/lmcache_native$(python3-config --extension-suffix) \
 && chown agent:agent lmcache/lmcache_native*.so
# Generate the pinned schema bindings normally produced by setup.py.
RUN uv pip install --system --no-cache --no-deps grpcio-tools==1.78.0 \
 && python lmcache/v1/transport/grpc/_proto_gen/_generate.py \
 && chown -R agent:agent lmcache/v1/transport/grpc/_proto_gen lmcache/v1/memory_orchestrator/_proto_gen
USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
