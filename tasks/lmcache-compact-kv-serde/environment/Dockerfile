# syntax=docker/dockerfile:1
# Starts from the output of templates/python-harbor-nonroot/generate.py for this task (python-template.json, same lock)
# and adds the model, the public bench files and a root-owned copy of the original tree with its native extension.

ARG TARGET_BASE_SHA=04f6f001c16428108db2de019562a505cfa61904
ARG TARGET_DEPENDENCY_CUTOFF=2026-12-24T11:13:20Z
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

######################### MODEL (pinned revision and SHA-256) #########################
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af AS model
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
RUN <<'MODEL_EOF'
set -eu
rev=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
mkdir -p /out/model
while read -r sha name; do
    curl -fsSL --retry 5 --retry-delay 5 -o "/out/model/$name" "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/$rev/$name"
    echo "$sha  /out/model/$name" | sha256sum -c -
done <<'FILES'
98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670 config.json
e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6 generation_config.json
832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e LICENSE
599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3 merges.txt
dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee model.safetensors
5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583 tokenizer_config.json
c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539 tokenizer.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 vocab.json
FILES
MODEL_EOF

######################### NON-ROOT PYTHON ENVIRONMENT #########################
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=500

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash build-essential ca-certificates curl git procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.10

# Exact task dependency lock (sha256:3b2096aa704226538f37a994d8b1162bb72758bbaed8149c5341036bb9c317a7) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.10 for LMCache/LMCache (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-12-24T11:13:20Z were excluded during resolution.
aiofile==3.14.0
    # via -r requirements/common.txt
aiofiles==25.1.0
    # via -r requirements/common.txt
aiohappyeyeballs==2.7.1
    # via aiohttp
aiohttp==3.14.5
    # via -r requirements/common.txt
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
awscrt==0.38.3
    # via -r requirements/common.txt
blake3==1.0.12
    # via -r requirements/common.txt
cachetools==8.0.5
    # via -r requirements/common.txt
caio==1.0.0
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
cryptography==51.0.1
    # via
    #   -r requirements/common.txt
    #   google-auth
cufile-python==0.2.0
    # via -r requirements/common.txt
fastapi==0.168.4
    # via -r requirements/common.txt
filelock==4.7.0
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
google-api-core==2.46.2
    # via
    #   -r requirements/common.txt
    #   google-cloud-bigtable
    #   google-cloud-core
    #   google-cloud-monitoring
google-auth==2.63.7
    # via
    #   google-api-core
    #   google-cloud-bigtable
    #   google-cloud-core
    #   google-cloud-monitoring
google-cloud-bigtable==2.52.0
    # via -r requirements/common.txt
google-cloud-core==2.9.2
    # via google-cloud-bigtable
google-cloud-monitoring==2.32.0
    # via google-cloud-bigtable
google-crc32c==1.9.1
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
grpcio==1.78.0
    # via
    #   -r requirements/build.txt
    #   -r requirements/common.txt
    #   google-api-core
    #   google-cloud-bigtable
    #   google-cloud-monitoring
    #   googleapis-common-protos
    #   grpc-google-iam-v1
    #   grpcio-observability
    #   grpcio-status
    #   grpcio-tools
    #   opentelemetry-exporter-otlp-proto-grpc
grpcio-observability==1.78.0
    # via -r requirements/common.txt
grpcio-status==1.78.0
    # via google-api-core
grpcio-tools==1.78.0
    # via -r requirements/build.txt
h11==0.16.0
    # via
    #   httpcore
    #   httpcore2
    #   uvicorn
hf-xet==1.8.2
    # via huggingface-hub
httpcore==1.0.9
    # via httpx
httpcore2==2.18.2
    # via httpx2
httptools==0.9.0
    # via -r requirements/common.txt
httpx==0.29.0
    # via -r requirements/common.txt
httpx2==2.18.2
    # via huggingface-hub
huggingface-hub==2.8.0
    # via
    #   -r requirements/common.txt
    #   tokenizers
    #   transformers
idna==3.22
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
llvmlite==0.44.0
    # via numba
markdown-it-py==4.4.0
    # via rich
markupsafe==3.0.4
    # via jinja2
mdurl==0.1.2
    # via markdown-it-py
mpmath==1.3.0
    # via sympy
msgspec==0.23.0
    # via -r requirements/common.txt
multidict==7.3.0
    # via
    #   aiohttp
    #   yarl
networkx==3.7
    # via torch
ninja==1.13.2
    # via -r requirements/build.txt
numba==0.61.2
    # via
    #   -r environment/lock/extras.in
    #   -r requirements/common.txt
numpy==2.2.6
    # via
    #   -r requirements/common.txt
    #   numba
    #   transformers
nvtx==0.2.17
    # via -r requirements/common.txt
opentelemetry-api==1.46.2
    # via
    #   -r requirements/common.txt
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
opentelemetry-exporter-http-transport==0.67b2
    # via opentelemetry-exporter-otlp-proto-http
opentelemetry-exporter-otlp==1.46.2
    # via -r requirements/common.txt
opentelemetry-exporter-otlp-common==0.67b2
    # via
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
opentelemetry-exporter-otlp-proto-common==1.46.2
    # via
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
opentelemetry-exporter-otlp-proto-grpc==1.46.2
    # via opentelemetry-exporter-otlp
opentelemetry-exporter-otlp-proto-http==1.46.2
    # via opentelemetry-exporter-otlp
opentelemetry-exporter-prometheus==0.67b2
    # via -r requirements/common.txt
opentelemetry-proto==1.46.2
    # via
    #   opentelemetry-exporter-otlp-proto-common
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
opentelemetry-sdk==1.46.2
    # via
    #   -r requirements/common.txt
    #   google-cloud-bigtable
    #   opentelemetry-exporter-otlp-common
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
    #   opentelemetry-exporter-prometheus
opentelemetry-semantic-conventions==0.67b2
    # via opentelemetry-sdk
packaging==26.4
    # via
    #   -r requirements/build.txt
    #   huggingface-hub
    #   pytest
    #   setuptools-scm
    #   transformers
    #   vcs-versioning
    #   wheel
pluggy==1.7.0
    # via pytest
prometheus-client==0.24.1
    # via
    #   -r requirements/common.txt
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
    #   -r requirements/common.txt
    #   google-api-core
    #   google-cloud-bigtable
    #   google-cloud-monitoring
    #   googleapis-common-protos
    #   grpc-google-iam-v1
    #   grpcio-status
    #   grpcio-tools
    #   opentelemetry-proto
    #   proto-plus
psutil==7.2.2
    # via -r requirements/common.txt
py-cpuinfo==9.0.0
    # via -r requirements/common.txt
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
pygments==2.21.1
    # via
    #   pytest
    #   rich
pytest==9.2.0
    # via
    #   -r requirements/common.txt
    #   pytest-asyncio
pytest-asyncio==1.5.0
    # via -r environment/lock/extras.in
pyyaml==6.0.5
    # via
    #   -r requirements/common.txt
    #   huggingface-hub
    #   transformers
pyzmq==27.3.0
    # via -r requirements/common.txt
redis==8.2.1
    # via -r requirements/common.txt
regex==2026.12.23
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
    #   -r requirements/common.txt
    #   transformers
semantic-version==2.10.0
    # via setuptools-rust
setuptools==80.10.2
    # via
    #   -r requirements/build.txt
    #   -r requirements/common.txt
    #   grpcio-observability
    #   grpcio-tools
    #   setuptools-rust
    #   setuptools-scm
    #   torch
setuptools-rust==1.13.0
    # via -r requirements/build.txt
setuptools-scm==10.3.4
    # via
    #   -r requirements/build.txt
    #   -r requirements/common.txt
shellingham==1.5.4
    # via typer
sortedcontainers==2.4.0
    # via -r requirements/common.txt
starlette==1.11.2
    # via fastapi
sympy==1.14.0
    # via torch
tokenizers==0.23.3
    # via transformers
torch==2.9.1+cpu
    # via
    #   -r environment/lock/extras.in
    #   -r requirements/common.txt
tqdm==4.70.2
    # via
    #   huggingface-hub
    #   transformers
transformers==5.19.0
    # via
    #   -r environment/lock/extras.in
    #   -r requirements/common.txt
truststore==0.10.5
    # via
    #   httpcore2
    #   httpx2
typer==0.29.5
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
urllib3==2.8.1
    # via requests
uvicorn==0.58.0
    # via -r requirements/common.txt
vcs-versioning==2.6.0
    # via setuptools-scm
wheel==0.48.0
    # via -r requirements/build.txt
yarl==1.25.1
    # via aiohttp
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cpu -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

COPY --from=source /src/repo/ /workspace/lmcache/
WORKDIR /workspace/lmcache

# Hide upstream AI instruction files from the agent, build the editable package with its CPU native extension, keep a
# root-owned copy of the original tree (with the built extension) for the grader, and hand only the workdir to the agent.
RUN <<'BUILD_EOF'
set -eu
for p in AGENTS.md CLAUDE.md .agents .claude .cursor .gemini .github operator/AGENTS.md; do
    git ls-files -z -- "$p" | xargs -0 -r git update-index --skip-worktree --
    rm -rf -- "$p"
done
test -z "$(git status --porcelain)"
NO_GPU_EXT=1 pip install --no-cache-dir --no-build-isolation --no-deps -e .
rm -f /usr/local/lib/python3.12/site-packages/__editable__*lmcache* /usr/local/lib/python3.12/site-packages/*lmcache*.pth
ls lmcache/lmcache_native*.so
rm -rf build lmcache.egg-info
find . -name __pycache__ -prune -exec rm -rf {} +
test -z "$(git status --porcelain)"
mkdir -p /opt/lmcache-orig
tar -C /workspace/lmcache --exclude=./.git -cf - . | tar -x -C /opt/lmcache-orig
chown -R root:root /opt/lmcache-orig /usr/local/lib/python3.12/site-packages
chmod -R go-w,a+rX /opt/lmcache-orig
chmod -R go-w /usr/local/lib/python3.12/site-packages
useradd --create-home --uid 1000 --shell /bin/bash agent
chown -R agent:agent /workspace/lmcache
git config --system --add safe.directory /workspace/lmcache
BUILD_EOF

COPY --from=model /out/model/ /model/
COPY bench/ /bench/
RUN chown -R root:root /model /bench \
 && chmod 0755 /model /bench \
 && find /model /bench -type f -exec chmod 0644 {} + \
 && su agent -c 'cd /workspace/lmcache && git status --porcelain | wc -l' | grep -qx 0

ENV PYTHONPATH=/workspace/lmcache \
    NO_GPU_EXT=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

LABEL ai.infra.bench.environment-template=python-harbor-nonroot \
      ai.infra.bench.repository=LMCache/LMCache \
      ai.infra.bench.base-commit=04f6f001c16428108db2de019562a505cfa61904 \
      ai.infra.bench.dependency-cutoff=2026-12-24T11:13:20Z \
      ai.infra.bench.requirements-sha256=3b2096aa704226538f37a994d8b1162bb72758bbaed8149c5341036bb9c317a7

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
