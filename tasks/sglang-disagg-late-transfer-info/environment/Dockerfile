# syntax=docker/dockerfile:1
# Generated from templates/python-harbor-nonroot with PYTHONPATH=/workspace/sglang/python
# for SGLang's python/ package layout.

ARG TARGET_BASE_SHA=d5afc5d2477cb22fd7ed7d74a6df04c55c6c396e
ARG TARGET_DEPENDENCY_CUTOFF=2026-12-20T01:02:22Z
ARG TARGET_GIT_URL=https://github.com/sgl-project/sglang.git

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
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=500

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates curl git procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.10.9

# Exact task dependency lock (sha256:2db981c66b9332820bb48763293e616827173120cdc91c15e05160d77a0c95c1) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.10.9 for sgl-project/sglang (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-12-20T01:02:22Z were excluded during resolution.
aiohappyeyeballs==2.7.1
    # via aiohttp
aiohttp==3.14.5
    # via -r environment/lock/extras.in
aiosignal==1.4.0
    # via aiohttp
annotated-doc==0.0.7
    # via typer
annotated-types==0.8.0
    # via pydantic
anyio==4.16.0
    # via httpx2
apache-tvm-ffi==0.1.16
    # via -r environment/lock/extras.in
attrs==26.1.0
    # via aiohttp
certifi==2026.11.20
    # via requests
charset-normalizer==3.5.3
    # via requests
click==8.5.1
    # via huggingface-hub
compressed-tensors==0.21.0
    # via -r environment/lock/extras.in
einops==0.8.2
    # via -r environment/lock/extras.in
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
gguf==0.19.0
    # via -r environment/lock/extras.in
h11==0.16.0
    # via httpcore2
hf-xet==1.8.2
    # via huggingface-hub
httpcore2==2.18.1
    # via httpx2
httpx2==2.18.1
    # via huggingface-hub
huggingface-hub==2.8.0
    # via
    #   kernels
    #   tokenizers
    #   transformers
idna==3.22
    # via
    #   anyio
    #   httpx2
    #   requests
    #   yarl
iniconfig==2.3.1
    # via pytest
jinja2==3.1.6
    # via torch
kernels==0.19.3
    # via transformers
loguru==0.8.0
    # via compressed-tensors
markdown-it-py==4.4.0
    # via rich
markupsafe==3.0.4
    # via jinja2
mdurl==0.1.2
    # via markdown-it-py
meteorjson==3.13.0
    # via -r environment/lock/extras.in
mpmath==1.3.0
    # via sympy
msgspec==0.23.0
    # via -r environment/lock/extras.in
multidict==7.3.0
    # via
    #   aiohttp
    #   yarl
networkx==3.7
    # via torch
numpy==2.5.5
    # via
    #   -r environment/lock/extras.in
    #   gguf
    #   torchvision
    #   transformers
packaging==26.4
    # via
    #   huggingface-hub
    #   kernels
    #   pytest
    #   transformers
pillow==13.0.0
    # via
    #   -r environment/lock/extras.in
    #   torchvision
pluggy==1.7.0
    # via pytest
prometheus-client==0.27.0
    # via -r environment/lock/extras.in
propcache==0.5.4
    # via
    #   aiohttp
    #   yarl
psutil==7.2.2
    # via
    #   -r environment/lock/extras.in
    #   compressed-tensors
pybase64==1.5.3
    # via -r environment/lock/extras.in
pydantic==2.14.4
    # via
    #   -r environment/lock/extras.in
    #   compressed-tensors
    #   typer
pydantic-core==2.50.5
    # via pydantic
pygments==2.21.0
    # via
    #   pytest
    #   rich
pytest==9.2.0
    # via -r environment/lock/extras.in
pyyaml==6.0.5
    # via
    #   gguf
    #   huggingface-hub
    #   kernels
    #   transformers
pyzmq==27.3.0
    # via -r environment/lock/extras.in
regex==2026.12.19
    # via transformers
requests==2.34.2
    # via
    #   -r environment/lock/extras.in
    #   gguf
rich==15.0.0
    # via typer
safetensors==0.8.0
    # via transformers
sentencepiece==0.2.3
    # via -r environment/lock/extras.in
setuptools==84.2.1
    # via torch
shellingham==1.5.4
    # via typer
sympy==1.14.0
    # via torch
tokenizers==0.23.3
    # via transformers
tomlkit==0.15.3
    # via kernels
torch==2.16.0+cpu
    # via
    #   -r environment/lock/extras.in
    #   compressed-tensors
    #   torchvision
torchvision==0.29.2+cpu
    # via -r environment/lock/extras.in
tqdm==4.70.2
    # via
    #   -r environment/lock/extras.in
    #   gguf
    #   huggingface-hub
    #   transformers
transformers==5.27.1
    # via
    #   -r environment/lock/extras.in
    #   compressed-tensors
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
    #   apache-tvm-ffi
    #   httpx2
    #   huggingface-hub
    #   pydantic
    #   pydantic-core
    #   torch
    #   typing-inspection
typing-inspection==0.4.5
    # via pydantic
urllib3==2.8.1
    # via requests
yarl==1.25.1
    # via aiohttp
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cpu -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

COPY --from=source /src/repo/ /workspace/sglang/
WORKDIR /workspace/sglang

# Lock down system site-packages as root-owned non-writable and hand only workdir to the non-root agent.
RUN chown -R root:root /usr/local/lib/python3.12/site-packages \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/sglang

ENV PYTHONPATH=/workspace/sglang/python \
    HF_HUB_OFFLINE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TRANSFORMERS_OFFLINE=1

LABEL ai.infra.bench.environment-template=python-harbor-nonroot \
      ai.infra.bench.repository=sgl-project/sglang \
      ai.infra.bench.base-commit=d5afc5d2477cb22fd7ed7d74a6df04c55c6c396e \
      ai.infra.bench.dependency-cutoff=2026-12-20T01:02:22Z \
      ai.infra.bench.requirements-sha256=2db981c66b9332820bb48763293e616827173120cdc91c15e05160d77a0c95c1

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
