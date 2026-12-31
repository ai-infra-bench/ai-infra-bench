# syntax=docker/dockerfile:1
# Pinned non-root, non-shallow GPU environment for sglang-hicache-coalesced-writeback-staging.

ARG TARGET_BASE_SHA=939df85062d5d235fb7cfbaa410ecea462f394a9
ARG TARGET_DEPENDENCY_CUTOFF=2026-12-03T08:22:24Z
ARG TARGET_GIT_URL=https://github.com/sgl-project/sglang.git

######################### PINNED NON-SHALLOW SOURCE #########################
FROM alpine/git:2.49.1@sha256:c0280cf9572316299b08544065d3bf35db65043d5e3963982ec50647d2746e26 AS source
ARG TARGET_BASE_SHA
ARG TARGET_GIT_URL
RUN test -n "$TARGET_BASE_SHA" \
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

######################### NON-ROOT PYTHON GPU ENVIRONMENT #########################
FROM python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=500

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates curl g++ git procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.10

# Exact task dependency lock (sha256:caea2efed4aa1b36a833390034b7d7bdc08d1f952cffa719139910241d3bdaf3) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.10 for sgl-project/sglang (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-12-03T08:22:24Z were excluded during resolution.
aiohappyeyeballs==2.7.1
    # via aiohttp
aiohttp==3.14.5
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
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
    #   httpx2
    #   openai
    #   starlette
    #   watchfiles
apache-tvm-ffi==0.1.11
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   xgrammar
attrs==26.1.0
    # via
    #   aiohttp
    #   jsonschema
    #   referencing
blake3==1.0.11
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
certifi==2026.11.20
    # via requests
cffi==2.1.1
    # via cryptography
charset-normalizer==3.5.3
    # via requests
click==8.5.1
    # via
    #   huggingface-hub
    #   uvicorn
cloudpickle==3.1.3
    # via outlines
compressed-tensors==0.20.1
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
cryptography==51.0.0
    # via modelscope-hub
cuda-bindings==13.5.0
    # via torch
cuda-pathfinder==1.9.1
    # via cuda-bindings
cuda-toolkit==13.0.3.0
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   torch
dill==0.4.1
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
diskcache==5.6.3
    # via outlines
distro==1.9.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
easydict==1.15
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
einops==0.8.2
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
fastapi==0.165.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
filelock==4.3.2
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   huggingface-hub
    #   modelscope
    #   modelscope-hub
    #   torch
frozenlist==1.8.0
    # via
    #   aiohttp
    #   aiosignal
fsspec==2026.9.0
    # via
    #   huggingface-hub
    #   torch
genson==1.4.0
    # via outlines
gguf==0.19.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
h11==0.16.0
    # via
    #   httpcore2
    #   uvicorn
hf-xet==1.8.0
    # via huggingface-hub
httpcore2==2.17.0
    # via httpx2
httpx2==2.17.0
    # via
    #   huggingface-hub
    #   openai
huggingface-hub==2.5.0
    # via
    #   timm
    #   tokenizers
    #   transformers
idna==3.20
    # via
    #   anyio
    #   httpx2
    #   requests
    #   yarl
iniconfig==2.3.1
    # via pytest
interegular==0.3.3
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
jinja2==3.1.6
    # via
    #   outlines
    #   torch
jiter==0.19.0
    # via openai
jsonschema==4.26.0
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   outlines
jsonschema-specifications==2025.9.1
    # via jsonschema
loguru==0.8.0
    # via compressed-tensors
markdown-it-py==4.3.0
    # via rich
markupsafe==3.0.4
    # via jinja2
mdurl==0.1.2
    # via markdown-it-py
modelscope==1.40.3
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
modelscope-hub==0.7.2
    # via modelscope
mpmath==1.3.0
    # via sympy
msgspec==0.23.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
multidict==7.2.1
    # via
    #   aiohttp
    #   yarl
networkx==3.7
    # via torch
ninja==1.13.2
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
numpy==2.5.5
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   gguf
    #   scipy
    #   torchvision
    #   transformers
    #   xgrammar
nvidia-cublas==13.1.1.3
    # via
    #   cuda-toolkit
    #   nvidia-cudnn-cu13
    #   nvidia-cusolver
nvidia-cuda-cccl==13.0.85
    # via cuda-toolkit
nvidia-cuda-crt==13.0.88
    # via
    #   cuda-toolkit
    #   nvidia-cuda-nvcc
nvidia-cuda-cupti==13.0.85
    # via cuda-toolkit
nvidia-cuda-nvcc==13.0.88
    # via cuda-toolkit
nvidia-cuda-nvrtc==13.0.88
    # via
    #   cuda-toolkit
    #   nvidia-cublas
nvidia-cuda-runtime==13.0.96
    # via
    #   cuda-toolkit
    #   nvidia-cuda-nvcc
nvidia-cudnn-cu13==9.24.0.43
    # via torch
nvidia-cufft==12.0.0.61
    # via cuda-toolkit
nvidia-cufile==1.15.1.6
    # via cuda-toolkit
nvidia-curand==10.4.0.35
    # via cuda-toolkit
nvidia-cusolver==12.0.4.66
    # via cuda-toolkit
nvidia-cusparse==12.6.3.3
    # via
    #   cuda-toolkit
    #   nvidia-cusolver
nvidia-cusparselt-cu13==0.8.1
    # via torch
nvidia-ml-py==13.615.71
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
nvidia-nccl-cu13==2.30.7
    # via torch
nvidia-nvjitlink==13.5.37
    # via
    #   cuda-toolkit
    #   nvidia-cufft
    #   nvidia-cusolver
    #   nvidia-cusparse
nvidia-nvshmem-cu13==3.4.5
    # via torch
nvidia-nvtx==13.0.85
    # via cuda-toolkit
nvidia-nvvm==13.0.88
    # via
    #   cuda-toolkit
    #   nvidia-cuda-nvcc
openai==3.63.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
opentelemetry-api==1.45.3
    # via fastapi
orjson==3.13.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
outlines==1.3.3
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
outlines-core==0.2.14
    # via outlines
packaging==26.4
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   huggingface-hub
    #   modelscope
    #   pytest
    #   transformers
partial-json-parser==0.2.1.1.post7
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
pillow==12.3.0
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   outlines
    #   torchvision
pluggy==1.7.0
    # via pytest
prometheus-client==0.26.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
propcache==0.5.4
    # via
    #   aiohttp
    #   yarl
protobuf==7.36.2
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
psutil==7.2.2
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   compressed-tensors
pybase64==1.5.2
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
pycparser==3.12
    # via cffi
pydantic==2.14.4
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   compressed-tensors
    #   fastapi
    #   openai
    #   outlines
    #   typer
    #   xgrammar
pydantic-core==2.50.5
    # via pydantic
pygments==2.21.0
    # via
    #   pytest
    #   rich
pytest==9.2.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
python-multipart==0.0.34
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
pyyaml==6.0.4
    # via
    #   gguf
    #   huggingface-hub
    #   timm
    #   transformers
pyzmq==27.3.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
referencing==0.37.0
    # via
    #   jsonschema
    #   jsonschema-specifications
regex==2026.12.2
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   tiktoken
    #   transformers
requests==2.34.2
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   gguf
    #   modelscope
    #   modelscope-hub
    #   tiktoken
rich==15.0.0
    # via typer
rpds-py==2026.9.1
    # via
    #   jsonschema
    #   referencing
safetensors==0.8.0
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   timm
    #   transformers
scipy==1.18.1
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
sentencepiece==0.2.3
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
setproctitle==1.3.8
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
setuptools==84.2.1
    # via
    #   modelscope
    #   torch
sglang-kernel==0.4.11
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
shellingham==1.5.4
    # via typer
sniffio==1.3.1
    # via openai
starlette==1.10.0
    # via fastapi
sympy==1.14.0
    # via torch
tiktoken==0.14.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
timm==1.0.25
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
tokenizers==0.23.3
    # via transformers
torch==2.14.1+cu130
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   compressed-tensors
    #   sglang-kernel
    #   timm
    #   torchvision
    #   xgrammar
torch-memory-saver==0.0.10
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
torchvision==0.29.1+cu130
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   timm
tqdm==4.70.1
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   gguf
    #   huggingface-hub
    #   modelscope
    #   modelscope-hub
    #   transformers
transformers==5.19.0
    # via
    #   -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
    #   compressed-tensors
    #   xgrammar
triton==3.8.0
    # via
    #   torch
    #   xgrammar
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
    #   apache-tvm-ffi
    #   fastapi
    #   httpx2
    #   huggingface-hub
    #   openai
    #   opentelemetry-api
    #   outlines
    #   pydantic
    #   pydantic-core
    #   referencing
    #   starlette
    #   torch
    #   typing-inspection
    #   xgrammar
typing-inspection==0.4.5
    # via
    #   fastapi
    #   pydantic
urllib3==2.8.0
    # via
    #   modelscope
    #   modelscope-hub
    #   requests
uvicorn==0.55.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
uvloop==0.23.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
watchfiles==1.3.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
xgrammar==0.2.9
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
xxhash==4.1.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
yarl==1.25.1
    # via aiohttp
zstandard==0.25.0
    # via -r tasks/sglang-hicache-coalesced-writeback-staging/environment/lock/extras.in
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cu130 -r /tmp/python-requirements.lock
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
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1

LABEL ai.infra.bench.environment-template=python-harbor-nonroot \
      ai.infra.bench.repository=sgl-project/sglang \
      ai.infra.bench.base-commit=939df85062d5d235fb7cfbaa410ecea462f394a9 \
      ai.infra.bench.dependency-cutoff=2026-12-03T08:22:24Z \
      ai.infra.bench.requirements-sha256=caea2efed4aa1b36a833390034b7d7bdc08d1f952cffa719139910241d3bdaf3

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
