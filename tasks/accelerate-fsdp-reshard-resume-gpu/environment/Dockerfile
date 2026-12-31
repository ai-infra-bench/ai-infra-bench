# syntax=docker/dockerfile:1
# Rendered by templates/python-harbor-nonroot/generate.py, then adjusted for Accelerate's src/ layout:
# PYTHONPATH points at /workspace/accelerate/src (no editable install, so no .pth hook in site-packages),
# and a root-owned, read-only copy of the base sources is kept at /opt/accelerate-base-src.
# CUDA 12.8 user-space libraries come from the locked nvidia-* wheels; the host provides the driver.

ARG TARGET_BASE_SHA=a89f2018e973034b395855ae1ce0e9e096869784
ARG TARGET_DEPENDENCY_CUTOFF=2026-01-09T15:49:27Z
ARG TARGET_GIT_URL=https://github.com/huggingface/accelerate.git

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
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=500

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates git procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.10

# Exact task dependency lock (sha256:6e3f6c4505fa1b6f3530c308a7e587389e48af189d553c7932edce72c6f9b9c4) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.10 for huggingface/accelerate (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-01-09T15:49:27Z were excluded during resolution.
anyio==4.12.1
    # via httpx
certifi==2026.1.4
    # via
    #   httpcore
    #   httpx
click==8.3.1
    # via typer-slim
filelock==3.20.2
    # via
    #   huggingface-hub
    #   torch
fsspec==2026.1.0
    # via
    #   huggingface-hub
    #   torch
h11==0.16.0
    # via httpcore
hf-xet==1.2.0
    # via huggingface-hub
httpcore==1.0.9
    # via httpx
httpx==0.28.1
    # via huggingface-hub
huggingface-hub==1.3.1
    # via -r environment/lock/requirements.in
idna==3.11
    # via
    #   anyio
    #   httpx
iniconfig==2.3.0
    # via pytest
jinja2==3.1.6
    # via torch
markupsafe==3.0.3
    # via jinja2
mpmath==1.3.0
    # via sympy
networkx==3.6.1
    # via torch
numpy==2.3.5
    # via -r environment/lock/requirements.in
nvidia-cublas-cu12==12.8.4.1
    # via
    #   nvidia-cudnn-cu12
    #   nvidia-cusolver-cu12
    #   torch
nvidia-cuda-cupti-cu12==12.8.90
    # via torch
nvidia-cuda-nvrtc-cu12==12.8.93
    # via torch
nvidia-cuda-runtime-cu12==12.8.90
    # via torch
nvidia-cudnn-cu12==9.10.2.21
    # via torch
nvidia-cufft-cu12==11.3.3.83
    # via torch
nvidia-cufile-cu12==1.13.1.3
    # via torch
nvidia-curand-cu12==10.3.9.90
    # via torch
nvidia-cusolver-cu12==11.7.3.90
    # via torch
nvidia-cusparse-cu12==12.5.8.93
    # via
    #   nvidia-cusolver-cu12
    #   torch
nvidia-cusparselt-cu12==0.7.1
    # via torch
nvidia-nccl-cu12==2.27.5
    # via torch
nvidia-nvjitlink-cu12==12.8.93
    # via
    #   nvidia-cufft-cu12
    #   nvidia-cusolver-cu12
    #   nvidia-cusparse-cu12
    #   torch
nvidia-nvshmem-cu12==3.3.20
    # via torch
nvidia-nvtx-cu12==12.8.90
    # via torch
packaging==25.0
    # via
    #   -r environment/lock/requirements.in
    #   huggingface-hub
    #   pytest
pluggy==1.6.0
    # via pytest
psutil==7.2.1
    # via -r environment/lock/requirements.in
pygments==2.19.2
    # via pytest
pytest==9.0.2
    # via -r environment/lock/requirements.in
pyyaml==6.0.3
    # via
    #   -r environment/lock/requirements.in
    #   huggingface-hub
safetensors==0.7.0
    # via -r environment/lock/requirements.in
setuptools==80.9.0
    # via torch
shellingham==1.5.4
    # via huggingface-hub
sympy==1.14.0
    # via torch
torch==2.9.0+cu128
    # via -r environment/lock/requirements.in
tqdm==4.67.1
    # via huggingface-hub
triton==3.5.0
    # via torch
typer-slim==0.21.1
    # via huggingface-hub
typing-extensions==4.15.0
    # via
    #   anyio
    #   huggingface-hub
    #   torch
    #   typer-slim
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cu128 -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

COPY --from=source /src/repo/ /workspace/accelerate/
WORKDIR /workspace/accelerate

# Lock down system site-packages as root-owned non-writable and hand only workdir to the non-root agent.
RUN chown -R root:root /usr/local/lib/python3.12/site-packages \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages \
 && cp -a /workspace/accelerate/src /opt/accelerate-base-src \
 && chown -R root:root /opt/accelerate-base-src \
 && chmod -R a-w,a+rX /opt/accelerate-base-src \
 && python -c "import sys; sys.path.insert(0, '/workspace/accelerate/src'); import accelerate, torch; print(accelerate.__version__, torch.__version__, torch.version.cuda)" \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/accelerate

ENV PYTHONPATH=/workspace/accelerate/src \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1

LABEL ai.infra.bench.environment-template=python-harbor-nonroot \
      ai.infra.bench.repository=huggingface/accelerate \
      ai.infra.bench.base-commit=a89f2018e973034b395855ae1ce0e9e096869784 \
      ai.infra.bench.dependency-cutoff=2026-01-09T15:49:27Z \
      ai.infra.bench.requirements-sha256=6e3f6c4505fa1b6f3530c308a7e587389e48af189d553c7932edce72c6f9b9c4

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
