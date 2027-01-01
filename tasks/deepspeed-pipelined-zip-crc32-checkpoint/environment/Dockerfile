# syntax=docker/dockerfile:1

ARG TARGET_BASE_SHA=85c9a83c7440638c1f2613fa1fff78a5abee09d0
ARG TARGET_DEPENDENCY_CUTOFF=2026-12-14T06:02:33Z
ARG TARGET_GIT_URL=https://github.com/deepspeedai/DeepSpeed.git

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
      bash build-essential ca-certificates curl git libaio-dev libgomp1 procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.10

# Exact task dependency lock (sha256:3f674c314bdc68d43c39c64942fded711897f5aae34447e1c357cff3556e274a) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.10 for deepspeedai/DeepSpeed (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-12-14T06:02:33Z were excluded during resolution.
annotated-types==0.8.0
    # via pydantic
einops==0.8.2
    # via -r environment/lock/extras.in
filelock==4.5.3
    # via torch
fsspec==2026.9.0
    # via torch
hjson==3.1.0
    # via -r environment/lock/extras.in
iniconfig==2.3.1
    # via pytest
jinja2==3.1.6
    # via torch
markupsafe==3.0.4
    # via jinja2
mpmath==1.3.0
    # via sympy
msgpack==1.2.4
    # via -r environment/lock/extras.in
networkx==3.7
    # via torch
ninja==1.13.2
    # via -r environment/lock/extras.in
numpy==2.5.5
    # via -r environment/lock/extras.in
packaging==26.4
    # via
    #   -r environment/lock/extras.in
    #   pytest
    #   wheel
pluggy==1.7.0
    # via pytest
psutil==7.2.2
    # via -r environment/lock/extras.in
py-cpuinfo==9.0.0
    # via -r environment/lock/extras.in
pydantic==2.14.4
    # via -r environment/lock/extras.in
pydantic-core==2.50.5
    # via pydantic
pygments==2.21.0
    # via pytest
pytest==9.2.0
    # via -r environment/lock/extras.in
setuptools==84.2.1
    # via
    #   -r environment/lock/extras.in
    #   torch
sympy==1.14.0
    # via torch
torch==2.15.0+cpu
    # via -r environment/lock/extras.in
tqdm==4.70.1
    # via -r environment/lock/extras.in
typing-extensions==4.16.0
    # via
    #   pydantic
    #   pydantic-core
    #   torch
    #   typing-inspection
typing-inspection==0.4.5
    # via pydantic
wheel==0.48.0
    # via -r environment/lock/extras.in
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cpu -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

COPY --from=source /src/repo/ /workspace/DeepSpeed/
WORKDIR /workspace/DeepSpeed

# Pre-compile DeepSpeed CPU AIO and PinMemory ops with bounded parallelism (MAX_JOBS=4),
# verify prebuilt ops load offline, snapshot pristine baseline into root-only /opt/deepspeed-orig,
# lock down system site-packages as root-owned non-writable, and hand only /workspace/DeepSpeed to agent.
RUN MAX_JOBS=4 DS_ENABLE_NINJA=1 DS_BUILD_OPS=0 DS_BUILD_AIO=1 DS_BUILD_PIN_MEMORY=1 \
    DS_ACCELERATOR=cpu \
    python3 setup.py build_ext --inplace \
 && rm -rf /workspace/DeepSpeed/build /workspace/DeepSpeed/deepspeed.egg-info \
 && find /workspace/DeepSpeed/deepspeed -name '__pycache__' -type d -exec rm -rf {} + \
 && test -z "$(git -C /workspace/DeepSpeed status --porcelain)" \
 && python3 -I -c 'import sys; sys.path.insert(0, "/workspace/DeepSpeed"); from deepspeed.ops.op_builder import AsyncIOBuilder, PinMemoryBuilder; assert AsyncIOBuilder().is_compatible(); assert PinMemoryBuilder().is_compatible(); aio_mod = AsyncIOBuilder().load(); h = aio_mod.aio_handle(1048576, 8, False, False, 2); print("PREBUILT_OPS_OK align=", h.get_alignment())' \
 && find /workspace/DeepSpeed/deepspeed -name '__pycache__' -type d -exec rm -rf {} + \
 && mkdir -p /opt/deepspeed-orig \
 && cp -a /workspace/DeepSpeed/deepspeed /opt/deepspeed-orig/deepspeed \
 && chown -R root:root /usr/local/lib/python3.12/site-packages /opt/deepspeed-orig \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages /opt/deepspeed-orig \
 && chmod 700 /opt/deepspeed-orig \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/DeepSpeed

# Also snapshot pristine top-level DeepSpeed subtrees referenced by deepspeed/ symlinks
# (accelerator, op_builder, csrc) into root-only /opt/deepspeed-orig for isolated grading.
RUN cp -a /workspace/DeepSpeed/accelerator /opt/deepspeed-orig/accelerator \
 && cp -a /workspace/DeepSpeed/op_builder /opt/deepspeed-orig/op_builder \
 && cp -a /workspace/DeepSpeed/csrc /opt/deepspeed-orig/csrc \
 && chown -R root:root /opt/deepspeed-orig \
 && chmod -R go-w /opt/deepspeed-orig \
 && chmod 700 /opt/deepspeed-orig

ENV PYTHONPATH=/workspace/DeepSpeed \
    DS_ACCELERATOR=cpu \
    CUDA_VISIBLE_DEVICES="" \
    PYTHONDONTWRITEBYTECODE=1

LABEL ai.infra.bench.repository=deepspeedai/DeepSpeed \
      ai.infra.bench.base-commit=85c9a83c7440638c1f2613fa1fff78a5abee09d0 \
      ai.infra.bench.dependency-cutoff=2026-12-14T06:02:33Z \
      ai.infra.bench.requirements-sha256=3f674c314bdc68d43c39c64942fded711897f5aae34447e1c357cff3556e274a

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
