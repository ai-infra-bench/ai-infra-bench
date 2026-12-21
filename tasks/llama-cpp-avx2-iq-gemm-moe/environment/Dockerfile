# syntax=docker/dockerfile:1
ARG LLAMA_REPO=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_BASE_SHA=2a74817f93dea568bcbc58b3bd7ed89dc92306e3
ARG LLAMA_DEPENDENCY_CUTOFF=2026-08-31T23:59:59Z

######################### PINNED SYSTEM BASE #########################
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af AS system-base
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80retries \
 && rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb http://deb.debian.org/debian bookworm main\ndeb http://deb.debian.org/debian bookworm-updates main\ndeb http://deb.debian.org/debian-security bookworm-security main\n' > /etc/apt/sources.list

######################### PINNED SOURCE (NON-SHALLOW) #########################
FROM system-base AS source
ARG LLAMA_REPO
ARG LLAMA_BASE_SHA

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /src/llama.cpp \
 && git -C /src/llama.cpp init -q \
 && git -C /src/llama.cpp config core.logAllRefUpdates false \
 && git -C /src/llama.cpp remote add origin "$LLAMA_REPO" \
 && git -C /src/llama.cpp fetch --no-tags origin "$LLAMA_BASE_SHA" \
 && git -C /src/llama.cpp checkout -q -b main "$LLAMA_BASE_SHA" \
 && test "$(git -C /src/llama.cpp rev-parse HEAD)" = "$LLAMA_BASE_SHA" \
 && git -C /src/llama.cpp remote remove origin \
 && rm -rf /src/llama.cpp/.git/logs \
 && rm -f /src/llama.cpp/.git/FETCH_HEAD /src/llama.cpp/.git/ORIG_HEAD \
 && test "$(git -C /src/llama.cpp branch --show-current)" = main \
 && test "$(git -C /src/llama.cpp rev-list --all --count)" -gt 1 \
 && test ! -e /src/llama.cpp/.git/shallow \
 && test -z "$(git -C /src/llama.cpp remote)" \
 && test -z "$(git -C /src/llama.cpp for-each-ref --format='%(refname)' refs/remotes refs/tags)" \
 && test ! -e /src/llama.cpp/.git/logs \
 && test ! -e /src/llama.cpp/.git/FETCH_HEAD \
 && test ! -e /src/llama.cpp/.git/ORIG_HEAD \
 && test -z "$(git -C /src/llama.cpp rev-list --all --not "$LLAMA_BASE_SHA")" \
 && test -z "$(git -C /src/llama.cpp fsck --full --no-reflogs --unreachable --no-progress 2>&1)" \
 && test -z "$(git -C /src/llama.cpp status --porcelain)"

######################### FINAL RUNTIME IMAGE #########################
FROM system-base
ARG LLAMA_BASE_SHA
ARG LLAMA_DEPENDENCY_CUTOFF

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash build-essential ca-certificates cmake git ninja-build \
      procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

# Exact task dependency lock embedded inline for empty-context deterministic builds.
RUN <<'INSTALL_EOF'
set -eu
cat > /tmp/requirements.lock <<'REQUIREMENTS_EOF'
# Locked Python tooling dependencies for llama-cpp-avx2-iq-gemm-moe.
# Resolved for CPython 3.12 (x86_64-manylinux_2_28) with --exclude-newer 2026-08-31T23:59:59Z.
iniconfig==2.3.0 \
    --hash=sha256:c76315c77db068650d49c5b56314774a7804df16fee4402c1f19d6d15d8c4730 \
    --hash=sha256:f631c04d2c48c52b84d0d0549c99ff3859c98df65b3101406327ecc7d53fbf12
    # via pytest
packaging==26.3 \
    --hash=sha256:94edc256424af38762eb31306eed28beb9f0efc50a8837492c9d6fd6004aed79 \
    --hash=sha256:d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c
    # via pytest
pluggy==1.6.0 \
    --hash=sha256:7dcc130b76258d33b90f61b658791dede3486c3e6bfb003ee5c9bfb396dd22f3 \
    --hash=sha256:e920276dd6813095e9377c0bc5566d94c932c33b27a3e3945d8389c374dd4746
    # via pytest
pygments==2.21.0 \
    --hash=sha256:2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9 \
    --hash=sha256:610ca751c9bc2492b38eb9a38a7fbc93edbbb2d7182edaf34e66ae493dee5c8c
    # via pytest
pytest==9.1.1 \
    --hash=sha256:1088fbde8f2b49d95a549a195707afa7a76a3ce9bcadc26b6d71f0ffda5fe313 \
    --hash=sha256:37a86b45efb9a47a61a36449063e8e18d0cab3161329fc099eb21783169c4f0c
    # via -r requirements.in
REQUIREMENTS_EOF
pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.lock
rm -f /tmp/requirements.lock
chmod -R go-w /usr/local/lib/python3.12/site-packages
INSTALL_EOF

COPY --from=source /src/llama.cpp/ /workspace/llama.cpp/
WORKDIR /workspace/llama.cpp

# Pre-build frozen Base libggml static libraries and capture trusted base test sources
# in root-only /opt/verifier-base (unreadable by uid=1000 agent).
RUN set -eu \
 && cmake -S /workspace/llama.cpp -B /tmp/base-build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF \
      -DGGML_NATIVE=OFF \
      -DGGML_SSE42=ON \
      -DGGML_AVX=ON \
      -DGGML_AVX2=ON \
      -DGGML_FMA=ON \
      -DGGML_F16C=ON \
      -DGGML_BMI2=ON \
      -DGGML_OPENMP=OFF \
      -DGGML_LLAMAFILE=OFF \
      -DGGML_CCACHE=OFF \
      -DLLAMA_BUILD_COMMON=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_TOOLS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF \
      -DLLAMA_BUILD_APP=OFF \
      -DLLAMA_BUILD_MTMD=OFF \
 && cmake --build /tmp/base-build --target ggml -j"$(nproc)" \
 && mkdir -p /opt/verifier-base/lib /opt/verifier-base/include \
 && find /tmp/base-build -maxdepth 4 -type f -name 'libggml*.a' -exec cp -a {} /opt/verifier-base/lib/ \; \
 && cp -a /workspace/llama.cpp/ggml/include/. /opt/verifier-base/include/ \
 && cp -a /workspace/llama.cpp/tests/test-backend-ops.cpp /opt/verifier-base/test-backend-ops.cpp \
 && ls -la /opt/verifier-base/lib/ \
 && g++ -O3 -std=c++17 -I/opt/verifier-base/include \
      /opt/verifier-base/test-backend-ops.cpp \
      -Wl,--start-group /opt/verifier-base/lib/libggml*.a -Wl,--end-group \
      -lpthread -lm -ldl -o /opt/verifier-base/test-backend-ops \
 && /opt/verifier-base/test-backend-ops test -b CPU -o MUL_MAT -p "type_a=iq2_xs,type_b=f32,m=16,n=1," \
 && rm -rf /tmp/base-build \
 && chown -R root:root /opt/verifier-base \
 && chmod -R go-rwx /opt/verifier-base \
 && chmod 0700 /opt/verifier-base

# Non-root agent user owns only /workspace/llama.cpp; verify clean repo invariants.
RUN set -eu \
 && useradd --create-home --shell /bin/bash --uid 1000 agent \
 && chown -R agent:agent /workspace/llama.cpp \
 && git config --global --add safe.directory /workspace/llama.cpp \
 && test "$(git rev-parse HEAD)" = "$LLAMA_BASE_SHA" \
 && test "$(git branch --show-current)" = main \
 && test "$(git rev-list --all --count)" -gt 1 \
 && test ! -e .git/shallow \
 && test -z "$(git remote)" \
 && test -z "$(git for-each-ref --format='%(refname)' refs/remotes refs/tags)" \
 && test ! -e .git/logs \
 && test ! -e .git/FETCH_HEAD \
 && test ! -e .git/ORIG_HEAD \
 && test -z "$(git rev-list --all --not "$LLAMA_BASE_SHA")" \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>&1)" \
 && test -z "$(git status --porcelain)"

LABEL ai.infra.bench.repository=ggml-org/llama.cpp \
      ai.infra.bench.base-commit=$LLAMA_BASE_SHA \
      ai.infra.bench.dependency-cutoff=$LLAMA_DEPENDENCY_CUTOFF

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
