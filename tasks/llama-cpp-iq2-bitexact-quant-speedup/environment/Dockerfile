# syntax=docker/dockerfile:1
ARG LLAMA_REPO=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_BASE_SHA=95b09b62beb95c40fc6b317a0c1473c27b5f27fa
ARG LLAMA_DEPENDENCY_CUTOFF=2026-11-19T07:57:57Z

######################### PINNED SYSTEM BASE #########################
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af AS system-base
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261119T000000Z bookworm main\n' > /etc/apt/sources.list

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
# Locked Python tooling dependencies for llama-cpp-iq2-bitexact-quant-speedup.
# Resolved for CPython 3.12 (x86_64-manylinux_2_28) with --exclude-newer 2026-11-19T07:57:57Z.
iniconfig==2.3.1 \
    --hash=sha256:67f4b9c50da0dedf52af349e7749a80a9057a5031199791b906c3bb3ae878960 \
    --hash=sha256:9121e2c1fdb355232495be3194c8dfe87ccc2d5dee45947b78e68f499790d7a7
    # via pytest
packaging==26.3 \
    --hash=sha256:94edc256424af38762eb31306eed28beb9f0efc50a8837492c9d6fd6004aed79 \
    --hash=sha256:d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c
    # via pytest
pluggy==1.7.0 \
    --hash=sha256:7dd7b0d8832ba3cb632c306926ded123429211b83641b35dc5c41ad2d34f9bec \
    --hash=sha256:d1eaa46ebb595891b860ab086b4d09c8588af65ebd4361b8e8f4bb8920b90ba8
    # via pytest
pygments==2.21.0 \
    --hash=sha256:2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9 \
    --hash=sha256:610ca751c9bc2492b38eb9a38a7fbc93edbbb2d7182edaf34e66ae493dee5c8c
    # via pytest
pytest==9.2.0 \
    --hash=sha256:07acdcf88ec174f907dc01af70bf52d49b014bbab03faeeade31c96b18c2e588 \
    --hash=sha256:97c4f3b1f3c7414aa36465e09b8220f1d03627993bd51b1282e193753c80557b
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
 && cp -a /workspace/llama.cpp/tests/test-quantize-fns.cpp /opt/verifier-base/test-quantize-fns.cpp \
 && ls -la /opt/verifier-base/lib/ \
 && g++ -O3 -std=c++17 -I/opt/verifier-base/include \
      /opt/verifier-base/test-quantize-fns.cpp \
      -Wl,--start-group /opt/verifier-base/lib/libggml*.a -Wl,--end-group \
      -lpthread -lm -ldl -o /tmp/test-quantize-fns-smoke \
 && /tmp/test-quantize-fns-smoke \
 && rm -rf /tmp/base-build /tmp/test-quantize-fns-smoke \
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
