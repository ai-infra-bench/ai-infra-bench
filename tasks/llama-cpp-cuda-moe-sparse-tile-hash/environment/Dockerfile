# syntax=docker/dockerfile:1
ARG LLAMA_REPO=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_BASE_SHA=677fdb7db2d8805896a99f1227a249238c710da5
ARG LLAMA_DEPENDENCY_CUTOFF=2026-12-16T12:28:20Z

######################### PINNED CUDA SYSTEM BASE #########################
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43 AS cuda-base

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80retries

######################### PINNED SOURCE (NON-SHALLOW) #########################
FROM cuda-base AS source
ARG LLAMA_REPO
ARG LLAMA_BASE_SHA

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /src/llama.cpp \
 && git -C /src/llama.cpp init -q \
 && git -C /src/llama.cpp config core.logAllRefUpdates false \
 && git -C /src/llama.cpp config http.version HTTP/1.1 \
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

######################### FINAL OFFLINE CUDA IMAGE #########################
FROM cuda-base
ARG LLAMA_BASE_SHA
ARG LLAMA_DEPENDENCY_CUTOFF

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash build-essential ca-certificates cmake git ninja-build \
      procps python3 python3-pip ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

# Exact task Python dependency lock embedded inline for deterministic offline builds.
RUN <<'INSTALL_EOF'
set -eu
cat > /tmp/requirements.lock <<'REQUIREMENTS_EOF'
# Locked Python tooling dependencies for llama-cpp-cuda-moe-sparse-tile-hash.
# Resolved for CPython 3.12 (linux/amd64) with upload date <= 2026-12-16T12:28:20Z.
nvidia-ml-py==12.575.51 \
    --hash=sha256:eb8641800d98ce40a22f479873f34b482e214a7e80349c63be51c3919845446e \
    --hash=sha256:6490e93fea99eb4e966327ae18c6eec6256194c921f23459c8767aee28c54581
REQUIREMENTS_EOF
pip3 install --break-system-packages --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.lock
rm -f /tmp/requirements.lock
chmod -R go-w /usr/local/lib/python3.12/dist-packages /usr/lib/python3/dist-packages
INSTALL_EOF

COPY --from=source /src/llama.cpp/ /workspace/llama.cpp/
WORKDIR /workspace/llama.cpp

# Pre-build unmodified Base ggml + ggml-cuda (SM80 + SM90) and snapshot trusted
# frozen libraries, objects, headers, compile_commands.json, and SHA-256 manifest
# into root-only /opt/verifier-base (unreadable by non-root agent).
RUN <<'BUILD_EOF'
set -eu
cmake -S /workspace/llama.cpp -B /workspace/llama.cpp/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="80;90" \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_MTMD=OFF
cmake --build /workspace/llama.cpp/build --target test-backend-ops -j"$(nproc)"
mkdir -p /opt/verifier-base/lib /opt/verifier-base/include /opt/verifier-base/base_cuda_objs /opt/verifier-base/ggml_src
find /workspace/llama.cpp/build/ggml -maxdepth 4 -type f -name 'libggml*.a' -exec cp -a {} /opt/verifier-base/lib/ \;
cp -a /workspace/llama.cpp/ggml/include/. /opt/verifier-base/include/
cp -a /workspace/llama.cpp/ggml/src/. /opt/verifier-base/ggml_src/
cp -a /workspace/llama.cpp/build/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/. /opt/verifier-base/base_cuda_objs/
cp -a /workspace/llama.cpp/build/compile_commands.json /opt/verifier-base/compile_commands.json
python3 -c '
import hashlib, json
from pathlib import Path

cuda_dir = Path("/workspace/llama.cpp/ggml/src/ggml-cuda")
hashes = {}
for p in sorted(cuda_dir.rglob("*")):
    if p.is_file():
        rel = p.relative_to(cuda_dir).as_posix()
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
Path("/opt/verifier-base/base_cuda_sha256.json").write_text(
    json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(f"Recorded {len(hashes)} base ggml-cuda file hashes")
'
ls -la /opt/verifier-base/lib/
test -x /workspace/llama.cpp/build/bin/test-backend-ops
chown -R root:root /opt/verifier-base
chmod -R go-rwx /opt/verifier-base
chmod 0700 /opt/verifier-base
BUILD_EOF

# Provision non-root agent (uid 10001 avoids Ubuntu 24.04 default uid 1000) and verify clean git state.
RUN set -eu \
 && useradd --create-home --shell /bin/bash --uid 10001 agent \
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
