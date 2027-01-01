# syntax=docker/dockerfile:1
ARG LLAMA_REPO=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_BASE_SHA=df263f8d224348370e1c5cd0cab7cd04c863f953
ARG LLAMA_DEPENDENCY_CUTOFF=2026-12-28T14:36:35Z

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
# Optional cap on parallel compile jobs (default: all CPUs); it does not change the build result.
ARG BUILD_JOBS=

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash binutils build-essential ca-certificates cmake git ninja-build \
      procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

# NumPy at the version of environment/lock/requirements.txt: the trace simulator of /bench uses it.
RUN pip install --no-cache-dir --no-deps numpy==2.2.6 \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages

COPY --from=source /src/llama.cpp/ /workspace/llama.cpp/
WORKDIR /workspace/llama.cpp

# AI-assistant instruction files of the upstream repository are hidden from the working tree.
# /opt/llama-orig: the pristine tree (headers for the trace harness, the upstream policy for /bench/score.py --tokens).
# /opt/llama-verify: another pristine tree with the library and test-moe-cache-ops built, which only the verifier uses:
# it puts the candidate's policy files in and rebuilds incrementally. Portable AVX2 build (no -march=native).
RUN <<'BUILD_EOF'
set -eu
for p in AGENTS.md skills .gemini .pi; do
    git ls-files -z -- "$p" | xargs -0 git update-index --skip-worktree --
    rm -rf -- "$p"
done
test -z "$(git status --porcelain)"
for root in /opt/llama-orig /opt/llama-verify; do
    mkdir -p "$root"
    tar -C /workspace/llama.cpp --exclude=./.git -cf - . | tar -x -C "$root"
done
FLAGS="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=OFF"
printf '%s\n' "$FLAGS" > /opt/llama-orig/cmake-flags.txt
JOBS="${BUILD_JOBS:-}"
if [ -z "$JOBS" ]; then
    JOBS="$(nproc)"
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        read -r quota period < /sys/fs/cgroup/cpu.max || true
        if [ "${quota:-max}" != max ] && [ "${period:-0}" -gt 0 ]; then
            JOBS=$(( (quota + period - 1) / period ))
        fi
    fi
fi
cmake -S /opt/llama-verify -B /opt/llama-verify/build $FLAGS > /tmp/cmake.log 2>&1 || { tail -n 40 /tmp/cmake.log; exit 1; }
ninja -C /opt/llama-verify/build -j "$JOBS" test-moe-cache-ops > /tmp/ninja.log 2>&1 || { tail -n 40 /tmp/ninja.log; exit 1; }
/opt/llama-verify/build/bin/test-moe-cache-ops > /tmp/test.log 2>&1 || { tail -n 40 /tmp/test.log; exit 1; }
rm -f /tmp/cmake.log /tmp/ninja.log /tmp/test.log
chown -R root:root /opt/llama-orig /opt/llama-verify
chmod -R go-w,a+rX /opt/llama-orig /opt/llama-verify
BUILD_EOF

COPY --chown=root:root bench/ /bench/

# Non-root agent user owns only /workspace/llama.cpp; verify the clean repository invariants.
RUN set -eu \
 && find /bench -type d -exec chmod 0755 {} + \
 && find /bench -type f -exec chmod 0644 {} + \
 && useradd --create-home --shell /bin/bash --uid 1000 agent \
 && chown -R agent:agent /workspace/llama.cpp \
 && git config --system --add safe.directory /workspace/llama.cpp \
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
 && test -z "$(git status --porcelain)"

LABEL ai.infra.bench.repository=ggml-org/llama.cpp \
      ai.infra.bench.base-commit=$LLAMA_BASE_SHA \
      ai.infra.bench.dependency-cutoff=$LLAMA_DEPENDENCY_CUTOFF

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
