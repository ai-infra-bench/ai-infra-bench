# syntax=docker/dockerfile:1

ARG TARGET_BASE_SHA=e98f36a6f09f756b358842142dc59ad476e43e16
ARG TARGET_DEPENDENCY_CUTOFF=2026-11-07T06:21:32Z
ARG TARGET_GIT_URL=https://github.com/pytorch/ao.git
ARG CPUINFO_SHA=c61fe919607bbc534d7a5a5707bdd7041e72c5ff
ARG GTEST_SHA=03597a01ee50ed33e9dfd640b249b4be3799d395

######################### PINNED NON-SHALLOW SOURCE #########################
FROM alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc AS source
ARG TARGET_BASE_SHA
ARG TARGET_GIT_URL
ARG CPUINFO_SHA
ARG GTEST_SHA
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
 && test -z "$(git -C /src/repo status --porcelain)" \
 && mkdir -p /src/cpuinfo /src/googletest \
 && git -C /src/cpuinfo init -q \
 && git -C /src/cpuinfo remote add origin https://github.com/pytorch/cpuinfo.git \
 && git -C /src/cpuinfo fetch --no-tags origin "$CPUINFO_SHA" \
 && git -C /src/cpuinfo checkout -q "$CPUINFO_SHA" \
 && rm -rf /src/cpuinfo/.git \
 && git -C /src/googletest init -q \
 && git -C /src/googletest remote add origin https://github.com/google/googletest.git \
 && git -C /src/googletest fetch --no-tags origin "$GTEST_SHA" \
 && git -C /src/googletest checkout -q "$GTEST_SHA" \
 && rm -rf /src/googletest/.git

######################### NON-ROOT C++20 + PYTHON ENVIRONMENT #########################
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=500

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates cmake curl g++ git libgomp1 make ninja-build procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

# Build and install pinned C++20 dependencies (pytorch/cpuinfo + googletest) into /usr/local.
COPY --from=source /src/cpuinfo /tmp/cpuinfo
COPY --from=source /src/googletest /tmp/googletest
RUN cmake -S /tmp/cpuinfo -B /tmp/cpuinfo-build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DCPUINFO_LIBRARY_TYPE=static \
      -DCPUINFO_BUILD_UNIT_TESTS=OFF \
      -DCPUINFO_BUILD_MOCK_TESTS=OFF \
      -DCPUINFO_BUILD_BENCHMARKS=OFF \
      -DCPUINFO_BUILD_TOOLS=OFF \
 && cmake --build /tmp/cpuinfo-build -j4 \
 && cmake --install /tmp/cpuinfo-build \
 && cmake -S /tmp/googletest -B /tmp/gtest-build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DBUILD_GMOCK=OFF \
      -DINSTALL_GTEST=ON \
 && cmake --build /tmp/gtest-build -j4 \
 && cmake --install /tmp/gtest-build \
 && rm -rf /tmp/cpuinfo /tmp/cpuinfo-build /tmp/googletest /tmp/gtest-build

RUN pip install --no-cache-dir uv==0.13.10

# Exact task dependency lock (sha256:179ed30f1a8390c0879d7474299563c6abab820c305bce8c3cea1162697d1c70) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.10 for pytorch/ao (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-11-07T06:21:32Z were excluded during resolution.
iniconfig==2.3.1
    # via pytest
numpy==2.5.4
    # via -r environment/lock/extras.in
packaging==26.3
    # via pytest
pluggy==1.7.0
    # via pytest
pygments==2.21.0
    # via pytest
pytest==9.2.0
    # via -r environment/lock/extras.in
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

COPY --from=source /src/repo/ /workspace/ao/
WORKDIR /workspace/ao

# Lock down system site-packages and /usr/local C++ headers/libs as root-owned non-writable; hand only workdir to agent.
RUN chown -R root:root /usr/local/lib/python3.12/site-packages /usr/local/include /usr/local/lib \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages /usr/local/include /usr/local/lib \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/ao

ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1

LABEL ai.infra.bench.repository=pytorch/ao \
      ai.infra.bench.base-commit=e98f36a6f09f756b358842142dc59ad476e43e16 \
      ai.infra.bench.dependency-cutoff=2026-11-07T06:21:32Z \
      ai.infra.bench.requirements-sha256=179ed30f1a8390c0879d7474299563c6abab820c305bce8c3cea1162697d1c70

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
