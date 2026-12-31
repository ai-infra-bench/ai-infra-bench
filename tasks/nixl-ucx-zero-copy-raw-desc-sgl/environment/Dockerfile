# syntax=docker/dockerfile:1
# Offline pinned CPU-only C++20 NIXL + UCX SGL environment for nixl-ucx-zero-copy-raw-desc-sgl.

ARG TARGET_BASE_SHA=2d46674859aaddc1c8a04c01d52c492f6235c36d
ARG TARGET_DEPENDENCY_CUTOFF=2026-12-17T14:29:26Z
ARG TARGET_GIT_URL=https://github.com/ai-dynamo/nixl.git
ARG UCX_COMMIT=41b8bb28630eeef20366670ca3bd0ce49dc5e744
ARG ABSL_VERSION=20250814.1
ARG TASKFLOW_VERSION=3.10.0
ARG TOMLPP_VERSION=3.4.0
ARG ASIO_TAG=asio-1-38-2
ARG ASIO_VERSION=1.38.2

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

######################### DEPS BUILDER (UCX + ABSEIL + HEADERS) #########################
FROM ubuntu:24.04@sha256:2cdbdced2e493da98397988c0b9d4da21e8d4e4294a9bda51ee17d2df95e246a AS deps-builder
ARG UCX_COMMIT
ARG ABSL_VERSION
ARG TASKFLOW_VERSION
ARG TOMLPP_VERSION
ARG ASIO_TAG
ARG ASIO_VERSION

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      autoconf automake build-essential ca-certificates cmake curl g++ libnuma-dev \
      libtool make ninja-build pkg-config \
 && rm -rf /var/lib/apt/lists/*

# Build pre-cutoff OpenUCX (v1.24.x commit 41b8bb28, 2026-12-16) with CPU transports + SGL API.
RUN set -eu \
 && mkdir -p /tmp/ucx-src \
 && curl -fsSL "https://github.com/openucx/ucx/archive/${UCX_COMMIT}.tar.gz" \
    | tar -xz --strip-components=1 -C /tmp/ucx-src \
 && cd /tmp/ucx-src \
 && ./autogen.sh \
 && ./contrib/configure-release-mt \
      --prefix=/usr/local \
      --enable-shared \
      --disable-static \
      --disable-doxygen-doc \
      --enable-optimizations \
      --without-avx \
      --enable-cma \
      --enable-devel-headers \
      --without-cuda \
      --without-rocm \
      --without-verbs \
      --without-rdmacm \
      --without-gdrcopy \
      --without-knem \
      --without-xpmem \
      --without-ugni \
      --without-java \
      --without-go \
 && make -j4 \
 && make -j4 install-strip \
 && grep -q "ucp_dt_local_sgl_t" /usr/local/include/ucp/api/ucp.h \
 && rm -rf /tmp/ucx-src

# Build Abseil C++ 20250814.1 as shared libraries matching NIXL's wrap version.
RUN set -eu \
 && curl -fsSL "https://github.com/abseil/abseil-cpp/releases/download/${ABSL_VERSION}/abseil-cpp-${ABSL_VERSION}.tar.gz" \
      -o /tmp/abseil.tar.gz \
 && echo "1692f77d1739bacf3f94337188b78583cf09bab7e420d2dc6c5605a4f86785a1  /tmp/abseil.tar.gz" | sha256sum -c - \
 && mkdir -p /tmp/abseil-src \
 && tar -xz --strip-components=1 -C /tmp/abseil-src -f /tmp/abseil.tar.gz \
 && cmake -S /tmp/abseil-src -B /tmp/abseil-build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_CXX_STANDARD=20 \
      -DABSL_PROPAGATE_CXX_STD=ON \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_TESTING=OFF \
 && cmake --build /tmp/abseil-build -j4 \
 && cmake --install /tmp/abseil-build \
 && rm -rf /tmp/abseil.tar.gz /tmp/abseil-src /tmp/abseil-build

# Install header-only dependencies (taskflow 3.10.0, toml++ 3.4.0, asio 1.38.2) + pkg-config files.
RUN set -eu \
 && mkdir -p /usr/local/include /usr/local/lib/pkgconfig \
 && curl -fsSL "https://github.com/taskflow/taskflow/archive/refs/tags/v${TASKFLOW_VERSION}.tar.gz" \
      -o /tmp/taskflow.tar.gz \
 && mkdir -p /tmp/taskflow-src \
 && tar -xz --strip-components=1 -C /tmp/taskflow-src -f /tmp/taskflow.tar.gz \
 && cp -a /tmp/taskflow-src/taskflow /usr/local/include/taskflow \
 && printf 'prefix=/usr/local\nincludedir=${prefix}/include\n\nName: taskflow\nDescription: Taskflow header-only library\nVersion: %s\nCflags: -I${includedir}\n' "${TASKFLOW_VERSION}" \
      > /usr/local/lib/pkgconfig/taskflow.pc \
 && curl -fsSL "https://github.com/marzer/tomlplusplus/archive/v${TOMLPP_VERSION}.tar.gz" \
      -o /tmp/tomlpp.tar.gz \
 && echo "8517f65938a4faae9ccf8ebb36631a38c1cadfb5efa85d9a72e15b9e97d25155  /tmp/tomlpp.tar.gz" | sha256sum -c - \
 && mkdir -p /tmp/tomlpp-src \
 && tar -xz --strip-components=1 -C /tmp/tomlpp-src -f /tmp/tomlpp.tar.gz \
 && cp -a /tmp/tomlpp-src/include/toml++ /usr/local/include/toml++ \
 && printf 'prefix=/usr/local\nincludedir=${prefix}/include\n\nName: tomlplusplus\nDescription: toml++ header-only library\nVersion: %s\nCflags: -I${includedir}\n' "${TOMLPP_VERSION}" \
      > /usr/local/lib/pkgconfig/tomlplusplus.pc \
 && curl -fsSL "https://github.com/chriskohlhoff/asio/archive/refs/tags/${ASIO_TAG}.tar.gz" \
      -o /tmp/asio.tar.gz \
 && mkdir -p /tmp/asio-src \
 && tar -xz --strip-components=1 -C /tmp/asio-src -f /tmp/asio.tar.gz \
 && cp -a /tmp/asio-src/asio/include/asio /usr/local/include/asio \
 && cp -a /tmp/asio-src/asio/include/asio.hpp /usr/local/include/asio.hpp \
 && printf 'prefix=/usr/local\nincludedir=${prefix}/include\n\nName: asio\nDescription: Standalone Asio header-only library\nVersion: %s\nCflags: -I${includedir} -DASIO_STANDALONE\n' "${ASIO_VERSION}" \
      > /usr/local/lib/pkgconfig/asio.pc \
 && rm -rf /tmp/taskflow* /tmp/tomlpp* /tmp/asio*

######################### NON-ROOT C++20 NIXL ENVIRONMENT #########################
FROM ubuntu:24.04@sha256:2cdbdced2e493da98397988c0b9d4da21e8d4e4294a9bda51ee17d2df95e246a

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash build-essential ca-certificates cmake curl g++ git libnuma1 libnuma-dev \
      pkg-config procps python3 python3-dev python3-pip ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

# Exact task Python build-tool lock (sha256:94fdec29b8eabf242bc462250c9c0990b4db05e31a9f4ecac0332e782c428196)
# is embedded inline so this Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Locked Python build tooling dependencies for nixl-ucx-zero-copy-raw-desc-sgl.
# Resolved for CPython 3.12 (linux/amd64) with upload date <= 2026-12-17T14:29:26Z.
meson==1.12.1 \
    --hash=sha256:930bc7542cbd9f57009e182fd014eba48cf1a0180a7b9006d2d32d8f168d8b02 \
    --hash=sha256:ab0a6ca09f8ef70c564c8241fb5a23957886a0b53fb58412b5e07eaf07dba743
ninja==1.13.2 \
    --hash=sha256:09de9ab04f7352f51570c73fd4913acb1e6c24be0a72cd8b80243d4d3ed04925 \
    --hash=sha256:0e083700470c02ca154a855ae6d692d03564f5064cae52e113896f9ccc078418 \
    --hash=sha256:1293f4078278b70d0ee4b6cc8f3a9e030656c9b2f59909970343c4fe76070118 \
    --hash=sha256:1684c60d031c54c1d049541b64243c0c567dca5463dbd77682a8901780af293d \
    --hash=sha256:1db9852e528efa7702f5123969f86678663e46d57ff28ab13f5fd84d64a85fb1 \
    --hash=sha256:227cbc3ae3e5e429692388103cae8c09451df086cd2d342dae0795af0d162547 \
    --hash=sha256:525bfa3fc88aa30a4467df270fd5be6f9fcae8061d54d4df74ea1dc5abd5a975 \
    --hash=sha256:59d71c3e15b6b6f3d903eb0c27285544e0747ca59925ada7037bb1af781ad4b3 \
    --hash=sha256:65a24341b5ac09fcadcc37082660be40a94174e51a937fabf6e2cae26225fa2c \
    --hash=sha256:6a87bf42b123abe2f37737300185f0a303a891899da85d73a3613ee80547e578 \
    --hash=sha256:792cadbb9decfd1f776d4d0a6930feb46d08302eb57c176bcf26b09de5748e9f \
    --hash=sha256:81d95081c0ad7c95f67bf682220361ed2a32659d7861b4766b03433c58f22516 \
    --hash=sha256:915bd482c4be41c75120fd67a22e0bb3f0fbb3bbc5f95b89787deadd59e27ef2 \
    --hash=sha256:919572cbc3f233261ecd41fe1f3efc9d44aa02464a4588867e06a8b4f6f416ea \
    --hash=sha256:aa3d2ae5706a2c4d1e93edc951d1c6cbb45107413c404f8fde1741239efbc9a0 \
    --hash=sha256:b2f687437fac460b27b7eadc99039b1163016fb4ba7276e2782a192d9f24ee0e \
    --hash=sha256:d775a5e43e9088f507a6250d57fcf5678eb31268c545feb5064ffeee33735622 \
    --hash=sha256:f90f84affc441e219f15fe52532806c1c9dbd22fb66c3addddce88a3deaabab7 \
    --hash=sha256:fd82e26c0706ad4ab88e5fdd26f3fab0a987a90f810160f6c322e752c6af298b
pybind11==3.1.0 \
    --hash=sha256:a1cc06b524ab3edca51f8ad3895f9c4fa20b8b19283173dff4ae781449dc9639 \
    --hash=sha256:b8488090f8acffbcb6b5d6a85571a6827a0a2981ffb75e5a0b27b87c4a6b7dd0
PYTHON_REQUIREMENTS_EOF
pip install --break-system-packages --no-cache-dir --no-deps --require-hashes -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
chmod -R go-w /usr/local/lib/python3.12/dist-packages
PYTHON_INSTALL_EOF

COPY --from=deps-builder /usr/local/ /usr/local/

RUN printf '%s\n' /usr/local/lib /usr/local/lib/ucx > /etc/ld.so.conf.d/nixl-deps.conf \
 && ldconfig \
 && PYB_INC="$(python3 -c 'import pybind11; print(pybind11.get_include())')" \
 && PYB_PC="$(python3 -c 'import pybind11; print(pybind11.get_pkgconfig_dir())')" \
 && ln -sfn "${PYB_INC}/pybind11" /usr/local/include/pybind11 \
 && test -f /usr/local/include/pybind11/pybind11.h \
 && cp -f "${PYB_PC}/pybind11.pc" /usr/local/lib/pkgconfig/pybind11.pc \
 && sed -i 's|^prefix=.*|prefix=/usr/local|; s|^includedir=.*|includedir=/usr/local/include|' /usr/local/lib/pkgconfig/pybind11.pc

ENV PKG_CONFIG_PATH=/usr/local/lib/pkgconfig:/usr/lib/x86_64-linux-gnu/pkgconfig \
    UCX_PREFIX=/usr/local \
    NIXL_BASE_PREFIX=/opt/nixl-base

COPY --from=source /src/repo/ /workspace/nixl/
WORKDIR /workspace/nixl

# Build pristine read-only baseline NIXL + UCX SGL install under /opt/nixl-base.
# Keep /workspace/nixl completely clean for the non-root agent.
RUN set -eu \
 && meson setup /tmp/nixl-base-build /workspace/nixl \
      --prefix=/opt/nixl-base \
      --buildtype=release \
      -Ducx_path=/usr/local \
      -Denable_plugins=UCX \
      -Dbuild_tests=false \
      -Dbuild_examples=false \
      -Dinstall_headers=true \
      --wrap-mode=nodownload \
 && grep -q "HAVE_UCX_SGL_API" /tmp/nixl-base-build/build.ninja \
 && ninja -C /tmp/nixl-base-build -j4 \
 && ninja -C /tmp/nixl-base-build install \
 && rm -rf /tmp/nixl-base-build \
 && chown -R root:root /opt/nixl-base /usr/local \
 && chmod -R a+rX,go-w /opt/nixl-base /usr/local \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/nixl

LABEL ai.infra.bench.repository=ai-dynamo/nixl \
      ai.infra.bench.base-commit=2d46674859aaddc1c8a04c01d52c492f6235c36d \
      ai.infra.bench.dependency-cutoff=2026-12-17T14:29:26Z \
      ai.infra.bench.requirements-sha256=94fdec29b8eabf242bc462250c9c0990b4db05e31a9f4ecac0332e782c428196

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
