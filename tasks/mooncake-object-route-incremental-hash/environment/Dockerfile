# syntax=docker/dockerfile:1
FROM public.ecr.aws/docker/library/ubuntu:24.04

ARG MOONCAKE_BASE=dcffa072a5a2cdc4d038aef0cd767356bebc41d8
ARG BOOST_VERSION=1.92.0
ARG BOOST_SHA256=ea7b982002cc9dfbe59b0b217b206f470dc75f3de0bb2973d844118934d82411
ARG YLT_COMMIT=de066540b0089818045c5434de9dfd2cef921196
ARG YLT_SHA256=c1e8c188394fa5e70930136174cfa032e49aae74e1401d61434141dd92b13821

ENV DEBIAN_FRONTEND=noninteractive
USER root

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
      build-essential \
      g++ \
      git \
      ca-certificates \
      curl \
      xz-utils \
      python3 \
      procps \
      libgoogle-glog-dev \
      libgflags-dev \
      libgtest-dev \
      libfmt-dev; \
    rm -rf /var/lib/apt/lists/*; \
    useradd --create-home --shell /bin/bash agent

# Install pinned header-only Boost 1.92.0 and yalantinglibs from Mooncake's base_commit.
RUN set -eux; \
    mkdir -p /opt/mooncake-deps/include /opt/mooncake-deps/lib /opt/mooncake-deps/bin /tmp/deps; \
    curl -fsSL -o /tmp/deps/boost.tar.xz \
      "https://github.com/boostorg/boost/releases/download/boost-${BOOST_VERSION}/boost-${BOOST_VERSION}-b2-nodocs.tar.xz"; \
    echo "${BOOST_SHA256}  /tmp/deps/boost.tar.xz" | sha256sum -c -; \
    tar -xJf /tmp/deps/boost.tar.xz -C /opt/mooncake-deps/include --strip-components=1 --wildcards '*/boost'; \
    test -f /opt/mooncake-deps/include/boost/intrusive/unordered_set.hpp; \
    curl -fsSL -o /tmp/deps/ylt.tar.gz \
      "https://github.com/alibaba/yalantinglibs/archive/${YLT_COMMIT}.tar.gz"; \
    echo "${YLT_SHA256}  /tmp/deps/ylt.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/deps/ylt.tar.gz -C /opt/mooncake-deps/include --strip-components=2 --wildcards '*/include/*'; \
    for sub in standalone thirdparty; do \
      if [ -d "/opt/mooncake-deps/include/ylt/${sub}" ]; then \
        cp -a "/opt/mooncake-deps/include/ylt/${sub}/"* /opt/mooncake-deps/include/; \
      fi; \
    done; \
    test -f /opt/mooncake-deps/include/ylt/metric/counter.hpp; \
    test -f /opt/mooncake-deps/include/iguana/json_reader.hpp; \
    test -f /opt/mooncake-deps/include/frozen/string.h; \
    rm -rf /tmp/deps

WORKDIR /workspace/Mooncake

RUN set -eux; \
    git init -q .; \
    git config core.logAllRefUpdates false; \
    git config user.name "AI Infra Bench"; \
    git config user.email "noreply@ai-infra-bench.local"; \
    git remote add origin https://github.com/kvcache-ai/Mooncake.git; \
    git fetch --depth=1 --no-tags origin "${MOONCAKE_BASE}"; \
    git checkout -q -b benchmark-base "${MOONCAKE_BASE}"; \
    test "$(git rev-parse HEAD)" = "${MOONCAKE_BASE}"; \
    git remote remove origin; \
    rm -rf .git/logs; \
    rm -f .git/FETCH_HEAD .git/ORIG_HEAD; \
    test -z "$(git remote)"; \
    test -z "$(git rev-list --all --not "${MOONCAKE_BASE}")"; \
    test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)"; \
    test -z "$(git status --porcelain)"

# Generate version.h and prebuild static support objects for ObjectRoute tests.
RUN set -eux; \
    sed -e 's/@MOONCAKE_STORE_VERSION@/0.3.10/g' \
        -e 's/@MOONCAKE_DISPLAY_VERSION@/0.3.10/g' \
        mooncake-store/include/version.h.in > /opt/mooncake-deps/include/version.h; \
    mkdir -p /tmp/route-deps-build; \
    COMMON_INCLUDES="-I/workspace/Mooncake/mooncake-store/include \
      -I/workspace/Mooncake/mooncake-store/include/cachelib_memory_allocator \
      -I/workspace/Mooncake/mooncake-store/include/cachelib_memory_allocator/include \
      -I/workspace/Mooncake/mooncake-store/include/cachelib_memory_allocator/fake_include \
      -I/workspace/Mooncake/mooncake-common/include \
      -isystem /opt/mooncake-deps/include"; \
    g++ -std=c++20 -O2 -c mooncake-store/src/master_metric_manager.cpp ${COMMON_INCLUDES} -o /tmp/route-deps-build/master_metric_manager.o; \
    g++ -std=c++20 -O2 -c mooncake-store/src/types.cpp ${COMMON_INCLUDES} -o /tmp/route-deps-build/types.o; \
    g++ -std=c++20 -O2 -c mooncake-store/src/allocator_metric.cpp ${COMMON_INCLUDES} -o /tmp/route-deps-build/allocator_metric.o; \
    g++ -std=c++20 -O2 -c mooncake-store/src/metadata/lease_eviction_index.cpp ${COMMON_INCLUDES} -o /tmp/route-deps-build/lease_eviction_index.o; \
    printf '#include "allocator.h"\nnamespace mooncake {\nAllocatedBuffer::~AllocatedBuffer() {\n  auto alloc = allocator_.lock();\n  if (alloc) { alloc->deallocate(this); }\n}\nnamespace offset_allocator {\nOffsetAllocationHandle::~OffsetAllocationHandle() = default;\n}\n}\n' > /tmp/route-deps-build/allocated_buffer_dtor.cpp; \
    g++ -std=c++20 -O2 -c /tmp/route-deps-build/allocated_buffer_dtor.cpp ${COMMON_INCLUDES} -o /tmp/route-deps-build/allocated_buffer_dtor.o; \
    ar rcs /opt/mooncake-deps/lib/libmooncake_route_deps.a \
      /tmp/route-deps-build/master_metric_manager.o \
      /tmp/route-deps-build/types.o \
      /tmp/route-deps-build/allocator_metric.o \
      /tmp/route-deps-build/lease_eviction_index.o \
      /tmp/route-deps-build/allocated_buffer_dtor.o; \
    rm -rf /tmp/route-deps-build

# Install a clean offline test runner for the agent and snapshot trusted baseline for the verifier.
COPY <<'EOF' /opt/mooncake-deps/bin/run-object-route-test.sh
#!/usr/bin/env bash
set -euo pipefail
OUT_BIN="${TMPDIR:-/tmp}/object_route_test.$$"
trap 'rm -f "$OUT_BIN"' EXIT
g++ -std=c++20 -O2 -pthread \
  -I/workspace/Mooncake/mooncake-store/include \
  -I/workspace/Mooncake/mooncake-store/include/cachelib_memory_allocator \
  -I/workspace/Mooncake/mooncake-store/include/cachelib_memory_allocator/include \
  -I/workspace/Mooncake/mooncake-store/include/cachelib_memory_allocator/fake_include \
  -I/workspace/Mooncake/mooncake-common/include \
  -I/workspace/Mooncake/mooncake-store/tests \
  -isystem /opt/mooncake-deps/include \
  /workspace/Mooncake/mooncake-store/tests/object_route_test.cpp \
  /opt/mooncake-deps/lib/libmooncake_route_deps.a \
  -lgtest -lgtest_main -lglog -lpthread \
  -o "$OUT_BIN"
exec "$OUT_BIN" "$@"
EOF

RUN set -eux; \
    chmod 0755 /opt/mooncake-deps/bin/run-object-route-test.sh; \
    chmod -R a+rX,go-w /opt/mooncake-deps; \
    mkdir -p /opt/mooncake-baseline/tests; \
    cp -a mooncake-store/include /opt/mooncake-baseline/include; \
    cp -a mooncake-store/tests/object_route_test.cpp mooncake-store/tests/object_test_helpers.h /opt/mooncake-baseline/tests/; \
    /opt/mooncake-deps/bin/run-object-route-test.sh --gtest_output=xml:/opt/mooncake-baseline/upstream.xml; \
    chmod 0700 /opt/mooncake-baseline; \
    chown -R agent:agent /workspace/Mooncake; \
    test -z "$(git -c safe.directory=/workspace/Mooncake status --porcelain)"

LABEL ai.infra.bench.base-commit="dcffa072a5a2cdc4d038aef0cd767356bebc41d8" \
      ai.infra.bench.dependency-cutoff="2026-12-20T05:31:13Z" \
      ai.infra.bench.project="kvcache-ai/Mooncake"
