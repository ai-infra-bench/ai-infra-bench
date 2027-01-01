# syntax=docker/dockerfile:1

ARG BASE_IMAGE=vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484

ARG VLLM_BASE_SHA=3e9232d4c4178cbc50e8a5b3fca0a09915fb1547
ARG VLLM_BASE_TREE=52a14dd11e284b9b4aa93edcba9a192a1b235be4
ARG VLLM_ORACLE_SHA=325fb9677a720b8e9ed100e5f6a33329ee19c1cf
ARG VLLM_REPOSITORY=https://github.com/vllm-project/vllm.git

FROM alpine/git:2.49.1@sha256:c0280cf9572316299b08544065d3bf35db65043d5e3963982ec50647d2746e26 AS git_runtime
ARG VLLM_BASE_SHA
ARG VLLM_BASE_TREE
ARG VLLM_ORACLE_SHA
ARG VLLM_REPOSITORY
RUN tar -czf /git-runtime.tar \
    /usr/bin/git \
    /usr/libexec/git-core \
    /usr/share/git-core \
    /lib/ld-musl-x86_64.so.1 \
    /usr/lib/libpcre2-8.so.0.14.0 \
    /usr/lib/libz.so.1.3.1
RUN set -eux; \
    git init -q /vllm-history; \
    git -C /vllm-history config core.logAllRefUpdates false; \
    git -C /vllm-history config http.version HTTP/1.1; \
    git -C /vllm-history config user.name "AI Infra Bench"; \
    git -C /vllm-history config user.email "noreply@ai-infra-bench.local"; \
    git -C /vllm-history remote add origin "${VLLM_REPOSITORY}"; \
    fetch_step() { \
      for attempt in 1 2 3; do \
        git -C /vllm-history fetch "$@" && return 0; \
      done; \
      return 1; \
    }; \
    fetch_step --depth=2000 --no-tags origin "${VLLM_BASE_SHA}"; \
    while test -e /vllm-history/.git/shallow; do \
      fetch_step --deepen=2000 --no-tags origin "${VLLM_BASE_SHA}"; \
    done; \
    git -C /vllm-history checkout -q -b benchmark-base "${VLLM_BASE_SHA}"; \
    test "$(git -C /vllm-history rev-parse HEAD)" = "${VLLM_BASE_SHA}"; \
    test "$(git -C /vllm-history rev-parse 'HEAD^{tree}')" = "${VLLM_BASE_TREE}"; \
    git -C /vllm-history remote remove origin; \
    rm -rf /vllm-history/.git/logs; \
    rm -f /vllm-history/.git/FETCH_HEAD /vllm-history/.git/ORIG_HEAD; \
    test ! -e /vllm-history/.git/shallow; \
    test -z "$(git -C /vllm-history remote)"; \
    test -z "$(git -C /vllm-history for-each-ref --format='%(refname)' refs/remotes refs/tags)"; \
    test "$(git -C /vllm-history rev-list --count HEAD)" -gt 1; \
    test -z "$(git -C /vllm-history rev-list --all --not "${VLLM_BASE_SHA}")"; \
    fsck_out="$(git -C /vllm-history fsck --full --no-reflogs --unreachable --no-progress 2>&1)"; \
    test -z "${fsck_out}"; \
    ! git -C /vllm-history cat-file -e "${VLLM_ORACLE_SHA}^{commit}" 2>/dev/null

FROM vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484

ARG BASE_IMAGE
ARG VLLM_BASE_SHA
ARG VLLM_BASE_TREE
ARG VLLM_ORACLE_SHA
ARG VLLM_SOURCE_SHA256=10efe47fa807724beb6bf92c83bf9ad7625495702754f09c7eeaafd1225d677b
ARG VLLM_SOURCE_URL=https://codeload.github.com/vllm-project/vllm/tar.gz/3e9232d4c4178cbc50e8a5b3fca0a09915fb1547
ARG CUTLASS_SOURCE_SHA256=8290eb914cd5aaf4c665ee4108ba5bd65383cfee1296286a42a7ef711554d365
ARG CUTLASS_SOURCE_URL=https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.7.1
ARG CMAKE_WHEEL_SHA256=2f766bb46367e5e0559fa33184653754bce044583a06014dcaebf8e6dff8a1f1
ARG CMAKE_WHEEL_URL=https://files.pythonhosted.org/packages/f4/2e/cefc60143950ca1a8dda26d4c8484e6fc406db16e7ca098ebae549de35f9/cmake-3.31.10-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
ARG CMAKE_WHEEL_FILE=cmake-3.31.10-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

USER 0:0
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    PIP_NO_INDEX=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    TOKENIZERS_PARALLELISM=false \
    VLLM_TARGET_DEVICE=cuda \
    TORCH_CUDA_ARCH_LIST="8.0;9.0" \
    VLLM_CUTLASS_SRC_DIR=/opt/cutlass \
    MAX_JOBS=8 \
    NVCC_THREADS=2 \
    HOME=/home/agent

RUN case "${BASE_IMAGE}" in \
      *@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484) ;; \
      *) echo "BASE_IMAGE must be the frozen v0.34.0 linux/amd64 manifest" >&2; exit 1 ;; \
    esac

COPY --from=git_runtime /git-runtime.tar /tmp/git-runtime.tar
RUN tar -xzf /tmp/git-runtime.tar -C / \
    && rm /tmp/git-runtime.tar \
    && ln -sf libpcre2-8.so.0.14.0 /usr/lib/libpcre2-8.so.0 \
    && ln -sf libz.so.1.3.1 /usr/lib/libz.so.1 \
    && git --version

RUN set -eu; \
    curl --fail --location --retry 5 --connect-timeout 30 \
      "${VLLM_SOURCE_URL}" -o /tmp/vllm-source.tar.gz; \
    curl --fail --location --retry 5 --connect-timeout 30 \
      "${CUTLASS_SOURCE_URL}" -o /tmp/cutlass-source.tar.gz; \
    curl --fail --location --retry 5 --connect-timeout 30 \
      "${CMAKE_WHEEL_URL}" -o "/tmp/${CMAKE_WHEEL_FILE}"; \
    printf '%s  %s\n' "${VLLM_SOURCE_SHA256}" /tmp/vllm-source.tar.gz \
      | sha256sum --check --strict; \
    printf '%s  %s\n' "${CUTLASS_SOURCE_SHA256}" /tmp/cutlass-source.tar.gz \
      | sha256sum --check --strict; \
    printf '%s  %s\n' "${CMAKE_WHEEL_SHA256}" "/tmp/${CMAKE_WHEEL_FILE}" \
      | sha256sum --check --strict; \
    mkdir -p /workspace/vllm /opt/cutlass; \
    python3 -m pip install --no-index --no-deps "/tmp/${CMAKE_WHEEL_FILE}"; \
    tar -xzf /tmp/vllm-source.tar.gz -C /workspace/vllm --strip-components=1; \
    tar -xzf /tmp/cutlass-source.tar.gz -C /opt/cutlass --strip-components=1; \
    rm -rf /tmp/vllm-source.tar.gz \
      /tmp/cutlass-source.tar.gz "/tmp/${CMAKE_WHEEL_FILE}"; \
    test "$(cmake --version | sed -n '1s/.* //p')" = 3.31.10; \
    git --version

COPY --from=git_runtime /vllm-history/.git /workspace/vllm/.git

RUN set -eu; \
    cd /workspace/vllm; \
    test "$(git rev-parse HEAD)" = "${VLLM_BASE_SHA}"; \
    test "$(git rev-parse 'HEAD^{tree}')" = "${VLLM_BASE_TREE}"; \
    test -z "$(git remote)"; \
    test -z "$(git for-each-ref --format='%(refname)' refs/remotes refs/tags)"; \
    test ! -e .git/logs; \
    test ! -e .git/FETCH_HEAD; \
    test ! -e .git/ORIG_HEAD; \
    test ! -e .git/shallow; \
    test "$(git rev-list --count HEAD)" -gt 1; \
    test -z "$(git rev-list --all --not "${VLLM_BASE_SHA}")"; \
    fsck_out="$(git fsck --full --no-reflogs --unreachable --no-progress 2>&1)"; \
    test -z "${fsck_out}"; \
    ! git cat-file -e "${VLLM_ORACLE_SHA}^{commit}" 2>/dev/null; \
    test -z "$(git status --porcelain=v1 --untracked-files=all)"

# Compile the Base `_moe_C_stable_libtorch` extension for SM80 and SM90 from
# the unmodified Base source, and save root-only trusted build baselines under
# `/opt/vllm-trusted` so verification compiles candidate edits cleanly without
# trusting candidate build scripts or build directories.
RUN set -eu; \
    site_dir="$(python3 -c 'import site; print(site.getsitepackages()[0])')"; \
    rm -f "${site_dir}/vllm/_moe_C_stable_libtorch"*.so; \
    printf 'import sys; sys.path.insert(0, "/workspace/vllm")\n' \
      > "${site_dir}/vllm-candidate-source.pth"; \
    mkdir -p /opt/vllm-trusted; \
    cp -a /workspace/vllm/CMakeLists.txt /opt/vllm-trusted/CMakeLists.txt; \
    cp -a /workspace/vllm/cmake /opt/vllm-trusted/cmake; \
    cmake_backup="$(mktemp /tmp/vllm-cmake.XXXXXX)"; \
    cp -p /workspace/vllm/CMakeLists.txt "${cmake_backup}"; \
    python3 -c 'import pathlib; p=pathlib.Path("/workspace/vllm/CMakeLists.txt"); t=p.read_text(); m1="  include(cmake/external_projects/deepgemm.cmake)\n"; m2="\n# For CUDA and HIP builds also build the triton_kernels external package.\n"; assert t.count(m1)==1 and t.count(m2)==1; t=t.replace(m1,"  # skipped offline: deepgemm\n").replace(m2,"\nreturn()\n"+m2); p.write_text(t)'; \
    cmake -S /workspace/vllm -B /workspace/vllm/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
      -DCMAKE_CUDA_ARCHITECTURES="80;90" \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DCMAKE_INSTALL_PREFIX=/workspace/vllm \
      -DCUDA_nvrtc_LIBRARY=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libnvrtc.so.13 \
      -DFETCHCONTENT_BASE_DIR=/workspace/vllm/.deps \
      -DNVCC_THREADS=2 \
      -DVLLM_CUTLASS_SRC_DIR=/opt/cutlass \
      -DVLLM_PYTHON_EXECUTABLE=/usr/bin/python3 \
      -DVLLM_TARGET_DEVICE=cuda; \
    cmake --build /workspace/vllm/build -j 8 --target _moe_C_stable_libtorch; \
    cmake --install /workspace/vllm/build --prefix /workspace/vllm --component _moe_C_stable_libtorch; \
    mv "${cmake_backup}" /workspace/vllm/CMakeLists.txt; \
    cd /workspace/vllm && git clean -fd csrc/quantization; \
    native="$(find /workspace/vllm/vllm -maxdepth 1 -type f -name '_moe_C_stable_libtorch*.so' -print -quit)"; \
    test -n "${native}"; \
    /usr/local/cuda/bin/cuobjdump --list-elf "${native}" | grep -q 'sm_80'; \
    /usr/local/cuda/bin/cuobjdump --list-elf "${native}" | grep -q 'sm_90'; \
    cp -p "${native}" /opt/vllm-trusted/base_moe_C.abi3.so; \
    cp -a /workspace/vllm/build/CMakeFiles/_moe_C_stable_libtorch.dir /opt/vllm-trusted/base_objs; \
    cp -p /workspace/vllm/build/compile_commands.json /opt/vllm-trusted/compile_commands.json; \
    cp -p /workspace/vllm/build/build.ninja /opt/vllm-trusted/build.ninja; \
    python3 -c 'import hashlib,json,pathlib; r=pathlib.Path("/workspace/vllm/csrc"); m={p.relative_to("/workspace/vllm").as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(r.rglob("*")) if p.is_file()}; pathlib.Path("/opt/vllm-trusted/base_csrc_sha256.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n",encoding="utf-8")'; \
    printf '/build/\n/.deps/\n/vllm/_moe_C_stable_libtorch*.so\n/csrc/moe/marlin_moe_wna16/sm*_kernel_*.cu\n' \
      >> /workspace/vllm/.git/info/exclude; \
    test -z "$(cd /workspace/vllm && git status --porcelain=v1 --untracked-files=all)"

RUN set -eu; \
    cd /tmp; \
    python3 -I -c 'import importlib.util,pathlib,torch,vllm; root=pathlib.Path("/workspace/vllm"); assert pathlib.Path(vllm.__file__).resolve().is_relative_to(root); spec=importlib.util.find_spec("vllm._moe_C_stable_libtorch"); assert spec and pathlib.Path(spec.origin).resolve().is_relative_to(root); torch.ops.load_library(spec.origin); assert hasattr(torch.ops._moe_C, "topk_softmax") and hasattr(torch.ops._moe_C, "topk_sigmoid")'; \
    test -z "$(cd /workspace/vllm && git status --porcelain=v1 --untracked-files=all)"

RUN groupadd --gid 10001 agent \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/agent agent \
    && chown -R agent:agent /workspace/vllm /home/agent \
    && chown -R 0:0 /usr/local/lib/python3.12/dist-packages /opt/cutlass /opt/vllm-trusted \
    && chmod -R go-w /usr/local/lib/python3.12/dist-packages \
    && chmod -R a-w /opt/cutlass \
    && chmod 700 /opt/vllm-trusted

# Reuse unaffected pre-cutoff donor `_C_stable_libtorch.abi3.so` so vllm's CUDA
# platform initializes cleanly for `pytest tests/kernels/moe/test_fused_topk.py`.
RUN cp -p /usr/local/lib/python3.12/dist-packages/vllm/_C_stable_libtorch.abi3.so \
          /workspace/vllm/vllm/_C_stable_libtorch.abi3.so \
    && chown agent:agent /workspace/vllm/vllm/_C_stable_libtorch.abi3.so \
    && printf '/vllm/_C_stable_libtorch*.so\n' >> /workspace/vllm/.git/info/exclude \
    && test -z "$(cd /workspace/vllm && git status --porcelain=v1 --untracked-files=all)"

# Save pristine root-only Base Python tree and SHA-256 manifest under
# `/opt/vllm-trusted` so the verifier never imports untrusted candidate Python.
RUN set -eu; \
    cp -a /workspace/vllm/vllm /opt/vllm-trusted/base_vllm_py; \
    find /opt/vllm-trusted/base_vllm_py -type f -name '*.so' -delete; \
    python3 -c 'import hashlib,json,pathlib; r=pathlib.Path("/opt/vllm-trusted/base_vllm_py"); m={p.relative_to(r).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(r.rglob("*.py")) if p.is_file()}; pathlib.Path("/opt/vllm-trusted/base_vllm_py_sha256.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n",encoding="utf-8")'; \
    chown -R 0:0 /opt/vllm-trusted/base_vllm_py /opt/vllm-trusted/base_vllm_py_sha256.json; \
    chmod 700 /opt/vllm-trusted

WORKDIR /workspace/vllm
USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
