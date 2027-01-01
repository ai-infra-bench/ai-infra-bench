#!/bin/sh
set -eu

source_digest="$({
  find /workspace/vllm/csrc/moe -type f -print0
  printf '%s\0' /workspace/vllm/CMakeLists.txt
} | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')"
printf 'candidate_source_sha256=%s\n' "${source_digest}"
printf 'build_command=cmake --build /workspace/vllm/build -j 8 --target _moe_C\n'

nvidia_site=/usr/local/lib/python3.12/dist-packages/nvidia
nvidia_includes="$(
  find "${nvidia_site}" -mindepth 2 -maxdepth 2 -type d -name include -print \
    | sort \
    | paste -sd: -
)"
test -n "${nvidia_includes}"
export CPATH="${nvidia_includes}${CPATH:+:${CPATH}}"

cmake_file=/workspace/vllm/CMakeLists.txt
cmake_backup="$(mktemp /tmp/vllm-cmake.XXXXXX)"
cp -p "${cmake_file}" "${cmake_backup}"
restore_cmake() {
  mv "${cmake_backup}" "${cmake_file}"
}
trap restore_cmake EXIT HUP INT TERM

# The upstream top-level project declares unrelated Triton, FlashMLA, Qutlass
# and flash-attention FetchContent projects after defining `_moe_C`. This
# focused task neither builds nor imports them. Temporarily end configuration
# after the exact target definition so rebuilds remain fully offline. The
# candidate CMakeLists bytes are restored even if configure/build fails.
python3 - "${cmake_file}" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
text = path.read_text()
marker = "\n# For CUDA and HIP builds also build the triton_kernels external package.\n"
assert text.count(marker) == 1
path.write_text(text.replace(marker, "\nreturn()\n" + marker))
PY

cmake -S /workspace/vllm -B /workspace/vllm/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_INSTALL_PREFIX=/workspace/vllm \
  -DCUDA_nvrtc_LIBRARY=/usr/local/lib/python3.12/dist-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12 \
  -DFETCHCONTENT_BASE_DIR=/workspace/vllm/.deps \
  -DNVCC_THREADS=2 \
  -DVLLM_CUTLASS_SRC_DIR=/opt/cutlass \
  -DVLLM_PYTHON_EXECUTABLE=/usr/bin/python3 \
  -DVLLM_TARGET_DEVICE=cuda

# If running on a newer GPU architecture (e.g. sm_90), embed its native codegen
# alongside sm_80 for the moe_permute translation units without forcing a full
# rebuild of unrelated precompiled Marlin kernels.
python3 - <<'PY'
import pathlib, subprocess
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True, stderr=subprocess.DEVNULL,
    ).strip().splitlines()
    cap = out[0].strip().replace(".", "") if out else "80"
except Exception:
    cap = "80"
if cap.isdigit() and int(cap) > 80:
    ninja = pathlib.Path("/workspace/vllm/build/build.ninja")
    text = ninja.read_text()
    gencode = f"-gencode arch=compute_{cap},code=sm_{cap}"
    lines = text.splitlines(keepends=True)
    in_target = False
    changed = False
    for idx, line in enumerate(lines):
        if line.startswith("build "):
            in_target = (
                "moe_permute_unpermute_kernel.cu.o" in line
                or "moe_permute_unpermute_op.cu.o" in line
            )
        elif in_target and line.startswith("  FLAGS =") and gencode not in line:
            lines[idx] = line.rstrip("\n") + " " + gencode + "\n"
            changed = True
    if changed:
        ninja.write_text("".join(lines))
PY

cmake --build /workspace/vllm/build -j 8 --target _moe_C
cmake --install /workspace/vllm/build --prefix /workspace/vllm --component _moe_C

restore_cmake
trap - EXIT HUP INT TERM

native="$(find /workspace/vllm/vllm -maxdepth 1 -type f -name '_moe_C*.so' -print -quit)"
test -n "${native}"
native_digest="$(sha256sum "${native}" | awk '{print $1}')"
printf 'native_extension=%s\n' "${native}"
printf 'native_sha256=%s\n' "${native_digest}"

# NOTE: no cold-import self-check here.
#
# This script runs as the unprivileged `agent` user and is candidate-influenced,
# so nothing it prints is trusted for scoring. Resolving the module through
# importlib.util.find_spec("vllm._moe_C") would additionally import the
# candidate `vllm` package; the authoritative discovery, symlink rejection and
# SHA-256 freeze are performed afterwards by root in
# /tests/trusted_stage_native.py, which never imports candidate code.
printf 'build_completed=1\n'
