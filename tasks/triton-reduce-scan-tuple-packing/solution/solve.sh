#!/usr/bin/env bash
set -euo pipefail

cd /workspace/triton
git apply --check /solution/oracle.patch
git apply /solution/oracle.patch
ninja -C /workspace/triton/build/cmake.linux-x86_64-cpython-3.12 -j 8 triton triton-opt
