#!/bin/bash
set -euo pipefail

cd /workspace/Megatron-LM
patch_file="$(cd "$(dirname "$0")" && pwd)/oracle.patch"
git apply "$patch_file"
