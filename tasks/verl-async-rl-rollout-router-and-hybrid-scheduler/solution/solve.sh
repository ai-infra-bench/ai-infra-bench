#!/bin/bash
set -euo pipefail

cd /workspace/verl
patch_file="$(cd "$(dirname "$0")" && pwd)/oracle.patch"
git apply "$patch_file"
