#!/usr/bin/env bash
set -euo pipefail

cd /workspace/vllm
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
git apply --check "$SCRIPT_DIR/oracle.patch"
git apply "$SCRIPT_DIR/oracle.patch"
