#!/bin/bash
set -euo pipefail
REPO="${REPO:-/workspace/llama.cpp}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
git -C "$REPO" apply --check "$SCRIPT_DIR/oracle.patch"
git -C "$REPO" apply "$SCRIPT_DIR/oracle.patch"
