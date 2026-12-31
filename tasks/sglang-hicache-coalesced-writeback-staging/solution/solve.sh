#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="/workspace/sglang"

cd "$REPO_DIR"
git apply --check "$SCRIPT_DIR/oracle.patch"
git apply "$SCRIPT_DIR/oracle.patch"
