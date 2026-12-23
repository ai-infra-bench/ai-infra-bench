#!/usr/bin/env bash
set -euo pipefail
cd /workspace/sglang
git apply --whitespace=nowarn "$(dirname "$0")/oracle.patch"
