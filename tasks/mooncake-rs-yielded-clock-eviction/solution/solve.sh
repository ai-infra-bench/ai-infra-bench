#!/usr/bin/env bash
set -euo pipefail
cd /workspace/mooncake
git apply --check /solution/oracle.patch
git apply /solution/oracle.patch
