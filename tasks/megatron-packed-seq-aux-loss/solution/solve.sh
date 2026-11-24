#!/usr/bin/env bash
set -euo pipefail
cd /workspace/Megatron-LM
git apply --check /solution/oracle.patch
git apply /solution/oracle.patch
