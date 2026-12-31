#!/usr/bin/env bash
set -euo pipefail

cd /workspace/TensorRT-LLM
git apply --whitespace=nowarn /solution/oracle.patch
/usr/local/bin/trtllm-build-host-nb --repo /workspace/TensorRT-LLM
