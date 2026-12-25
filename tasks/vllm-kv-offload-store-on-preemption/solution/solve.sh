#!/bin/bash
set -euo pipefail

cd /workspace/vllm
git apply /solution/oracle.patch
