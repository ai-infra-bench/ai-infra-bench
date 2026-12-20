#!/usr/bin/env bash
set -euo pipefail
cd /workspace/llama.cpp
git apply /solution/oracle.patch
