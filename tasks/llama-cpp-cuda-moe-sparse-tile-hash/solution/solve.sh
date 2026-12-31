#!/usr/bin/env bash
set -euo pipefail

cd /workspace/llama.cpp
git apply --check /solution/oracle.patch
git apply /solution/oracle.patch
