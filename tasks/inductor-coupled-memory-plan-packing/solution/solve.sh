#!/usr/bin/env bash
set -euo pipefail
cd /workspace/pytorch
git apply --check /solution/oracle.patch
git apply /solution/oracle.patch
