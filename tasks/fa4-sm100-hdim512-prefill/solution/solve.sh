#!/bin/bash
set -euo pipefail
cd /workspace/flash-attention
git apply --whitespace=error /solution/oracle.patch
