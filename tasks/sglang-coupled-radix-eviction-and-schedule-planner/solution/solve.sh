#!/bin/bash
set -euo pipefail

cd /workspace/sglang
git apply /solution/oracle.patch
