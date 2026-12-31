#!/bin/bash
set -euo pipefail

cd /workspace/Megatron-LM
git apply /solution/oracle.patch
