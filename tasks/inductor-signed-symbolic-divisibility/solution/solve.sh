#!/bin/bash
set -euo pipefail
cd /workspace/pytorch
git apply --whitespace=nowarn /solution/oracle.patch
