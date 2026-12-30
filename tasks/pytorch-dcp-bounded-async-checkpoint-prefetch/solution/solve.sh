#!/bin/bash
set -euo pipefail
cd /workspace/pytorch
git apply /solution/oracle.patch
