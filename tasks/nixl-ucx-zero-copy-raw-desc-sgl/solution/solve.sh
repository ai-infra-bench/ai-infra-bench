#!/bin/bash
set -euo pipefail

cd /workspace/nixl
git apply --check /solution/oracle.patch
git apply /solution/oracle.patch
