#!/bin/bash
set -euo pipefail
cd /workspace/ao
git apply --whitespace=error /solution/oracle.patch
