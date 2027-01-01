#!/bin/bash
set -euo pipefail
cd /workspace/Muon
git apply --whitespace=error /solution/oracle.patch
