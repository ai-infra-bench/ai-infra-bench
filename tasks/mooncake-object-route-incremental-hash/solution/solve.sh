#!/usr/bin/env bash
set -euo pipefail

git -C /workspace/Mooncake apply --check /solution/oracle.patch
git -C /workspace/Mooncake apply /solution/oracle.patch
