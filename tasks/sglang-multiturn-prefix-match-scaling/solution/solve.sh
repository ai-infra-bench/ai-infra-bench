#!/usr/bin/env bash
set -euo pipefail
# Candidate reference, not yet validated through Harbor.
# Base: 57c26a84e0b23f2694083adb5d1ffa536dbca84b
# RadixKey.match_at/child_key_at are taken from upstream
# https://github.com/sgl-project/sglang/pull/37324 (cf3173aeb92af1885628cd02085e3809e2cfcadf),
# whose parent is the Base. The lookup walk follows the later upstream
# https://github.com/sgl-project/sglang/pull/53027; the offset-based insertion
# walk is task-authored (upstream main still re-slices the key during insert).
cd /workspace/sglang
git apply --check /solution/oracle.patch
git apply /solution/oracle.patch
