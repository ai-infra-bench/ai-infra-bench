#!/usr/bin/env bash
set -euo pipefail
# Candidate reference, not yet validated through Harbor.
# Base: 2800baa29705614c459de217df489b11d13da70b
# Adapted from https://github.com/sgl-project/sglang/pull/53027
# Reference revision: 13904dac5b907a30c8386fdf55e91dea05082e79
cd /workspace/sglang
git apply --check /solution/oracle.patch
git apply /solution/oracle.patch
