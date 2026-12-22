#!/usr/bin/env bash
set -euo pipefail
umask 022

verifier_dir=/logs/verifier
python3 -IB /tests/reward.py "$verifier_dir" initialize

# Lock down /tests so unprivileged agent subprocesses cannot inspect hidden tests.
chown -R root:root /tests
chmod 0700 /tests
chmod 0600 /tests/*.py /tests/*.cpp
chmod 0700 /tests/test.sh /tests/fixtures
chmod 0600 /tests/fixtures/*.mlir

# Safely snapshot ONLY candidate include/ and lib/ (O_NOFOLLOW) into the
# root-only trusted baseline tree and inject hidden SwizzleTest cases.
python3 -IB /tests/sync_candidate.py

# Grant unprivileged agent ownership of the baseline build workspace for compilation.
chown -R agent:agent /opt/triton-baseline

build_log="$verifier_dir/build.log"
swizzle_log="$verifier_dir/swizzle.log"
ir_log="$verifier_dir/verify_ir.log"
rm -f "$build_log" "$swizzle_log" "$ir_log"

if ! timeout --kill-after=15s 900s runuser -u agent -- \
    env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/tmp CCACHE_DISABLE=1 \
    cmake --build /opt/triton-baseline/build \
      --target triton-opt TestSwizzling \
      -j "$(nproc)" >"$build_log" 2>&1; then
  cat "$build_log"
  exit 1
fi

if ! timeout --kill-after=15s 180s runuser -u agent -- \
    env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/tmp \
    /opt/triton-baseline/build/unittest/Dialect/TritonGPU/TestSwizzling >"$swizzle_log" 2>&1; then
  cat "$swizzle_log"
  exit 1
fi

if ! python3 -IB /tests/verify_ir.py \
    --triton-opt /opt/triton-baseline/build/bin/triton-opt \
    --swizzle-log "$swizzle_log" >"$ir_log" 2>&1; then
  cat "$ir_log"
  exit 1
fi

cat "$ir_log"
python3 -IB /tests/reward.py "$verifier_dir" succeed
