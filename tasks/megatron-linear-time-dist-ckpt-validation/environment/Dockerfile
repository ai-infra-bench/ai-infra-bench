# syntax=docker/dockerfile:1

ARG TARGET_BASE_SHA=83295310e312d20d9954710f7aa4762d75cebf40
ARG TARGET_DEPENDENCY_CUTOFF=2026-12-17T17:10:21Z
ARG TARGET_GIT_URL=https://github.com/NVIDIA/Megatron-LM.git

######################### PINNED NON-SHALLOW SPARSE SOURCE #########################
FROM alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc AS source
ARG TARGET_BASE_SHA
ARG TARGET_GIT_URL
RUN test -n "$TARGET_BASE_SHA" \
 && apk add --no-cache ca-certificates git \
 && mkdir -p /src/repo \
 && git -C /src/repo init -q \
 && git -C /src/repo config core.logAllRefUpdates false \
 && git -C /src/repo remote add origin "$TARGET_GIT_URL" \
 && git -C /src/repo fetch --no-tags origin "$TARGET_BASE_SHA" \
 && git -C /src/repo sparse-checkout init --cone \
 && git -C /src/repo sparse-checkout set megatron \
 && git -C /src/repo checkout -q -b main "$TARGET_BASE_SHA" \
 && test "$(git -C /src/repo rev-parse HEAD)" = "$TARGET_BASE_SHA" \
 && git -C /src/repo remote remove origin \
 && rm -rf /src/repo/.git/logs \
 && rm -f /src/repo/.git/FETCH_HEAD /src/repo/.git/ORIG_HEAD \
 && test "$(git -C /src/repo branch --show-current)" = main \
 && test "$(git -C /src/repo rev-list --all --count)" -gt 1 \
 && test ! -e /src/repo/.git/shallow \
 && test -z "$(git -C /src/repo remote)" \
 && test -z "$(git -C /src/repo for-each-ref --format='%(refname)' refs/remotes refs/tags)" \
 && test ! -e /src/repo/.git/logs \
 && test ! -e /src/repo/.git/FETCH_HEAD /src/repo/.git/ORIG_HEAD \
 && fsck_out="$(git -C /src/repo fsck --full --no-reflogs --unreachable --no-progress 2>&1)" \
 && test -z "$fsck_out" \
 && test -z "$(git -C /src/repo status --porcelain)"

######################### NON-ROOT PYTHON ENVIRONMENT #########################
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=500

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates curl git procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.10

# Exact task dependency lock is embedded inline so this Dockerfile builds deterministically
# with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
filelock==4.6.1
fsspec==2026.9.0
iniconfig==2.3.1
jinja2==3.1.6
markupsafe==3.0.4
mpmath==1.3.0
networkx==3.7
numpy==2.5.5
packaging==26.4
pluggy==1.7.0
pygments==2.21.0
pytest==9.2.0
setuptools==84.2.1
sympy==1.14.0
torch==2.16.0+cpu
typing-extensions==4.16.0
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cpu -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

# Copy pristine megatron package to root-only /opt/megatron-orig for live baseline calibration.
COPY --from=source /src/repo/megatron/ /opt/megatron-orig/megatron/
# Copy sparse non-shallow git checkout to agent workspace.
COPY --from=source /src/repo/ /workspace/Megatron-LM/

WORKDIR /workspace/Megatron-LM

# Verify CPU-only importability of MCoreSavePlanner at image build time.
RUN PYTHONPATH=/workspace/Megatron-LM /usr/local/bin/python3 -c \
    "from megatron.core.dist_checkpointing.strategies.torch import MCoreSavePlanner; print('MCoreSavePlanner import OK')"

# Install public sanity harness under /bench (distinct from hidden verifier workloads).
RUN <<'BENCH_INSTALL_EOF'
set -eu
mkdir -p /bench
cat > /bench/public_bench.py <<'PUBLIC_BENCH_EOF'
#!/usr/bin/env python3
"""Public sanity harness for megatron-linear-time-dist-ckpt-validation.

Runs small regular-grid, 1D-irregular, and 2D-irregular SavePlan sanity checks
(distinct from the hidden evaluation workloads) through MCoreSavePlanner.
"""

from __future__ import annotations

import logging
import random
import time

import torch
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    MetadataIndex,
    TensorProperties,
)
from torch.distributed.checkpoint.planner import (
    SavePlan,
    TensorWriteData,
    WriteItem,
    WriteItemType,
)

from megatron.core.dist_checkpointing.strategies.torch import MCoreSavePlanner


def _make_plans(fqn: str, size: tuple[int, ...], chunks: list[tuple[tuple[int, ...], tuple[int, ...]]], n_plans: int = 4) -> list[SavePlan]:
    props = TensorProperties(dtype=torch.float32)
    t_size = torch.Size(size)
    buckets: list[list[WriteItem]] = [[] for _ in range(n_plans)]
    for i, (off, sz) in enumerate(chunks):
        item = WriteItem(
            index=MetadataIndex(fqn=fqn, offset=off, index=i),
            type=WriteItemType.SHARD,
            tensor_data=TensorWriteData(
                chunk=ChunkStorageMetadata(offsets=torch.Size(off), sizes=torch.Size(sz)),
                properties=props,
                size=t_size,
            ),
        )
        buckets[i % n_plans].append(item)
    return [SavePlan(items=b, planner_data={}) for b in buckets]


def _check(name: str, plans: list[SavePlan], expect_valid: bool) -> None:
    t0 = time.perf_counter()
    try:
        DefaultSavePlanner()._create_global_plan(plans)
        base_ok = True
    except ValueError:
        base_ok = False
    t_base = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    try:
        MCoreSavePlanner(flatten_state_dict=False)._create_global_plan(plans)
        cand_ok = True
    except ValueError:
        cand_ok = False
    t_cand = (time.perf_counter() - t0) * 1000.0

    assert base_ok == expect_valid, f"{name}: base unexpected verdict {base_ok}"
    assert cand_ok == expect_valid, f"{name}: cand verdict {cand_ok} != expected {expect_valid}"
    print(f"  {name:24s} valid={str(cand_ok):5s} base={t_base:7.1f}ms cand={t_cand:7.1f}ms speedup={t_base / max(t_cand, 1e-3):5.2f}x  OK")


def main() -> int:
    logging.getLogger("torch.distributed.checkpoint.default_planner").setLevel(logging.ERROR)
    logging.getLogger("megatron.core.dist_checkpointing").setLevel(logging.ERROR)
    print("Running public Megatron global save-plan validation sanity checks:")

    # 1. Small regular 3D grid (64 x 8 = 512 chunks)
    reg = [((e, t * 8, 0), (1, 8, 256)) for e in range(64) for t in range(8)]
    _check("pub_regular_grid_valid", _make_plans("pub.reg", (64, 64, 256), reg), True)

    # 2. Small 1D-irregular valid (32 x 12 = 384 chunks, dim 1 unsharded largest)
    rng = random.Random(7)
    irr1 = []
    for e in range(32):
        cuts = sorted(rng.sample(range(1, 256), 11))
        bounds = [0, *cuts, 256]
        for a, b in zip(bounds, bounds[1:]):
            irr1.append(((e, 0, a), (1, 512, b - a)))
    _check("pub_1d_irr_valid", _make_plans("pub.irr1", (32, 512, 256), irr1), True)

    # 3. Single-plan partial fill must be accepted
    _check("pub_single_plan_gap", _make_plans("pub.gap", (64, 64, 256), reg[:-1], n_plans=1), True)

    # 4. Multi-plan partial fill must raise ValueError
    _check("pub_multi_plan_gap", _make_plans("pub.mgap", (64, 64, 256), reg[:-1], n_plans=2), False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PUBLIC_BENCH_EOF
cat > /bench/run_public.sh <<'RUN_PUBLIC_EOF'
#!/usr/bin/env bash
set -euo pipefail
CUDA_VISIBLE_DEVICES="" PYTHONPATH=/workspace/Megatron-LM exec /usr/local/bin/python3 /bench/public_bench.py "$@"
RUN_PUBLIC_EOF
chown -R root:root /bench
chmod 755 /bench /bench/run_public.sh
chmod 644 /bench/public_bench.py
BENCH_INSTALL_EOF

# Lock down system site-packages and /opt/megatron-orig as root-only; hand only /workspace/Megatron-LM to agent.
RUN chown -R root:root /usr/local/lib/python3.12/site-packages /opt/megatron-orig \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages \
 && chmod 700 /opt/megatron-orig \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/Megatron-LM

ENV CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/Megatron-LM

LABEL ai.infra.bench.repository=NVIDIA/Megatron-LM \
      ai.infra.bench.base-commit=83295310e312d20d9954710f7aa4762d75cebf40 \
      ai.infra.bench.dependency-cutoff=2026-12-17T17:10:21Z \
      ai.infra.bench.requirements-sha256=0018a037123888c1d0ec6ce3953762737f3d87d9384e14536d97118dc3438c65

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
