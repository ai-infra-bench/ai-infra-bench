# syntax=docker/dockerfile:1

ARG TARGET_BASE_SHA=15ed2a49b51113cbb94e5f10b1c2ad35ef31a034
ARG TARGET_DEPENDENCY_CUTOFF=2026-12-27T15:38:06Z
ARG TARGET_GIT_URL=https://github.com/vllm-project/vllm.git

######################### PINNED NON-SHALLOW SOURCE #########################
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
 && test ! -e /src/repo/.git/FETCH_HEAD \
 && test ! -e /src/repo/.git/ORIG_HEAD \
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

# Exact task dependency lock (sha256:0c9465e85396993d1f31301f0b133e3da4b0da6e02020095960f6404f1567290) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.10 for vllm-project/vllm (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-12-27T15:38:06Z were excluded during resolution.
aiohappyeyeballs==2.7.1
    # via aiohttp
aiohttp==3.14.5
    # via -r environment/lock/extras.in
aiosignal==1.4.0
    # via aiohttp
annotated-doc==0.0.7
    # via
    #   fastapi
    #   typer
annotated-types==0.8.0
    # via pydantic
anthropic==2.25.0
    # via -r environment/lock/extras.in
anyio==4.16.0
    # via
    #   anthropic
    #   httpx
    #   httpx2
    #   mcp
    #   openai
    #   sse-starlette
    #   starlette
    #   watchfiles
apache-tvm-ffi==0.1.16
    # via xgrammar
astor==0.8.1
    # via depyf
attrs==26.1.0
    # via
    #   aiohttp
    #   jsonschema
    #   referencing
blake3==1.0.12
    # via -r environment/lock/extras.in
cachetools==8.0.5
    # via -r environment/lock/extras.in
cbor2==6.3.0
    # via -r environment/lock/extras.in
certifi==2026.11.20
    # via
    #   -r environment/lock/extras.in
    #   httpcore
    #   httpx
    #   requests
cffi==2.1.1
    # via cryptography
charset-normalizer==3.5.3
    # via requests
click==8.5.1
    # via
    #   huggingface-hub
    #   uvicorn
cloudpickle==3.1.3
    # via -r environment/lock/extras.in
compressed-tensors==0.20.1
    # via -r environment/lock/extras.in
cryptography==51.0.1
    # via pyjwt
depyf==0.20.0
    # via -r environment/lock/extras.in
dill==0.4.1
    # via depyf
docstring-parser==0.18.0
    # via anthropic
einops==0.8.2
    # via -r environment/lock/extras.in
fastapi==0.136.3
    # via
    #   -r environment/lock/extras.in
    #   model-hosting-container-standards
filelock==4.7.0
    # via
    #   -r environment/lock/extras.in
    #   huggingface-hub
    #   torch
frozenlist==1.8.0
    # via
    #   aiohttp
    #   aiosignal
fsspec==2026.9.0
    # via
    #   huggingface-hub
    #   torch
googleapis-common-protos==1.76.0
    # via
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
grpcio==1.86.1
    # via opentelemetry-exporter-otlp-proto-grpc
h11==0.16.0
    # via
    #   httpcore
    #   httpcore2
    #   uvicorn
hf-xet==1.8.2
    # via huggingface-hub
httpcore==1.0.9
    # via httpx
httpcore2==2.18.2
    # via httpx2
httpx==0.29.0
    # via model-hosting-container-standards
httpx2==2.18.2
    # via
    #   anthropic
    #   huggingface-hub
    #   mcp
    #   openai
huggingface-hub==2.8.0
    # via
    #   -r environment/lock/extras.in
    #   kernels
    #   tokenizers
    #   transformers
idna==3.22
    # via
    #   anyio
    #   httpx
    #   httpx2
    #   requests
    #   yarl
ijson==3.6.0
    # via -r environment/lock/extras.in
iniconfig==2.3.1
    # via pytest
interegular==0.3.3
    # via lm-format-enforcer
jinja2==3.1.6
    # via
    #   -r environment/lock/extras.in
    #   torch
jiter==0.21.0
    # via
    #   anthropic
    #   openai
jmespath==1.1.0
    # via model-hosting-container-standards
jsonschema==4.26.0
    # via
    #   -r environment/lock/extras.in
    #   mcp
    #   mistral-common
jsonschema-specifications==2025.9.1
    # via jsonschema
kernels==0.19.3
    # via transformers
lark==1.2.2
    # via -r environment/lock/extras.in
llguidance==1.7.6
    # via -r environment/lock/extras.in
lm-format-enforcer==0.11.3
    # via -r environment/lock/extras.in
loguru==0.8.0
    # via compressed-tensors
markdown-it-py==4.4.0
    # via rich
markupsafe==3.0.4
    # via jinja2
mcp==2.4.1
    # via -r environment/lock/extras.in
mcp-types==2.4.1
    # via mcp
mdurl==0.1.2
    # via markdown-it-py
meteorjson==3.13.0
    # via -r environment/lock/extras.in
mistral-common==1.13.1
    # via -r environment/lock/extras.in
model-hosting-container-standards==0.1.17
    # via -r environment/lock/extras.in
mpmath==1.3.0
    # via sympy
msgspec==0.23.0
    # via -r environment/lock/extras.in
multidict==7.3.0
    # via
    #   aiohttp
    #   yarl
networkx==3.7
    # via torch
numpy==2.3.5
    # via
    #   -r environment/lock/extras.in
    #   mistral-common
    #   opencv-python-headless
    #   scipy
    #   transformers
    #   xgrammar
openai==3.76.1
    # via -r environment/lock/extras.in
opencv-python-headless==5.1.0.95
    # via -r environment/lock/extras.in
opentelemetry-api==1.46.2
    # via
    #   -r environment/lock/extras.in
    #   anthropic
    #   mcp
    #   opentelemetry-exporter-http-transport
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
    #   opentelemetry-sdk
    #   opentelemetry-semantic-conventions
opentelemetry-exporter-http-transport==0.67b2
    # via opentelemetry-exporter-otlp-proto-http
opentelemetry-exporter-otlp==1.46.2
    # via -r environment/lock/extras.in
opentelemetry-exporter-otlp-common==0.67b2
    # via
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
opentelemetry-exporter-otlp-proto-common==1.46.2
    # via
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
opentelemetry-exporter-otlp-proto-grpc==1.46.2
    # via opentelemetry-exporter-otlp
opentelemetry-exporter-otlp-proto-http==1.46.2
    # via opentelemetry-exporter-otlp
opentelemetry-proto==1.46.2
    # via
    #   opentelemetry-exporter-otlp-proto-common
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
opentelemetry-sdk==1.46.2
    # via
    #   -r environment/lock/extras.in
    #   opentelemetry-exporter-otlp-common
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
    #   opentelemetry-semantic-conventions-ai
opentelemetry-semantic-conventions==0.67b2
    # via
    #   opentelemetry-sdk
    #   opentelemetry-semantic-conventions-ai
opentelemetry-semantic-conventions-ai==0.5.1
    # via -r environment/lock/extras.in
oss-harmony==0.0.12
    # via -r environment/lock/extras.in
outlines-core==0.2.14
    # via -r environment/lock/extras.in
packaging==26.4
    # via
    #   -r environment/lock/extras.in
    #   huggingface-hub
    #   kernels
    #   lm-format-enforcer
    #   pytest
    #   transformers
partial-json-parser==0.2.1.1.post7
    # via -r environment/lock/extras.in
pillow==13.0.0
    # via
    #   -r environment/lock/extras.in
    #   mistral-common
pluggy==1.7.0
    # via pytest
prometheus-client==0.27.0
    # via
    #   -r environment/lock/extras.in
    #   prometheus-fastapi-instrumentator
prometheus-fastapi-instrumentator==8.1.1
    # via -r environment/lock/extras.in
propcache==0.5.4
    # via
    #   aiohttp
    #   yarl
protobuf==7.37.1
    # via
    #   -r environment/lock/extras.in
    #   googleapis-common-protos
    #   opentelemetry-proto
psutil==7.2.2
    # via
    #   -r environment/lock/extras.in
    #   compressed-tensors
py-cpuinfo==9.0.0
    # via -r environment/lock/extras.in
pybase64==1.5.4
    # via -r environment/lock/extras.in
pycountry==26.2.16
    # via pydantic-extra-types
pycparser==3.12
    # via cffi
pydantic==2.14.4
    # via
    #   -r environment/lock/extras.in
    #   anthropic
    #   compressed-tensors
    #   fastapi
    #   lm-format-enforcer
    #   mcp
    #   mcp-types
    #   mistral-common
    #   model-hosting-container-standards
    #   openai
    #   oss-harmony
    #   pydantic-extra-types
    #   typer
    #   xgrammar
pydantic-core==2.50.5
    # via pydantic
pydantic-extra-types==2.11.1
    # via mistral-common
pygments==2.21.1
    # via
    #   pytest
    #   rich
pyjwt==2.15.1
    # via mcp
pytest==9.2.0
    # via
    #   -r environment/lock/extras.in
    #   pytest-asyncio
pytest-asyncio==1.5.0
    # via -r environment/lock/extras.in
python-json-logger==4.2.0
    # via -r environment/lock/extras.in
python-multipart==0.0.37
    # via mcp
pyyaml==6.0.5
    # via
    #   -r environment/lock/extras.in
    #   huggingface-hub
    #   kernels
    #   lm-format-enforcer
    #   transformers
pyzmq==27.3.0
    # via -r environment/lock/extras.in
referencing==0.37.0
    # via
    #   jsonschema
    #   jsonschema-specifications
regex==2026.12.28
    # via
    #   -r environment/lock/extras.in
    #   tiktoken
    #   transformers
requests==2.34.2
    # via
    #   -r environment/lock/extras.in
    #   mistral-common
    #   opentelemetry-exporter-http-transport
    #   opentelemetry-exporter-otlp-proto-http
    #   tiktoken
rich==15.0.0
    # via typer
rpds-py==2026.12.2
    # via
    #   jsonschema
    #   referencing
safetensors==0.8.0
    # via
    #   -r environment/lock/extras.in
    #   transformers
scipy==1.18.1
    # via -r environment/lock/extras.in
sentencepiece==0.2.3
    # via -r environment/lock/extras.in
setproctitle==1.3.8
    # via -r environment/lock/extras.in
setuptools==84.2.1
    # via
    #   model-hosting-container-standards
    #   torch
shellingham==1.5.4
    # via typer
six==1.17.0
    # via -r environment/lock/extras.in
sniffio==1.3.1
    # via
    #   anthropic
    #   openai
sse-starlette==4.0.4
    # via mcp
starlette==1.11.2
    # via
    #   -r environment/lock/extras.in
    #   fastapi
    #   mcp
    #   model-hosting-container-standards
    #   prometheus-fastapi-instrumentator
    #   sse-starlette
supervisor==4.3.0
    # via model-hosting-container-standards
sympy==1.14.0
    # via torch
tblib==3.2.2
    # via -r environment/lock/extras.in
tiktoken==0.14.0
    # via
    #   -r environment/lock/extras.in
    #   mistral-common
tokenizers==0.23.3
    # via transformers
tomlkit==0.15.3
    # via kernels
torch==2.16.0+cpu
    # via
    #   -r environment/lock/extras.in
    #   compressed-tensors
    #   xgrammar
tqdm==4.70.2
    # via
    #   -r environment/lock/extras.in
    #   huggingface-hub
    #   transformers
transformers==5.27.1
    # via
    #   -r environment/lock/extras.in
    #   compressed-tensors
    #   xgrammar
triton==3.9.0
    # via xgrammar
truststore==0.10.5
    # via
    #   httpcore2
    #   httpx2
typer==0.30.1
    # via transformers
typing-extensions==4.16.0
    # via
    #   -r environment/lock/extras.in
    #   aiohttp
    #   aiosignal
    #   anthropic
    #   anyio
    #   apache-tvm-ffi
    #   fastapi
    #   grpcio
    #   httpx2
    #   huggingface-hub
    #   mcp
    #   mcp-types
    #   openai
    #   opentelemetry-api
    #   opentelemetry-exporter-otlp-proto-grpc
    #   opentelemetry-exporter-otlp-proto-http
    #   opentelemetry-sdk
    #   opentelemetry-semantic-conventions
    #   pydantic
    #   pydantic-core
    #   pydantic-extra-types
    #   pytest-asyncio
    #   referencing
    #   starlette
    #   torch
    #   typing-inspection
    #   xgrammar
typing-inspection==0.4.5
    # via
    #   fastapi
    #   mcp
    #   pydantic
urllib3==2.8.1
    # via requests
uvicorn==0.58.0
    # via mcp
uvloop==0.24.0
    # via -r environment/lock/extras.in
watchfiles==1.3.0
    # via -r environment/lock/extras.in
xgrammar==0.2.9
    # via -r environment/lock/extras.in
yarl==1.25.1
    # via aiohttp
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cpu -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

# Copy pristine vLLM package to root-only /opt/vllm-orig for live baseline calibration in verifier.
COPY --from=source /src/repo/vllm/ /opt/vllm-orig/vllm/
# Copy full non-shallow git checkout to agent workspace.
COPY --from=source /src/repo/ /workspace/vllm/
WORKDIR /workspace/vllm

# Install public development sanity harness under /bench (distinct from hidden verifier traces).
RUN <<'BENCH_INSTALL_EOF'
set -eu
mkdir -p /bench
cat > /bench/public_bench.py <<'PUBLIC_BENCH_EOF'
#!/usr/bin/env python3
"""Public development sanity harness for vllm-prefix-cache-eviction-and-scheduling.

Runs two public multi-tenant traces (distinct from the five hidden evaluation traces)
plus core BlockPool/KVCacheEvent/work-conservation invariant checks against /workspace/vllm.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import random
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVEventsConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_events import AllBlocksCleared, BlockRemoved, BlockStored
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
    maybe_convert_block_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager


def _make_prefix(tag: int, n_blocks: int, bs: int) -> list[int]:
    toks: list[int] = []
    for b in range(n_blocks):
        base = 200 + ((tag * 149 + b * 23) % 25000)
        toks.extend(base + (j % 16) for j in range(bs))
    return toks


def _make_suffix(idx: int, n_blocks: int, tail: int, bs: int) -> list[int]:
    toks = _make_prefix(50000 + idx * 11, n_blocks, bs)
    toks.extend(27000 + ((idx * 37 + j) % 800) for j in range(tail))
    return toks


def _build_public_traces() -> list[dict[str, Any]]:
    B = 16
    # Public trace 1: shared system prompts + one-shot scans (distinct from hidden traces)
    rng = random.Random(9001)
    prompts = [_make_prefix(1000 + i, 12, B) for i in range(5)]
    reqs1 = []
    step = 0
    for idx in range(80):
        if rng.random() < 0.50:
            toks = _make_suffix(idx, rng.randint(6, 9), 4, B)
        else:
            p = rng.choices(range(5), weights=[5, 4, 3, 2, 1], k=1)[0]
            toks = list(prompts[p]) + _make_suffix(idx, 0, 4, B)
        reqs1.append({"req_id": f"pub1_{idx:03d}", "arrival_step": step, "prompt_token_ids": toks, "max_tokens": 2})
        step += 2

    # Public trace 2: interleaved multi-tenant burst queue (distinct from hidden traces)
    tenants = [_make_prefix(2000 + t, 10, B) for t in range(4)]
    reqs2 = []
    idx = 0
    for burst in range(4):
        arr = burst * 28
        for rep in range(3):
            for t in range(4):
                tid = (t + burst) % 4
                toks = list(tenants[tid]) + _make_suffix(idx + 500, 1, 4, B)
                reqs2.append({"req_id": f"pub2_{idx:03d}", "arrival_step": arr, "prompt_token_ids": toks, "max_tokens": 2})
                idx += 1

    return [
        {"name": "pub_scan_resistance", "block_size": B, "num_gpu_blocks": 52, "max_num_seqs": 4, "max_num_batched_tokens": 512, "requests": reqs1},
        {"name": "pub_burst_coalescing", "block_size": B, "num_gpu_blocks": 30, "max_num_seqs": 2, "max_num_batched_tokens": 256, "requests": reqs2},
    ]


def _run_public_trace(trace: dict[str, Any], model_dir: str) -> dict[str, Any]:
    B = trace["block_size"]
    mc = ModelConfig(model=model_dir, dtype="float32", seed=42, skip_tokenizer_init=True, max_model_len=2048)
    sc = SchedulerConfig(
        max_num_seqs=trace["max_num_seqs"],
        max_num_batched_tokens=trace["max_num_batched_tokens"],
        max_model_len=2048,
        enable_chunked_prefill=True,
        async_scheduling=False,
        watermark=0.0,
        is_encoder_decoder=False,
    )
    cc = CacheConfig(block_size=B, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=True)
    cc.num_gpu_blocks = trace["num_gpu_blocks"]
    vc = VllmConfig(
        model_config=mc,
        scheduler_config=sc,
        cache_config=cc,
        parallel_config=ParallelConfig(pipeline_parallel_size=1),
        device_config=DeviceConfig("cpu"),
        kv_events_config=KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
    )
    layer_cfg = FullAttentionManager.layer_config(AttentionSpec(block_size=B, num_kv_heads=1, head_size=1, dtype=torch.float32))
    kv_cfg = KVCacheConfig(
        num_blocks=trace["num_gpu_blocks"],
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup({"layer": layer_cfg.spec}, layer_cfg.manager_config, B, False)],
    )
    sched = Scheduler(vllm_config=vc, kv_cache_config=kv_cfg, structured_output_manager=StructuredOutputManager(vc), block_size=B, collect_stats=True)
    pool = sched.kv_cache_manager.block_pool
    hasher = get_request_block_hasher(B, sha256)

    by_step = defaultdict(list)
    for r in trace["requests"]:
        by_step[r["arrival_step"]].append(r)

    req_objs: dict[str, Request] = {}
    first_sched: dict[str, int] = {}
    arrival_of: dict[str, int] = {}
    total_sched = 0
    total_dec_m1 = sum(r["max_tokens"] - 1 for r in trace["requests"])
    step_ms: list[float] = []
    step = 0
    finished = 0
    next_tok = 5000
    while finished < len(trace["requests"]):
        for spec in by_step.get(step, ()):
            req = Request(
                request_id=spec["req_id"],
                prompt_token_ids=list(spec["prompt_token_ids"]),
                sampling_params=SamplingParams(max_tokens=spec["max_tokens"], ignore_eos=True),
                pooling_params=None,
                block_hasher=hasher,
                arrival_time=float(step),
            )
            req_objs[req.request_id] = req
            arrival_of[req.request_id] = step
            sched.add_request(req)

        t0 = time.perf_counter()
        out = sched.schedule()
        t1 = time.perf_counter()
        step_ms.append((t1 - t0) * 1000.0)
        for rid, ntok in out.num_scheduled_tokens.items():
            total_sched += ntok
            first_sched.setdefault(rid, step)
        req_ids = list(out.num_scheduled_tokens.keys())
        sampled = []
        for rid in req_ids:
            req = req_objs[rid]
            if req.num_computed_tokens >= req.num_tokens:
                next_tok = 5000 + ((next_tok + 1) % 20000)
                sampled.append([next_tok])
            else:
                sampled.append([])
        if req_ids:
            sched.update_from_output(out, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled))
        pool.take_events()
        finished = sum(1 for r in req_objs.values() if r.is_finished())
        step += 1

    assert pool.get_num_free_blocks() == trace["num_gpu_blocks"] - 1, "free block leak"
    waits = sorted(first_sched[r["req_id"]] - arrival_of[r["req_id"]] for r in trace["requests"])
    p99 = waits[min(len(waits) - 1, int(math.ceil(0.99 * len(waits))) - 1)]
    return {
        "name": trace["name"],
        "recomputed_prefill_tokens": total_sched - total_dec_m1,
        "wait_p99": p99,
        "wait_max": waits[-1],
        "median_step_ms": round(statistics.median(step_ms), 3),
    }


def _check_pool_contracts() -> None:
    B = 16
    hasher = get_request_block_hasher(B, sha256)
    pool = BlockPool(num_gpu_blocks=7, enable_caching=True, hash_block_size=B, enable_kv_cache_events=True)
    b1 = pool.get_new_blocks(2)
    b2 = pool.get_new_blocks(2)
    b3 = pool.get_new_blocks(2)
    assert [b.block_id for b in b1] == sorted(b.block_id for b in b1)
    for idx, (blks, tag) in enumerate(((b1, 1), (b2, 2), (b3, 3))):
        req = Request(f"c{idx}", prompt_token_ids=_make_prefix(900 + tag, 2, B), sampling_params=SamplingParams(max_tokens=1), pooling_params=None, block_hasher=hasher)
        pool.cache_full_blocks(req, blks, 0, 2, B, 0)
    pool.touch(b3)
    pool.free_blocks(reversed(b3))
    pool.free_blocks(reversed(b1))
    pool.free_blocks(reversed(b2))
    pool.free_blocks(reversed(b3))
    pool.take_events()
    pool.deprioritize_blocks(b3)
    got = pool.get_new_blocks(2)
    assert {b.block_id for b in got} == {b.block_id for b in b3}, "deprioritize_blocks failed"
    evs = pool.take_events()
    assert sum(len(e.block_hashes) for e in evs if isinstance(e, BlockRemoved)) == 2, "missing BlockRemoved"
    fired: list[int] = []
    pool.unpin_blocks(got, on_reuse=lambda blk: fired.append(blk.block_id))
    assert pool.reset_prefix_cache() is True
    assert set(fired) == {b.block_id for b in got}, "unpin on_reuse not fired on reset"
    assert any(isinstance(e, AllBlocksCleared) for e in pool.take_events()), "missing AllBlocksCleared"


def main() -> int:
    init_none_hash(sha256)
    _check_pool_contracts()
    with tempfile.TemporaryDirectory(prefix="vllm-pub-bench-") as td:
        mdir = Path(td) / "tiny-opt"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps({
            "architectures": ["OPTForCausalLM"], "model_type": "opt",
            "hidden_size": 128, "ffn_dim": 256, "num_attention_heads": 4,
            "num_hidden_layers": 1, "vocab_size": 32000,
            "max_position_embeddings": 2048, "word_embed_proj_dim": 128,
            "do_layer_norm_before": True, "torch_dtype": "float32",
        }))
        print("Public pool contract checks: OK")
        for tr in _build_public_traces():
            res = _run_public_trace(tr, str(mdir))
            print(
                f"  {res['name']:24s} recomputed_prefill={res['recomputed_prefill_tokens']:6d} "
                f"wait_p99={res['wait_p99']:2d} wait_max={res['wait_max']:2d} "
                f"median_step_ms={res['median_step_ms']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PUBLIC_BENCH_EOF
cat > /bench/run_public.sh <<'RUN_PUBLIC_EOF'
#!/usr/bin/env bash
set -euo pipefail
CUDA_VISIBLE_DEVICES="" PYTHONPATH=/workspace/vllm HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_TARGET_DEVICE=cpu exec /usr/local/bin/python3 -I /bench/public_bench.py "$@"
RUN_PUBLIC_EOF
chown -R root:root /bench
chmod 755 /bench /bench/run_public.sh
chmod 644 /bench/public_bench.py
BENCH_INSTALL_EOF

# Lock down system site-packages and /opt/vllm-orig as root-only, hand only workdir to non-root agent.
# Provide minimal PEP-566 dist-info metadata for vllm so importlib.metadata.version("vllm")
# succeeds offline on x86_64 CPU runners without triggering PackageNotFoundError in triton_utils.
RUN mkdir -p /usr/local/lib/python3.12/site-packages/vllm-0.1.0.dist-info \
 && printf 'Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n' \
      > /usr/local/lib/python3.12/site-packages/vllm-0.1.0.dist-info/METADATA \
 && chown -R root:root /usr/local/lib/python3.12/site-packages /opt/vllm-orig \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages \
 && chmod 700 /opt/vllm-orig \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/vllm

ENV CUDA_VISIBLE_DEVICES="" \
    PYTHONPATH=/workspace/vllm \
    HF_HUB_OFFLINE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_TARGET_DEVICE=cpu

LABEL ai.infra.bench.repository=vllm-project/vllm \
      ai.infra.bench.base-commit=15ed2a49b51113cbb94e5f10b1c2ad35ef31a034 \
      ai.infra.bench.dependency-cutoff=2026-12-27T15:38:06Z \
      ai.infra.bench.requirements-sha256=0c9465e85396993d1f31301f0b133e3da4b0da6e02020095960f6404f1567290

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
