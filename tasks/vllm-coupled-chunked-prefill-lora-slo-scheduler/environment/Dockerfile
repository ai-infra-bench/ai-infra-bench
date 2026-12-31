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
FROM python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af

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
"""Public development sanity harness for vllm-coupled-chunked-prefill-lora-slo-scheduler.

Runs two public LoRA + chunked-prefill + SLO sanity traces (distinct from the five
hidden evaluation traces) plus basic FCFS/non-LoRA contract checks against /workspace/vllm.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

_EOS_TOK = 31999


def _make_prompt(seed_tag: int, length: int) -> list[int]:
    return [100 + ((seed_tag * 73 + i * 11) % 28000) for i in range(length)]


def _build_scheduler(
    model_dir: str,
    *,
    block_size: int,
    num_gpu_blocks: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    max_loras: int | None,
    policy: str = "fcfs",
) -> Scheduler:
    mc = ModelConfig(
        model=model_dir,
        dtype="float32",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=2048,
    )
    sc = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        enable_chunked_prefill=True,
        async_scheduling=False,
        watermark=0.0,
        is_encoder_decoder=False,
        policy=policy,
    )
    cc = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    cc.num_gpu_blocks = num_gpu_blocks
    lc = LoRAConfig(max_loras=max_loras, max_lora_rank=16) if max_loras else None
    vc = VllmConfig(
        model_config=mc,
        scheduler_config=sc,
        cache_config=cc,
        lora_config=lc,
        parallel_config=ParallelConfig(pipeline_parallel_size=1),
        device_config=DeviceConfig("cpu"),
    )
    layer_cfg = FullAttentionManager.layer_config(
        AttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    )
    kv_cfg = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup({"layer": layer_cfg.spec}, layer_cfg.manager_config, block_size, False)],
    )
    return Scheduler(
        vllm_config=vc,
        kv_cache_config=kv_cfg,
        structured_output_manager=StructuredOutputManager(vc),
        block_size=block_size,
        collect_stats=True,
    )


def _build_public_traces() -> list[dict[str, Any]]:
    reqs1 = []
    idx = 0
    for rnd in range(4):
        for lid in range(1, 5):
            reqs1.append({
                "req_id": f"pub_lt_{idx:02d}",
                "arrival_step": rnd,
                "prompt_len": 96 + (idx % 3) * 32,
                "output_len": 3,
                "lora_id": lid,
                "priority": 0,
                "ttft_slo": 140.0,
                "tpot_slo": 30.0,
                "w_ttft": 1.5,
                "w_tpot": 1.0,
                "w_lat": 1.0,
            })
            idx += 1

    reqs2 = []
    idx = 0
    for b in range(2):
        reqs2.append({
            "req_id": f"pub_blk_{idx:02d}",
            "arrival_step": 0,
            "prompt_len": 1024,
            "output_len": 3,
            "lora_id": b + 3,
            "priority": 8,
            "ttft_slo": 380.0,
            "tpot_slo": 50.0,
            "w_ttft": 0.5,
            "w_tpot": 0.5,
            "w_lat": 0.8,
        })
        idx += 1
    for s in range(4):
        reqs2.append({
            "req_id": f"pub_int_{idx:02d}",
            "arrival_step": 1,
            "prompt_len": 64,
            "output_len": 3,
            "lora_id": (s % 2) + 1,
            "priority": -1,
            "ttft_slo": 60.0,
            "tpot_slo": 20.0,
            "w_ttft": 3.5,
            "w_tpot": 2.0,
            "w_lat": 1.3,
        })
        idx += 1

    return [
        {
            "name": "pub_lora_interleave",
            "block_size": 16,
            "num_gpu_blocks": 160,
            "max_num_seqs": 4,
            "max_num_batched_tokens": 512,
            "max_loras": 2,
            "base_step_ms": 4.0,
            "tok_ms": 0.04,
            "swap_ms": 45.0,
            "w_swap": 100.0,
            "requests": reqs1,
        },
        {
            "name": "pub_short_vs_bulk",
            "block_size": 16,
            "num_gpu_blocks": 240,
            "max_num_seqs": 6,
            "max_num_batched_tokens": 512,
            "max_loras": 2,
            "base_step_ms": 4.0,
            "tok_ms": 0.04,
            "swap_ms": 45.0,
            "w_swap": 100.0,
            "requests": reqs2,
        },
    ]


def _run_trace(trace: dict[str, Any], model_dir: str) -> dict[str, Any]:
    sched = _build_scheduler(
        model_dir,
        block_size=trace["block_size"],
        num_gpu_blocks=trace["num_gpu_blocks"],
        max_num_seqs=trace["max_num_seqs"],
        max_num_batched_tokens=trace["max_num_batched_tokens"],
        max_loras=trace["max_loras"],
    )
    by_step = defaultdict(list)
    for r in trace["requests"]:
        by_step[r["arrival_step"]].append(r)

    req_objs: dict[str, Request] = {}
    spec_of: dict[str, dict[str, Any]] = {}
    arr_ms: dict[str, float] = {}
    gen_cnt: dict[str, int] = defaultdict(int)
    ttft_ms: dict[str, float] = {}
    last_dec_ms: dict[str, float] = {}
    tpot_ex: dict[str, float] = defaultdict(float)
    comp_ms: dict[str, float] = {}

    t_ms = 0.0
    prev_loras: set[int] = set()
    total_swaps = 0
    step_ms: list[float] = []
    step = 0
    finished = 0
    total = len(trace["requests"])

    while finished < total and step <= 1000:
        for idx, spec in enumerate(by_step.get(step, ())):
            lid = int(spec["lora_id"])
            lr = LoRARequest(f"adapter_{lid}", lid, f"/tmp/lora_{lid}") if lid > 0 else None
            req = Request(
                request_id=spec["req_id"],
                prompt_token_ids=_make_prompt(step * 100 + idx, spec["prompt_len"]),
                sampling_params=SamplingParams(max_tokens=256, ignore_eos=False, stop_token_ids=[_EOS_TOK]),
                pooling_params=None,
                lora_request=lr,
                priority=int(spec["priority"]),
                arrival_time=float(step),
            )
            req_objs[req.request_id] = req
            spec_of[req.request_id] = spec
            arr_ms[req.request_id] = t_ms
            sched.add_request(req)

        t0 = time.perf_counter()
        out = sched.schedule()
        t1 = time.perf_counter()
        step_ms.append((t1 - t0) * 1000.0)

        sum_tok = sum(out.num_scheduled_tokens.values())
        assert sum_tok <= trace["max_num_batched_tokens"]
        active_l = {
            req_objs[rid].lora_request.lora_int_id
            for rid, n in out.num_scheduled_tokens.items()
            if n > 0 and req_objs[rid].lora_request is not None
        }
        assert len(active_l) <= trace["max_loras"]
        if sum_tok > 0:
            sw = len(active_l - prev_loras)
            total_swaps += sw
            t_ms += trace["base_step_ms"] + trace["tok_ms"] * sum_tok + trace["swap_ms"] * sw
            prev_loras = active_l

        req_ids = list(out.num_scheduled_tokens.keys())
        sampled = []
        for rid in req_ids:
            req = req_objs[rid]
            if req.num_computed_tokens >= req.num_tokens:
                gen_cnt[rid] += 1
                if gen_cnt[rid] == 1:
                    ttft_ms[rid] = t_ms - arr_ms[rid]
                    last_dec_ms[rid] = t_ms
                else:
                    tpot_ex[rid] += max(0.0, (t_ms - last_dec_ms[rid]) - spec_of[rid]["tpot_slo"])
                    last_dec_ms[rid] = t_ms
                if gen_cnt[rid] >= spec_of[rid]["output_len"]:
                    sampled.append([_EOS_TOK])
                else:
                    sampled.append([30100 + gen_cnt[rid]])
            else:
                sampled.append([])
        if req_ids:
            sched.update_from_output(out, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled))
        for rid, req in req_objs.items():
            if rid not in comp_ms and req.is_finished():
                comp_ms[rid] = t_ms - arr_ms[rid]
        finished = len(comp_ms)
        step += 1

    assert finished == total, f"unfinished {finished}/{total}"
    cost = trace["w_swap"] * total_swaps
    for rid, spec in spec_of.items():
        cost += spec["w_ttft"] * max(0.0, ttft_ms[rid] - spec["ttft_slo"])
        cost += spec["w_tpot"] * tpot_ex[rid]
        cost += spec["w_lat"] * comp_ms[rid]
    return {
        "name": trace["name"],
        "cost": round(cost, 1),
        "swaps": total_swaps,
        "median_step_ms": round(statistics.median(step_ms), 3),
    }


def _check_plain_contract(model_dir: str) -> None:
    sched = _build_scheduler(
        model_dir,
        block_size=16,
        num_gpu_blocks=64,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        max_loras=None,
    )
    req = Request(
        request_id="plain_0",
        prompt_token_ids=_make_prompt(7, 32),
        sampling_params=SamplingParams(max_tokens=16, ignore_eos=False, stop_token_ids=[_EOS_TOK]),
        pooling_params=None,
        arrival_time=0.0,
    )
    sched.add_request(req)
    out = sched.schedule()
    assert out.num_scheduled_tokens == {"plain_0": 32}
    sched.update_from_output(out, ModelRunnerOutput(req_ids=["plain_0"], sampled_token_ids=[[_EOS_TOK]]))
    assert req.is_finished()


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="vllm-lora-pub-") as td:
        mdir = Path(td) / "tiny-opt"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps({
            "architectures": ["OPTForCausalLM"], "model_type": "opt",
            "hidden_size": 128, "ffn_dim": 256, "num_attention_heads": 4,
            "num_hidden_layers": 1, "vocab_size": 32000,
            "max_position_embeddings": 2048, "word_embed_proj_dim": 128,
            "do_layer_norm_before": True, "torch_dtype": "float32",
        }))
        _check_plain_contract(str(mdir))
        print("Public plain non-LoRA contract check: OK")
        for tr in _build_public_traces():
            res = _run_trace(tr, str(mdir))
            print(
                f"  {res['name']:22s} cost={res['cost']:8.1f} swaps={res['swaps']:2d} "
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
