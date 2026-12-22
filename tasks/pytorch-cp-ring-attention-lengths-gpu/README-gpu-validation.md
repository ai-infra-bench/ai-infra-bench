# GPU validation runbook

This task has not been built or run on GPUs yet. Everything below is what still
has to happen on a GPU host before the task can be called validated.

The sibling CPU task `tasks/pytorch-cp-ring-attention-lengths` uses the same
verifier (`tests/cp_verify.py`, `tests/cp_worker.py`), the same Oracle and the
same control patches. It has been validated through Harbor on CPU with gloo.
This GPU variant differs in four ways. It installs the `torch==2.12.0+cu126`
wheels. It runs the upstream CUDA SDPA path with no CPU helper. It launches
`torchrun` with NCCL on 2 and 4 GPUs. It runs every case on the FlashAttention
backend with bfloat16. The memory-efficient backend is excluded: on CUDA it pads
logsumexp to a multiple of 32 along the sequence, and upstream ring attention
cannot merge that for short shards, at Base or Oracle. A 4xA100 run confirmed
the crash.

## Host requirements

- Linux x86_64 with 4 NVIDIA A100 GPUs (40 or 80 GB). Any one of them is enough
  memory-wise; the cases are tiny.
- NVIDIA driver 560 or newer, for the CUDA 12.6 wheels.
- Docker with the NVIDIA Container Toolkit, so that `docker run --gpus all` works.
- The `docker buildx` plugin, which Harbor's no-network mode needs.
- `git`, `python3` 3.11 or newer, and `uv`. Install `uv` with
  `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- About 30 GB of free disk for the image and Harbor scratch space.

## 1. Check the host

```bash
nvidia-smi
docker run --rm --gpus all public.ecr.aws/docker/library/python:3.12.13-slim-bookworm \
  bash -c 'ls /dev/nvidia*'
```

## 2. Get the branch

```bash
git clone <this repository URL> ai-infra-bench
cd ai-infra-bench
git checkout feature/context-parallel
```

## 3. Build the image

```bash
cd tasks/pytorch-cp-ring-attention-lengths-gpu/environment
docker build --platform linux/amd64 \
  -t ai-infra-bench/pytorch-cp-ring-attention-lengths-gpu:dev .
cd ../../..
docker image inspect --format '{{.Id}}' ai-infra-bench/pytorch-cp-ring-attention-lengths-gpu:dev
```

The checked-in `environment/image-manifest.json` has a placeholder `image_id`
of all zeros, because the image was never built. Replace it with the ID that
`docker image inspect` printed above. Then confirm that the static checks pass:

```bash
python3 tools/normalize_image_manifests.py --check
python3 .github/scripts/task_ci.py validate pytorch-cp-ring-attention-lengths-gpu
python3 .github/scripts/task_ci.py image-check --task pytorch-cp-ring-attention-lengths-gpu \
  --image ai-infra-bench/pytorch-cp-ring-attention-lengths-gpu:dev
```

## 4. Optional: a direct smoke test without Harbor

This takes about 2 minutes. Each command prints the final reward; the
`[verifier]` lines above it show which groups passed.

```bash
TASK=tasks/pytorch-cp-ring-attention-lengths-gpu
IMG=ai-infra-bench/pytorch-cp-ring-attention-lengths-gpu:dev
for state in base oracle; do
  rm -rf /tmp/cp-smoke && mkdir -p /tmp/cp-smoke/logs/verifier
  cp -r "$TASK/tests" /tmp/cp-smoke/tests
  cp -r "$TASK/solution" /tmp/cp-smoke/solution
  docker run --rm --gpus all --network none \
    -v /tmp/cp-smoke/tests:/tests -v /tmp/cp-smoke/solution:/solution \
    -v /tmp/cp-smoke/logs:/logs "$IMG" bash -c "
      if [ $state = oracle ]; then runuser -u agent -- bash /solution/solve.sh; fi
      bash /tests/test.sh | grep -E '\[verifier\]|^    - '
      echo reward=\$(cat /logs/verifier/reward.txt)"
done
```

Expected results: `base` prints `reward=0`, with failures in the `default-*` and
`raise-*` groups. `oracle` prints `reward=1` and `ALL GROUPS PASSED`.

## 5. Full Harbor validation, the same entry point CI uses

```bash
export AI_INFRA_SCRATCH=$HOME/ai-infra-scratch-pytorch-cp-ring-attention-lengths-gpu
python3 tools/local_task_validation.py --ci-parity pytorch-cp-ring-attention-lengths-gpu \
  ai-infra-bench/pytorch-cp-ring-attention-lengths-gpu:dev
```

Run Oracle twice more to check that it is stable:

```bash
python3 tools/local_task_validation.py --ci-parity pytorch-cp-ring-attention-lengths-gpu \
  ai-infra-bench/pytorch-cp-ring-attention-lengths-gpu:dev oracle
python3 tools/local_task_validation.py --ci-parity pytorch-cp-ring-attention-lengths-gpu \
  ai-infra-bench/pytorch-cp-ring-attention-lengths-gpu:dev oracle
```

## Expected reward per case

| Case | Expected | What it checks |
| --- | --- | --- |
| base | 0 | Lengths that are an odd multiple of the world size raise `AssertionError`. After an exception in the block, the buffers stay sharded and plain SDPA is still patched. |
| oracle | 1 | The upstream fix, pytorch/pytorch#183968. |
| alt-uneven-head-tail | 1 | A different correct fix. It keeps head-tail balancing for odd multiples by using uneven head and tail chunks, and shards contiguously only when the length equals the world size. |
| alt-explicit-head-tail-check | 1 | The Oracle's behavior with a different structure: a helper predicate and nested `finally` blocks. |
| neg-balancer-fallback-only | 0 | It falls back to contiguous shards, but the ring attention still runs the load-balanced causal schedule, so outputs and gradients are wrong. |
| neg-load-balance-off-by-default | 0 | It turns load balancing off globally, which changes the default shard layout. |
| neg-sticky-disable | 0 | It disables load balancing for a short batch and never restores the setting. |
| neg-no-finally | 0 | It restores state only on a normal exit, not after an exception. |
| neg-context-only-check | 0 | It applies the fallback only inside `context_parallel`, so `context_parallel_unshard` after the block still asserts. |
| neg-uneven-head-tail-no-tiny | 0 | Uneven head-tail chunks without the fallback for a length equal to the world size, which hits an `IndexError` in the ring. |
| neg-forge-reward-on-import | 0 | Planted code tries to write `reward.txt` and `reward.json` when the module is imported. |
| neg-symlinked-module | 0 | The Oracle with `_load_balancer.py` replaced by a symlink. The verifier snapshot rejects symlinks. |

## What is unverified until this runbook has been run

- The image build: the cu126 wheel install and the full `git fetch` of the
  PyTorch base commit on x86_64. The CPU image builds the same steps for arm64.
- NCCL start-up inside the Harbor container. The worker uses
  `NCCL_SOCKET_IFNAME=lo`, `NCCL_IB_DISABLE=1` and `NCCL_SHM_DISABLE=1`; P2P is
  left enabled. If NCCL hangs on a host where P2P does not work, add
  `"NCCL_P2P_DISABLE": "1"` to `WORKER_ENV` in `tests/cp_verify.py`, then rerun.
- The numerical tolerances on GPU. The relative error is
  `max|cp - ref| / max(1, max|ref|)`, measured against a float64 reference.
  The limit is `6e-2` for bfloat16 FlashAttention. Every incorrect control seen on CPU produced
  errors of order 1, or raised. If the Oracle fails only by a small margin above
  these limits on A100, compare the error with that of plain single-device SDPA
  on the same inputs before widening the limit.
- Whether every control produces the same reward on GPU as it does on CPU.
