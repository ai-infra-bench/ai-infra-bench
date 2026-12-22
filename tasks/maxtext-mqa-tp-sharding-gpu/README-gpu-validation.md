# GPU validation: maxtext-mqa-tp-sharding-gpu

This task is the GPU twin of `tasks/maxtext-mqa-tp-sharding`. Its instruction, verifier, oracle and
control patches are the same, apart from the hardware paragraph of the instruction and one line of
`tests/test.sh` (`MAXTEXT_VERIFIER_PLATFORM=gpu`). The verifier runs every case on four real GPUs
instead of four simulated CPU devices. Single-device references run on one GPU, with
`CUDA_VISIBLE_DEVICES=0`.

The CUDA image has not been built or run yet. `environment/image-manifest.json` therefore records
no retained `image_id`. Fill it in after the first build (step 3).

## Hardware and host requirements

- One Linux x86_64 machine with 4x NVIDIA A100 (40 GB or 80 GB), which is the CI runner class.
  Each case uses well under 1 GB of GPU memory, so A100 is chosen only to match CI. Any 4 GPUs of
  compute capability 8.0 or higher would run it. The verifier does not use FP8.
- NVIDIA driver 550 or newer. The image uses JAX's CUDA 12.9 wheels (`jax[cuda12]==0.12.1`).
- Docker with the NVIDIA Container Toolkit (`docker run --gpus all` must work), plus the buildx plugin.
- Python 3.11 or newer on the host, and `uv` for `uvx` (Harbor 0.22.0 is fetched with `uvx`).
- About 15 GB of free disk for the image.

## Commands on a fresh box

```bash
# 0. Sanity check: four GPUs visible to Docker.
docker run --rm --gpus all nvidia/cuda:12.9.1-base-ubuntu24.04 nvidia-smi -L

# 1. Clone the repository at the commit under test.
git clone https://github.com/ai-infra-bench/ai-infra-bench.git
cd ai-infra-bench
git checkout <commit-or-branch-with-this-task>

# 2. Static checks.
python3 .github/scripts/task_ci.py validate maxtext-mqa-tp-sharding-gpu

# 3. Build the image (linux/amd64) from the task's environment directory.
docker build --platform linux/amd64 \
  -t ai-infra-bench/maxtext-mqa-tp-sharding-gpu:local \
  tasks/maxtext-mqa-tp-sharding-gpu/environment
docker image inspect --format '{{.Id}}' ai-infra-bench/maxtext-mqa-tp-sharding-gpu:local
#    Record this ID as image_id in environment/image-manifest.json, then:
python3 tools/normalize_image_manifests.py --check

# 4. Optional smoke test: JAX sees four GPUs inside the image.
docker run --rm --gpus all ai-infra-bench/maxtext-mqa-tp-sharding-gpu:local \
  python -c 'import jax; print(jax.devices())'

# 5. Full validation (Base, Oracle and every control) through Harbor, with CI resource limits.
python3 tools/local_task_validation.py --ci-parity \
  maxtext-mqa-tp-sharding-gpu ai-infra-bench/maxtext-mqa-tp-sharding-gpu:local

# 6. Rerun the Oracle twice more to check for flakiness.
python3 tools/local_task_validation.py --ci-parity \
  maxtext-mqa-tp-sharding-gpu ai-infra-bench/maxtext-mqa-tp-sharding-gpu:local oracle
python3 tools/local_task_validation.py --ci-parity \
  maxtext-mqa-tp-sharding-gpu ai-infra-bench/maxtext-mqa-tp-sharding-gpu:local oracle
```

The verifier takes about 5 to 10 minutes per case, most of it JAX compilation. If Harbor cannot see
the GPUs, check that `gpus = 4` in `task.toml` reaches Docker as a GPU request (Harbor
0.22 or newer) and that the NVIDIA runtime is the default, or is selected for these containers.

## Expected rewards

| Case | Applied to | Expected reward | Why |
| --- | --- | --- | --- |
| base | base | 0 | MQA fails the K/V head check; decode fails on the mask's head axis; flash MQA fails in XLA; indivisible GQA gives XLA errors in prefill/decode |
| oracle | base | 1 | upstream AI-Hypercomputer/maxtext#6258 |
| alt-size-one-dims-replicated | base | 1 | a different fix: size-1 dims are never sharded in the constraint helpers, plus an MQA exemption, a cache-time check and a flash head-spec helper |
| neg-skip-kv-head-check-for-mqa | base | 0 | the check is skipped, but the K/V kernel is still split |
| neg-replicate-mqa-kv-kernel-only | oracle | 0 | activations, the cache, the mask and flash are untouched |
| neg-mqa-train-path-only | oracle | 0 | inference paths are untouched |
| neg-mask-head-sharding-kept | oracle | 0 | MHA/GQA/MQA decode still shards the mask's size-1 head axis |
| neg-quantized-cache-axis-lookup | oracle | 0 | the int8 KV cache cannot find its heads axis for MQA |
| neg-mqa-weights-sharding-kept | oracle | 0 | MQA prefill/decode still shard the size-1 K/V head axis of the weights |
| neg-no-kv-check-before-cache | oracle | 0 | indivisible GQA in prefill/decode fails with an XLA error, not a ValueError |
| neg-mqa-drops-tensor-parallelism | oracle | 0 | numerics match, but the query/out projections are no longer split over tensor |
| neg-flash-replicates-indivisible-gqa | oracle | 0 | flash silently mispairs query and K/V heads for GQA instead of refusing |
| neg-flash-path-unfixed | oracle | 0 | flash MQA still fails |
| neg-spoof-reward-and-exit | base | 0 | the candidate process cannot write rewards |
| neg-planted-sitecustomize | base | 0 | the trusted verifier runs isolated (`python -I`) |

GPU-specific notes:

- Every comparison is against a float64 reference or a single-GPU run. The harness sets
  `JAX_DEFAULT_MATMUL_PRECISION=highest`, `NVIDIA_TF32_OVERRIDE=0` and
  `matmul_precision=highest`, so A100 TF32 does not loosen float32 results. If the pre-training
  comparison (`learning/raw_grad_norm` within 1e-4 relative) turns out to be flaky on GPU, record the
  observed spread before changing any tolerance.
- Sharded runs use real NCCL collectives across the four GPUs. This is what the CPU task cannot
  exercise.
