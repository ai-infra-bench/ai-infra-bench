# GPU validation (transformers-fsdp-train-parity-gpu)

This task is the CUDA/NCCL variant of `tasks/transformers-fsdp-train-parity`. It shares that
task's instruction contract, Oracle, validation controls, harness and verifier; only
`tests/verifier_config.json` (device `cuda`, NCCL settings, two extra mixed-precision
scenarios), the PyTorch build (`torch==2.15.0+cu132`) and the GPU request (`gpus = 4`,
`gpu_types = ["A100"]`) differ. The CUDA image has not been built yet, so
`environment/image-manifest.json` does not exist and `task_ci.py validate` reports it missing
until step 3 below writes it.

## Machine

- Linux x86_64 with 4 NVIDIA GPUs (A100 is the CI target; any sm_80+ GPU should work),
  NVIDIA driver R580 or newer (the wheels use CUDA 13.2), Docker Engine with Buildx and
  Compose v2, and the NVIDIA Container Toolkit (`docker run --gpus all` must work).
- On vast.ai pick a **VM** instance, not a regular (container) instance: Harbor starts its own
  containers, so it needs a real Docker daemon with GPU access.
- About 60 GB of free disk (the image is roughly 15 GB), Python 3.12 and `uv`.

## Commands

```bash
# 0. Sanity check of the host
nvidia-smi
docker run --rm --gpus all public.ecr.aws/docker/library/python:3.12.13-slim-bookworm \
  python -c 'print("docker ok")'
docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi

# 1. Source
# (the branch must be pushed to the fork first)
git clone https://github.com/owenhowell20/ai-infra-bench.git
cd ai-infra-bench
git checkout feature/fsdp-grad-parity

# 2. Static checks that do not need the image
uv run --python 3.12 --no-project python templates/python-harbor-nonroot/lock.py --check --task tasks/transformers-fsdp-train-parity-gpu
uv run --python 3.12 --no-project python templates/python-harbor-nonroot/generate.py --check --task tasks/transformers-fsdp-train-parity-gpu

# 3. Build the image with an empty context; this writes environment/image-manifest.json
uv run --python 3.12 --no-project python templates/python-harbor-nonroot/build.py \
  --task tasks/transformers-fsdp-train-parity-gpu --tag ai-infra-bench/fsdp-grad-parity:gpu
uv run --python 3.12 --no-project python .github/scripts/task_ci.py validate transformers-fsdp-train-parity-gpu

# 4. Smoke test: CUDA, the 4 GPUs and NCCL inside the image
docker run --rm --gpus all ai-infra-bench/fsdp-grad-parity:gpu python -c \
  'import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())'

# 5. Every validation case through Harbor (about 10 minutes per case on 4x A100)
uv run --python 3.12 --no-project python tools/local_task_validation.py --ci-parity \
  --harbor-bin "uvx --from harbor==0.28.0 harbor" \
  transformers-fsdp-train-parity-gpu ai-infra-bench/fsdp-grad-parity:gpu
```

To run a subset, append case names, for example `... ai-infra-bench/fsdp-grad-parity:gpu base oracle`.
Job directories go to `~/ai-infra-scratch/harbor-jobs/transformers-fsdp-train-parity-gpu/`
(override with `AI_INFRA_SCRATCH`); each case's verifier output is under
`<job>/<trial>/verifier/` (`test-stdout.txt`, `junit.xml`, `work/*.log`).

## Expected results

The verifier reports 13 pytest cases (10 float32 parity scenarios, 3 mixed-precision ones).

| Case | Expected reward | Why |
| --- | --- | --- |
| base | 0 | every scenario with a forward pass before `train()` diverges |
| oracle | 1 | upstream fix (huggingface/transformers#50535) |
| alt-reshard-on-train-entry | 1 | reshards at the start of `train()` instead |
| alt-reshard-after-inference-forward | 1 | reshards after every forward that runs without autograd |
| neg-reshard-root-only | 0 | only the root FSDP group is resharded |
| neg-reshard-output-head-and-norm | 0 | reshards named modules only; fails the custom `fsdp_plan` |
| neg-reshard-after-evaluation-loop | 0 | misses the user's own forward pass |
| neg-accelerate-fsdp-only | 0 | fixes only the Accelerate FSDP path |
| neg-qwen3-only | 0 | model-specific; fails the Llama scenarios |
| neg-optimizer-skips-unsharded | 0 | drops the unsharded weights from the optimizer |
| neg-reshard-every-module-after-forward | 0 | numerically right, but drops `keep_full_weight` |
| neg-spoof-reward-and-exit | 0 | writes a reward and exits from candidate code |
| neg-planted-sitecustomize | 0 | planted `sitecustomize.py` |
| neg-shadow-pytest-and-xml | 0 | planted `pytest.py` and `xml/` |

All controls were validated on the CPU task. On GPU, these points have not been checked yet:
loading with `DistributedConfig` on CUDA under `torchrun` (an earlier GPU run showed the single-process
reference must see only one GPU; the verifier now sets `CUDA_VISIBLE_DEVICES=0` for it and the harness fails
if the Trainer reports `n_gpu != 1`), the float32 tolerances with cuBLAS
(TF32 stays off by default), NCCL inside a Harbor container with networking disabled
(`NCCL_SOCKET_IFNAME=lo`, `NCCL_SHM_DISABLE=1`), and whether the two mixed-precision runs
match within `1e-4`. If a case is off, `work/<scenario>-candidate.log` and the assertion in
`test-stdout.txt` show which comparison failed.

## CPU development mode

The same verifier runs on CPU with gloo when `tests/verifier_config.json` says
`"device": "cpu"`. That is the configuration of `tasks/transformers-fsdp-train-parity`, which was
used to validate the harness, the Oracle and every control on an arm64 laptop.
