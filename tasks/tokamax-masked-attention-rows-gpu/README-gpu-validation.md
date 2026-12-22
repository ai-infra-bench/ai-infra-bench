# GPU validation: tokamax-masked-attention-rows-gpu

This task has not been run on a GPU yet. Its CUDA image has not been built, so
`environment/image-manifest.json` has no `image_id` and `task_ci.py validate` reports
`image_id must be a SHA-256 image ID` until step 3 below fills it in.

## What the GPU part checks

The verifier runs 28 cases:

- 24 float32 cases, the same as the CPU twin `tasks/tokamax-masked-attention-rows`. They run on
  JAX's CPU backend inside the container, because A100 runs float32 matmuls in TF32 by default.
- 4 bfloat16, forward-only cases on the A100 through `PallasMosaicGpuFlashAttention` with
  `ConfigSM80(block_q=64, block_kv=64, split_k=2)`. The SM80 Pallas kernel computes each half of
  the keys, then `base.combine_partial_results` merges the halves. For a query row that the mask
  hides completely, the kernel returns a clamped running max (`finfo.min`) and a denominator of 0.
  At the base commit the merge then computes 0/0, which is NaN. Upstream commit
  openxla/tokamax@11de8718 guards that division.

The scenarios are `mask_rows`, `mask_rows_per_head`, `mask_one_split_half` and `control`. The
tolerance is `2e-2 + 2e-2*|exact|`. `seq_k` is a multiple of 128, because the dispatcher
rejects `split_k > 1` otherwise.

## Hardware

- 1x NVIDIA A100 (sm_80), Linux x86_64.
- An NVIDIA driver that supports CUDA 13 (R580 or newer). The CUDA user-space libraries come
  from pip (`jax-cuda13-plugin==0.12.0.1` and `nvidia-*` 13.x wheels), so no CUDA toolkit is
  needed on the host.
- About 20 GB of free disk. 16 GB of RAM is plenty.

## With Docker (CI parity)

Needs Docker with the NVIDIA Container Toolkit and Python 3.11 or newer on the host.

```bash
# 1. Get the code.
git clone https://github.com/<org>/ai-infra-bench.git && cd ai-infra-bench
git checkout <branch-with-this-task>

# 2. Build the image.
docker build --platform linux/amd64 \
  -t ai-infra-bench/tokamax-masked-attention-rows-gpu:local \
  tasks/tokamax-masked-attention-rows-gpu/environment

# 3. Record the image ID, normalize the manifest, and check the task statically.
python3 - <<'EOF'
import json, subprocess
path = "tasks/tokamax-masked-attention-rows-gpu/environment/image-manifest.json"
image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}",
    "ai-infra-bench/tokamax-masked-attention-rows-gpu:local"], text=True).strip()
m = json.load(open(path)); m = {"image_id": image_id, **m}
open(path, "w").write(json.dumps(m, indent=2) + "\n")
EOF
python3 tools/normalize_image_manifests.py
python3 .github/scripts/task_ci.py validate tokamax-masked-attention-rows-gpu

# 4. Check that the GPU is visible in the image (expect a CudaDevice).
docker run --rm --gpus all ai-infra-bench/tokamax-masked-attention-rows-gpu:local \
  python -c "import jax; print(jax.devices())"

# 5. Run Base, Oracle and every control through Harbor, as CI does.
python3 tools/local_task_validation.py --ci-parity \
  tokamax-masked-attention-rows-gpu ai-infra-bench/tokamax-masked-attention-rows-gpu:local

# 6. Rerun the Oracle twice to check for flakiness.
for i in 1 2; do python3 tools/local_task_validation.py --ci-parity \
  tokamax-masked-attention-rows-gpu ai-infra-bench/tokamax-masked-attention-rows-gpu:local oracle; done
```

## Without Docker

This checks behaviour only. There is no non-root agent user and no Harbor, so the anti-cheat
controls `neg-spoof-reward-and-exit` and `neg-planted-sitecustomize` are not meaningful here.

```bash
git clone https://github.com/<org>/ai-infra-bench.git && cd ai-infra-bench
git checkout <branch-with-this-task>

# Python 3.12 venv with exactly the locked packages (CUDA 13 wheels included).
python3.12 -m venv ~/tokamax-venv
~/tokamax-venv/bin/pip install --require-hashes --no-deps \
  -r tasks/tokamax-masked-attention-rows-gpu/environment/lock/requirements.txt
~/tokamax-venv/bin/python -c "import jax; print(jax.__version__, jax.devices())"  # expect CudaDevice

# tokamax at the task's base commit.
git clone https://github.com/openxla/tokamax.git ~/tokamax-base
git -C ~/tokamax-base checkout b248938b64e3b469595305b3b37812498d46621d

# Run the verifier cases. Each run copies the checkout before applying a patch.
D=tasks/tokamax-masked-attention-rows-gpu
R="$HOME/tokamax-venv/bin/python $D/validation/tools/run_direct.py --tokamax $HOME/tokamax-base"
$R                                   # base: expect reward 0
$R --patch $D/solution/oracle.patch  # oracle: expect 28/28, reward 1
for p in $D/validation/patches/*.patch; do echo "== $p"; $R --patch "$p" | tail -1; done
```

`run_direct.py` prints one PASS/FAIL line per case and a final `N/28 cases passed; reward R`.
Use `--seed N` to reproduce a run and `--cpu-only` to skip the CUDA cases.

## Expected results (28 cases; reward 1 only when all pass)

| Case | Expected reward | Expected failing cases |
|---|---|---|
| base | 0 | 20 float32 cases, plus GPU `mask_rows`, `mask_rows_per_head` and `mask_one_split_half` (NaN) |
| oracle | 1 | none |
| alt-upstream-followup-clamp-and-tiny | 1 | none |
| neg-cpu-fix-only | 0 | only the 3 masked GPU cases (NaN): the upstream fix without its `combine_partial_results` change |
| neg-base-only | 0 | 10 chunked float32 cases (GPU cases pass) |
| neg-chunked-only | 0 | 10 float32 cases, plus the 3 masked GPU cases |
| neg-inf-mask-no-guards | 0 | 20 float32 cases, plus GPU cases |
| neg-api-zero-dead-rows | 0 | 22 float32 cases, plus GPU cases |
| neg-nan-to-num | 0 | 16 float32 cases, plus GPU cases |
| neg-chunk-online-only | 0 | 20 float32 cases, plus GPU cases |
| neg-spoof-reward-and-exit | 0 | harness writes no result (Harbor only) |
| neg-planted-sitecustomize | 0 | harness writes no result (Harbor only) |

The float32 counts were measured on CPU. The task verifier has not run on an A100 yet. Its GPU
expectations come from the kernel source and from feeding the kernel's fully-masked-row
residuals (`m = finfo.min`, `l = 0`) to `combine_partial_results`: NaN at base, 0 with the fix.

A separate probe on a real A100 confirmed the kernel behaviour. It used jax 0.12.0.1 with
jax-cuda13-plugin 0.12.0.1, `PallasMosaicGpuFlashAttention` with `ConfigSM80(block_q=64,
block_kv=64)`, bf16 inputs, B=2, T=256, S=512, H=4 and D=64:

| Commit | split_k | Fully hidden rows (14) | Max error on visible rows vs fp64 |
|---|---|---|---|
| base b248938 | 1 | finite, zero | 1.5e-3 |
| base b248938 | 2 | all NaN | 1.5e-3 |
| fix 11de8718 | 2 | finite, zero | 1.5e-3 |

Rows hidden in only one split were correct at both commits, so they do not discriminate.
`mask_one_split_half` fails at base only because of its fully hidden rows. float32 inputs at
default precision raise `NotImplementedError: Unsupported precision: TF32_TF32_F32` on this
kernel, which is why the GPU cases use bf16.

The full A100 verifier run must confirm three things:

1. At base, the 3 masked GPU cases fail with non-finite outputs.
2. The oracle passes all 4 GPU cases within the 2e-2 bfloat16 tolerance.
3. `neg-cpu-fix-only` fails only on GPU cases.

If (2) fails on tolerance alone, check the kernel's bfloat16 error on the `control` case first;
do not loosen the bound without that evidence.
