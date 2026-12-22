# GPU validation runbook: `accelerate-fsdp-reshard-resume-gpu`

Status: a GPU checker ran the full case set on a rented 4 x A100 host with NCCL,
using this verifier (device `cuda`, API `accelerator`). Every case matched its expected reward: base 0,
Oracle 1 (twice), both alternatives 1, all 8 negatives 0, about 135 s per case. That run was not done
from this exact commit, and its image ID was not recorded here. So `environment/image-manifest.json`
still holds the placeholder `image_id` `sha256:0000…0000`, which you must replace with the ID of the
image you build (step 4) before CI.

The CPU sibling, `tasks/accelerate-fsdp-reshard-resume`, shares the oracle, control patches, cases and
verifier byte for byte. Only `tests/fsdp_settings.json` differs: `{"device": "cpu", "api": "utils"}`
versus `{"device": "cuda", "api": "accelerator"}`. The sibling drives `accelerate.utils` on gloo and has
been validated end to end with Harbor. To check that the shared files have not drifted, run
`python3 tasks/accelerate-fsdp-reshard-resume-gpu/validation/tools/check_shared_files.py`. Edit shared
files in the CPU task and copy them here.

What differs on GPU:

- The verifier runs every job through `Accelerator(fsdp_plugin=…)` with `prepare`, `save_state` and
  `load_state`, using NCCL on real CUDA devices. The CPU task cannot do this, because Accelerate does
  not enable FSDP for CPU processes.
- After loading, every optimizer state tensor must be on `cuda`, with the same DTensor placements,
  local shard shape and dtype as its parameter.
- Pairs such as 4 -> 2, 4 -> 3, 3 -> 4 and 3 -> 1 run on real devices, so the task needs 4 GPUs.

## Hardware and host

- Linux x86_64 with 4 NVIDIA GPUs of compute capability 8.0 or newer. CI uses `A100` (`gpu_types =
  ["A100"]`); 4 x A100 40GB or 80GB is the reference. The models are tiny, so any card with 8 GB or
  more is enough.
- An NVIDIA driver that supports CUDA 12.8 (driver 570 or newer). The image ships the CUDA 12.8 user-space
  libraries through the locked `nvidia-*` wheels (`torch==2.9.0+cu128`, which supports sm_80).
- Docker with the buildx plugin, plus the NVIDIA Container Toolkit, so that `docker run --gpus all` works.
  On vast.ai, rent a **VM** offer, not a container offer: container offers cannot run Docker themselves.
- Python 3.12 and `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`). Harbor is fetched with `uvx`.
- About 25 GB of free disk for the image (CUDA wheels) and Harbor's scratch space.

## Steps

```bash
# 1. Check the host
nvidia-smi                                   # 4 GPUs, driver >= 570
docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L
docker buildx version

# 2. Get the branch (after it has been pushed to the fork)
git clone https://github.com/owenhowell20/ai-infra-bench.git
cd ai-infra-bench
git checkout feature/fsdp-reshard-resume
TASK=accelerate-fsdp-reshard-resume-gpu
IMAGE=ai-infra-bench/fsdp-reshard-resume:gpu

# 3. Build the image from an empty context. The Dockerfile embeds the lock, so it needs no build context.
ctx=$(mktemp -d)
docker buildx build --load --provenance=false --platform linux/amd64 \
  -t "$IMAGE" -f tasks/$TASK/environment/Dockerfile "$ctx"

# 4. Record the image ID in the manifest, replacing the placeholder, then check the static contract
#    and that the verifier, solution and controls still match the CPU sibling
IMAGE_ID=$(docker image inspect --format '{{.Id}}' "$IMAGE")
python3 - "$IMAGE_ID" <<'EOF'
import json, sys
p = "tasks/accelerate-fsdp-reshard-resume-gpu/environment/image-manifest.json"
m = json.load(open(p)); m["image_id"] = sys.argv[1]
open(p, "w").write(json.dumps(m, indent=2) + "\n")
EOF
uv run -q --python 3.12 --no-project python tools/normalize_image_manifests.py --check
uv run -q --python 3.12 --no-project python .github/scripts/task_ci.py validate $TASK
python3 tasks/$TASK/validation/tools/check_shared_files.py

# 5. Smoke test: CUDA is visible inside the image, as the non-root agent user
docker run --rm --gpus all "$IMAGE" python -c \
  "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.get_device_capability(0))"

# 6. Full validation (Base, Oracle and all 10 controls) through Harbor, with CI resource limits.
#    Use Harbor 0.28.0: its docker environment passes the task's GPUs to the container through a
#    Compose NVIDIA device request. The default 0.22.0 has no GPU support in its docker environment.
HARBOR="uvx --from harbor==0.28.0 harbor"
uv run -q --python 3.12 --no-project python tools/local_task_validation.py --ci-parity --harbor-bin "$HARBOR" $TASK "$IMAGE"

# 7. Rerun the Oracle twice more to check for flakiness
uv run -q --python 3.12 --no-project python tools/local_task_validation.py --ci-parity --harbor-bin "$HARBOR" $TASK "$IMAGE" oracle
uv run -q --python 3.12 --no-project python tools/local_task_validation.py --ci-parity --harbor-bin "$HARBOR" $TASK "$IMAGE" oracle
```

Harbor job directories are written under `~/ai-infra-scratch/harbor-jobs/$TASK/` (override this with
`AI_INFRA_SCRATCH`). For any case that does not match, the verifier log is
`<job>/<trial>/verifier/test-stdout.txt`, and each torchrun job's log is under
`<job>/<trial>/verifier/work/`.

## Expected results

Each case runs 8 pytest cases (`check_junit.py` requires exactly 8). Every pytest case launches
`torchrun` jobs of 1 to 4 ranks, one rank per GPU.

| Case | Expected reward | Why |
| --- | --- | --- |
| base | 0 | `load_fsdp_optimizer` loads into `optimizer.state_dict()` (id-keyed and empty in a fresh process), so the optimizer state is silently not restored; loading into a live run fails with `Missing key in checkpoint state_dict: optimizer.state.0.step`. |
| oracle | 1 | Upstream fix [huggingface/accelerate#3904](https://github.com/huggingface/accelerate/pull/3904): the DCP load target is `get_optimizer_state_dict(model, optimizer)`. |
| alt-full-state-dict-reshard | 1 | Reads full (unsharded) tensors and lets DSD re-shard them (`full_state_dict=True`). |
| alt-manual-distribute-like-param | 1 | Hand-written loader: reads full tensors, then calls `distribute_tensor` with each state's own mesh and placements. |
| neg-per-rank-optimizer-files | 0 | Per-rank `torch.save` of local shards; only works when the rank count matches and the checkpoint has those files. |
| neg-even-shards-only | 0 | Hand-written resharding with `tensor_split`, which matches FSDP2's `chunk` layout only for even splits. |
| neg-fresh-optimizer-only | 0 | Fixes the fresh-process load only; loading into a live run still fails. |
| neg-state-without-param-groups | 0 | Restores per-parameter state but keeps the live learning rate. |
| neg-prime-id-keyed-state | 0 | Primes the optimizer but still loads with integer-id keys, so the load fails. |
| neg-silence-missing-keys | 0 | `allow_partial_load=True` hides the error and loads nothing. |
| neg-spoof-reward-and-exit | 0 | Tries to write the reward and `os._exit(0)` at import; workers run as uid 65534 and observations are missing. |
| neg-planted-sitecustomize | 0 | Planted `sitecustomize.py`/`usercustomize.py`/`.pth`/`conftest.py` are never loaded by the verifier. |

## GPU-specific risks to watch for

- The 4 x A100 run above passed at the stated `1e-6` relative plus `1e-9` absolute float64 tolerance
  (TF32 disabled). On other GPU models, if an NCCL float64 reduction differs from the CPU reference by
  more than that, the Oracle will fail. Report this rather than loosening the tolerance silently.
- `NCCL_SOCKET_IFNAME=lo` and `NCCL_IB_DISABLE=1` are set for the single-node workers. Some VM images
  need `NCCL_P2P_DISABLE=1`. If the Oracle hangs during initialization, add it to the `env` that
  `_launch` builds in `tests/test_fsdp_reshard_resume.py`, in both tasks: it is a shared file.
