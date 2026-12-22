# GPU validation of `verl-fsdp-merged-lora-sync-gpu`

This task is prepared but has **not been built or run**: `environment/image-manifest.json` holds a
placeholder `image_id` (`sha256:000…0`) until the image is built on a GPU machine. Its CPU sibling,
`tasks/verl-fsdp-merged-lora-sync`, runs the same verifier code with gloo and a Hugging Face stand-in for vLLM
and is fully validated (Base 0, Oracle 1, every control as expected).

## Hardware and host software

- Linux x86_64 host with **4 x NVIDIA A100** (40 GB or 80 GB). The task declares `gpus = 4`,
  `gpu_types = ["A100"]`; scenarios use 2, 3 and 4 trainer ranks, and a vLLM engine shares GPU 0 with rank 0
  (about 25% of its memory).
- NVIDIA driver **>= 580** (the PyTorch 2.11 / vLLM 0.23.0 wheels use CUDA 13.0). Check with `nvidia-smi`.
- Docker with the buildx plugin and the NVIDIA Container Toolkit (`docker run --gpus all` must work).
- About 60 GB of free disk (the image is roughly 15 GB), 32 GB of RAM or more.
- Python 3.12 and `uv` (Harbor is run through `uvx`).

On vast.ai, rent a **VM** offer (not the default container instance), because the validation starts its own
Docker containers. Filter for 4x A100 and a driver/CUDA version of 13.0 or newer.

## 1. Check the host

```bash
nvidia-smi                       # 4 x A100, driver >= 580
docker run --rm --gpus all nvidia/cuda:13.0.2-base-ubuntu24.04 nvidia-smi -L
docker buildx version
uv --version && python3.12 --version
```

## 2. Get the branch

```bash
git clone https://github.com/owenhowell20/ai-infra-bench.git
cd ai-infra-bench
git checkout feature/fsdp-weight-sync
python3.12 .github/scripts/task_ci.py validate verl-fsdp-merged-lora-sync-gpu
```

## 3. Build the image (empty build context, as `templates/python-harbor-nonroot/build.py` does)

```bash
IMAGE=ai-infra-bench/fsdp-weight-sync-gpu:base-d45a68d588b4
docker buildx build --load --provenance=false --platform linux/amd64 \
  --tag "$IMAGE" \
  --file tasks/verl-fsdp-merged-lora-sync-gpu/environment/Dockerfile \
  "$(mktemp -d)"
```

Record the image ID in the manifest (this replaces the placeholder) and re-check:

```bash
IMAGE_ID=$(docker image inspect "$IMAGE" --format '{{.Id}}')
python3.12 - "$IMAGE_ID" <<'EOF'
import json, sys
from pathlib import Path
path = Path("tasks/verl-fsdp-merged-lora-sync-gpu/environment/image-manifest.json")
manifest = json.loads(path.read_text())
manifest["image_id"] = sys.argv[1]
path.write_text(json.dumps(manifest, indent=2) + "\n")
EOF
python3.12 tools/normalize_image_manifests.py --check
python3.12 .github/scripts/task_ci.py validate verl-fsdp-merged-lora-sync-gpu
python3.12 .github/scripts/task_ci.py image-check --task verl-fsdp-merged-lora-sync-gpu --image "$IMAGE"
```

Smoke test (CUDA, NCCL and vLLM import inside the image):

```bash
docker run --rm --gpus all "$IMAGE" python -c \
  "import torch, vllm; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0), vllm.__version__)"
```

## 4. Run the validation matrix through Harbor

```bash
export AI_INFRA_SCRATCH=$HOME/ai-infra-scratch-fsdp-weight-sync-gpu
python3.12 tools/local_task_validation.py --ci-parity \
  --harbor-bin "uvx --from harbor==0.28.0 harbor" \
  verl-fsdp-merged-lora-sync-gpu "$IMAGE"
```

Run the Oracle at least twice more to check for flakiness:

```bash
python3.12 tools/local_task_validation.py --ci-parity \
  --harbor-bin "uvx --from harbor==0.28.0 harbor" \
  verl-fsdp-merged-lora-sync-gpu "$IMAGE" oracle
```

Expected rewards (each case prints `RESULT <case>: OK`):

| Case | Expected reward | What it shows |
| --- | --- | --- |
| base | 0 | rollouts receive the base weights without the adapters (the reported bug) |
| oracle | 1 | upstream fix, verl-project/verl#7014 |
| alt-clone-merged-shards | 1 | different correct fix: copy the merged shards, restore, gather lazily |
| alt-out-of-place-merge | 1 | different correct fix: never touch the trainer, merge each tensor out of place |
| neg-eager-full-materialize | 0 | gathers every full tensor inside the merge context: exceeds the memory bound |
| neg-collect-merged-lora-params | 0 | reuses `collect_merged_lora_params`: whole model at once, float32 |
| neg-unmerge-instead-of-restore | 0 | unmerges instead of restoring the backup: frozen weights drift |
| neg-restore-only-after-full-stream | 0 | restores only after the last tensor: a consumer that stops early leaves the trainer merged |
| neg-stream-without-bfloat16-cast | 0 | streams float32 instead of bfloat16 (checked on the sender side) |
| neg-always-merged-export | 0 | breaks the `merge=False` adapter export |
| neg-spoof-reward-and-exit | 0 | writes a reward and exits at import |
| neg-planted-sitecustomize | 0 | planted `sitecustomize.py` |
| neg-shadow-pytest-xml-safetensors | 0 | planted `pytest.py`, `xml/`, `safetensors/` |

## 5. If something fails

- Harbor job logs: `$AI_INFRA_SCRATCH/harbor-jobs/verl-fsdp-merged-lora-sync-gpu/`.
- Inside each trial, `logs/verifier/test-stdout.txt` has the pytest output and `logs/verifier/work/<scenario>.log`
  the torchrun, trainer and vLLM output per scenario.
- Direct run without Harbor (as root, the verifier's user):

```bash
T=$(mktemp -d); cp -r tasks/verl-fsdp-merged-lora-sync-gpu/tests "$T/tests"; mkdir "$T/logs"
cp tasks/verl-fsdp-merged-lora-sync-gpu/solution/oracle.patch "$T/case.patch"
docker run --rm --gpus all --shm-size 8g -v "$T/tests:/tests" -v "$T/logs:/logs" -v "$T/case.patch:/case.patch:ro" \
  --user root "$IMAGE" bash -c \
  'su agent -c "cd /workspace/verl && git apply /case.patch" && bash /tests/test.sh > /logs/test-stdout.txt 2>&1; cat /logs/verifier/reward.json'
```

Things that were not verifiable without a GPU and are the most likely to need adjustment:

1. vLLM 0.23.0 start-up in the verifier (`rollout_receiver.py`, `vllm_main`): in-process engine
   (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), `gpu_memory_utilization=0.25`, `skip_tokenizer_init=True`.
2. Dumping vLLM's weights through `collective_rpc` with a callable, and the mapping of fused `qkv_proj` /
   `gate_up_proj` and the padded vocabulary in `_to_rollout_layout`.
3. The prompt log-probability tolerance (`0.08` nats) between vLLM's kernels and the CPU reference.
4. The GPU memory bound (one shard + 1/8 of a bfloat16 copy + the 4 MiB bucket) against the measured peaks
   of the Oracle and of `alt-clone-merged-shards`.
