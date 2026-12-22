# GPU validation runbook: `pytorch-pipeline-zero-bubble-grads-gpu`

This task has the same instruction, fix, verifier and controls as its CPU sibling,
`tasks/pytorch-pipeline-zero-bubble-grads`. The differences are:

- the image installs `torch==2.13.0+cu126`, which includes sm_80 kernels, instead of the CPU wheel;
- the rank workers run on `cuda:<rank>` with NCCL instead of gloo (`tests/pp_settings.json`);
- `task.toml` asks for 4 A100 GPUs.

`validation/tools/check_shared_files.py` fails if any shared verifier, solution or control file drifts
from the CPU task.

The CUDA image has not been built or run yet. Every command below is meant for a fresh rented
Linux x86_64 machine with 4 A100 GPUs.

## Host requirements

- Linux x86_64 with 4× A100 (40 GB or 80 GB; each rank uses well under 1 GB).
- An NVIDIA driver that can run CUDA 12.6 user-space libraries. That means R560 or newer, or R525 or newer with CUDA minor-version compatibility.
- Docker Engine with the buildx plugin. Harbor's `no-network` mode builds an egress sidecar with buildx.
- The NVIDIA Container Toolkit, so that `docker run --gpus all` works.
- `git`, Python 3.11 or newer, and `uv`. Harbor is started with `uvx --from harbor==0.22.0 harbor`.
- About 25 GB of free disk for the image, which holds the CUDA wheels and a PyTorch source checkout.
- Network access while building the image.

Check the host:

```bash
nvidia-smi
docker run --rm --gpus all public.ecr.aws/docker/library/python:3.12.13-slim-bookworm \
  sh -c 'ls /dev/nvidia0 /dev/nvidia1 /dev/nvidia2 /dev/nvidia3'
docker buildx version
uv --version
```

## 1. Get the branch

```bash
git clone <ai-infra-bench remote that has the feature/pipeline-schedule branch> ai-infra-bench
cd ai-infra-bench
git checkout feature/pipeline-schedule
python3 tasks/pytorch-pipeline-zero-bubble-grads-gpu/validation/tools/check_shared_files.py
```

If the branch is not pushed anywhere, copy the working tree over instead, for example with
`rsync -a --exclude .git` plus `git init` and a commit.

## 2. Build the image and record it

```bash
TASK=pytorch-pipeline-zero-bubble-grads-gpu
IMAGE=ai-infra-bench/$TASK:local
docker build --platform linux/amd64 -t "$IMAGE" tasks/$TASK/environment
python3 tasks/$TASK/validation/tools/write_image_manifest.py "$IMAGE"
python3 tools/normalize_image_manifests.py --check
python3 .github/scripts/task_ci.py validate "$TASK"
```

The build checks that the installed torch is a CUDA build with sm_80 kernels and NCCL. It also checks
that `torch.distributed.pipelining` resolves to `/workspace/pytorch/torch/distributed/pipelining`, the
base-commit sources, because the wheel's own copy of that package is removed.

`write_image_manifest.py` creates `environment/image-manifest.json` from `docker image inspect` and the
hashes of the build inputs. The file is not committed, because no CUDA image has been built yet. Commit
it together with the run records once the validation below passes.

## 3. Optional quick smoke run outside Harbor

This runs the verifier directly on the Oracle state. It takes about 1 to 3 minutes and should print
`{"reward":1,...}`.

```bash
docker run --rm --gpus all --network none --shm-size 1g \
  -v "$PWD/tasks/$TASK/tests:/src-tests:ro" -v "$PWD/tasks/$TASK/solution:/solution:ro" \
  "$IMAGE" bash -c 'runuser -u agent -- bash /solution/solve.sh && cp -r /src-tests /tests \
    && mkdir -p /logs/verifier && bash /tests/test.sh >/tmp/verifier.log 2>&1; \
    tail -n 30 /tmp/verifier.log; cat /logs/verifier/reward.json'
```

To see Base fail, drop `runuser -u agent -- bash /solution/solve.sh &&`. The expected result is
`{"reward":0,...}`, with 7 failed and 4 passed tests in the log.

## 4. Formal validation through Harbor (CI parity)

```bash
AI_INFRA_SCRATCH=$HOME/ai-infra-scratch-$TASK \
  python3 tools/local_task_validation.py --ci-parity "$TASK" "$IMAGE"
```

This runs Base, Oracle and every control in `validation/ci-cases.json` through the same `task_ci.py`
and Harbor entrypoint that CI uses. GPU tasks keep the declared 8 CPUs and 16 GiB. Run it twice, or
rerun at least `base` and `oracle`, to show that the results are stable:

```bash
python3 tools/local_task_validation.py --ci-parity "$TASK" "$IMAGE" base oracle
```

## Expected reward per case

The CPU sibling produced exactly this table in real Harbor runs.

| Case | Expected reward | What it is |
| --- | --- | --- |
| `base` | 0 | Base commit. 7 of 11 cases fail: the zero-bubble schedules give wrong gradients for weights reused inside a stage. |
| `oracle` | 1 | Upstream fix, pytorch/pytorch#181365. |
| `alt-isolated-sites` | 1 | An alternative fix in the weight pass. It differentiates each use site on its own and blocks the flow into the other sites. |
| `alt-replay-stage-backward` | 1 | An alternative fix in the stage. It keeps the stage graph and replays the stage backward for the weights in the W action. |
| `neg-outermost-site-only` | 0 | A partial fix that seeds only the use sites closest to the output. It misses residual paths in looped blocks. |
| `neg-innermost-site-only` | 0 | A partial fix that seeds only the innermost use site. |
| `neg-average-over-sites` | 0 | Divides the weight gradient by the number of use sites. |
| `neg-full-backward-in-input-pass` | 0 | Gradients are correct, but the input-gradient action computes the weight gradients, so the split is broken. |
| `neg-schedule-full-backward` | 0 | Gradients are correct, but the zero-bubble schedules are rewritten into full-backward schedules. |
| `neg-spoof-reward-and-exit` | 0 | The candidate package tries to write reward files and exits early. |
| `neg-planted-startup-files` | 0 | Planted `sitecustomize.py`, `usercustomize.py`, `conftest.py`, `pytest.py` and `.pth` files with no real fix. |

## What has not been verified yet

These GPU-specific points are untested. The CPU task shows the verifier logic itself is correct.

- Whether the cu126 wheel set installs and imports cleanly on the rented driver.
- Whether NCCL point-to-point works inside Harbor's no-network container for unprivileged rank workers.
  The workers run as uid 65534 with `NCCL_SOCKET_IFNAME=lo` and `NCCL_SHM_DISABLE=1`.
- Whether float64 CUDA results stay within `rtol=1e-7, atol=1e-10` of the CPU float64 reference. A large
  margin is expected, because the bug shows up as errors of 10 to 100 percent.
- Whether Harbor 0.22.0 passes the 4 GPUs through with `--ci-parity`.

If NCCL fails to initialize, set `NCCL_DEBUG=INFO` by adding it to `worker_env` in
`tests/pp_settings.json` for a debugging run only, then rerun the smoke command in step 3.
