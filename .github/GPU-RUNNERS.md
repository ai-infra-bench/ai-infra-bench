# A100 CI runners

Run four independent GitHub Actions runner services on one machine, sharing a host-managed pool of four A100 GPU UUIDs. A runner is an execution slot, not a fixed GPU. GPU tasks declare `[environment].gpus` as 1, 2, or 4 and `gpu_types = ["A100"]`. CPU tasks set `gpus = 0`; omission also means no GPU request. CI derives runner selection from these Harbor resource fields and retains the existing `gpu,a100,harbor` labels. Task manifests do not use `accelerator`, `topology`, or `environment_profile`.

## Host setup

Use a dedicated CI account with Docker access, four separate runner installation/work directories and four separate `HOME`/`DOCKER_CONFIG` directories. Install Python 3.12, Harbor 0.22.0, Git, jq, Docker Engine, Buildx, Docker Compose supporting `!override` (2.24.4 or newer), NVIDIA drivers and NVIDIA Container Toolkit. Put the Harbor virtual environment on each runner's persistent PATH so both `python` and `harbor` resolve correctly. If the environment is shared, keep its pinned dependencies administrator-managed to avoid simultaneous installation updates.

Image builds use Docker's default build network unless the host sets `AI_INFRA_BUILD_NETWORK`. The prepared A100 host uses `host` because its default `docker0` bridge was missing during setup. Test containers still use Harbor's Compose networks. If registry access requires a proxy, configure it on the host's Docker daemon. The A100 runner class exposes `http://127.0.0.1:7892` as its data proxy, so checkout, dependency installation and Dockerfile downloads use the same route. Each A100 host must provide an HTTP CONNECT proxy on that loopback address; it may forward to an authenticated upstream, but credentials must stay in restricted host configuration outside the repository. The validation script forwards the standard HTTP/HTTPS proxy variables as predefined Docker build arguments without requiring Dockerfile changes. Docker Hub image pulling through the prepared host's daemon proxy has been verified.

Keep runner control traffic independent from the data proxy so an upstream outage cannot disconnect the runner while a job is active. Bind the data proxy to loopback, run it as a supervised host service and verify GitHub and PyPI HTTPS requests through it before enabling a runner. Network failures from a Docker build are retried up to two times; compilation, configuration and test failures fail immediately.

Configure every runner with the same `AI_INFRA_GPU_POOL_CONFIG`, pointing to an administrator-managed JSON file such as `/data/ai-infra-ci/gpu-pool.json`:

```json
{
  "gpu_uuids": ["GPU-<physical-card-0-uuid>", "GPU-<physical-card-1-uuid>", "GPU-<physical-card-2-uuid>", "GPU-<physical-card-3-uuid>"],
  "state_dir": "/data/ai-infra-ci/pool"
}
```

Read UUIDs with `nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader`. The state directory must be writable by the CI account and reside on a local filesystem supporting `flock`. All four runners must use exactly the same configuration and lock directory. Do not remove lock files, change the device list or reorder UUIDs while jobs are running.

Download and checksum-verify the Linux x64 runner distribution using GitHub's repository Settings → Actions → Runners page. Register each installation with a unique name such as `a100-pool-0` through `a100-pool-3` and labels `gpu,a100,harbor`. Install each service with `svc.sh install <ci-user>`. Persist `HOME`, `DOCKER_CONFIG`, `PATH` and `AI_INFRA_GPU_POOL_CONFIG` in the runner environment/service configuration before starting it. A registration token expires after one hour; do not commit it or save it in service environment files.

## Execution and cleanup

`run_task_validation.sh` preserves the ordinary Docker backend and GHCR cache/publishing flow for CPU tasks. GPU tasks always run a local `docker buildx build --load`, tagged `ai-infra-bench-task-envs:<task>-<environment-key>`. The single GPU host keeps BuildKit's local layers, so unchanged layers are reused while Dockerfile and environment changes are rebuilt. The key includes the environment contents and target platform. GPU validation and main-branch jobs do not log in to GHCR, pull task images, push images or query registry digests; base-image pulls and build-time downloads still use the host's normal network configuration.

Before checkout, self-hosted jobs restore the runner UID/GID and owner access on their previous `harbor-jobs` tree. Cancelled verifiers can leave root-owned directories that prevent Git cleanup. The repair runs with a cached task image, no network or GPU access, and mounts only that runner workspace’s results directory; symlink targets are not followed. Git then performs its normal checkout cleanup. Resource inventory is diagnostic and does not determine validation success.

For GPU tasks, each Harbor validation case runs under `gpu_pool.py`. Local image builds happen before GPU acquisition. A lease is released between cases, allowing other jobs to make progress.

Validation enables Harbor CPU and memory limits with `--cpus limit --memory limit`.
GPU task containers use the declared 8 CPUs and 16 GiB RAM. CPU task CI stays on
the standard GitHub-hosted runner and additionally uses `--override-cpus 4`;
the task declaration remains 8 CPUs for formal benchmark runs. Limits are caps,
not exclusive CPU/RAM reservations. These policies cover the trial containers,
not the preceding standalone Docker image build or a disk quota.

The pool acquires all requested GPU locks before starting Harbor. A waiter holding the admission lock blocks new allocations while active leases drain, so a four-GPU request can proceed once running cases finish. Requests are not promised strict FIFO order. A queued acquisition times out after two hours; GitHub's overall job timeout also includes builds and queue time.

`ci_gpu_docker:LeasedGpuDockerEnvironment` adds GPU capability to Harbor 0.22.0's Docker backend, applies the assigned UUIDs to the main service's device reservation, sets container-local CUDA ordinals and verifies visible UUIDs before starting the agent. Task definitions must request the same number of GPUs as the lease. GPU sidecar allocation is not supported by this adapter and must not be added independently to task Compose files.

Each container gets pool and GPU-slot labels. On normal completion or cancellation, the supervisor stops remaining child processes and removes labeled containers before releasing its locks. Harbor inherits the lease descriptors: killing only the supervisor does not release devices while Harbor can still create containers. Before reusing a released lease, the next job removes stale containers carrying that pool's corresponding slot labels. Other containers are not pruned. Leaked networks and images are not automatically pruned; review disk usage separately.

This is cooperative resource scheduling for reviewed CI code, not a security boundary against hostile workflows. The runner's Docker access can control the host daemon. Keep GPU PR execution behind the repository's `task-validation` environment review and review workflow changes before approving execution. Do not mount the Docker socket or host GPU device directories into task containers. Ensure other users and services do not use the four reserved CI GPUs; the pool does not manage external workloads.

## Validation

Run the CPU-only allocation and result parsing tests:

```bash
python3 -m unittest discover -s .github/scripts/tests -v
bash -n .github/scripts/run_task_validation.sh
python3 .github/scripts/task_ci.py validate
```

To validate real hardware, run as the CI user with the same environment as the service. The image must already exist locally and provide Python, CUDA and PyTorch. Each output path must be new:

```bash
python .github/scripts/tests/smoke_gpu.py --image <local-cuda-pytorch-image> --counts 1,1,1,1 --parallel --output /data/ai-infra-ci/smoke-single
python .github/scripts/tests/smoke_gpu.py --image <local-cuda-pytorch-image> --counts 2,2 --parallel --output /data/ai-infra-ci/smoke-double
python .github/scripts/tests/smoke_gpu.py --image <local-cuda-pytorch-image> --counts 4 --output /data/ai-infra-ci/smoke-four
python .github/scripts/tests/smoke_gpu_cleanup.py --image <local-cuda-pytorch-image> --output /data/ai-infra-ci/smoke-cleanup
```

These are infrastructure smoke tasks outside the benchmark corpus. They run actual Harbor verifier trials and CUDA tensor operations, verify rewards using the CI result checker and retain UUID/timing evidence. They do not establish correctness or performance of a benchmark task. After the branch is merged and runners are online, perform a GitHub Actions run on an actual A100 task to complete remote acceptance; CPU tasks continue to use GitHub-hosted runners.

Task validation, image-publication, and GPU smoke CI do not upload artifacts. Prepared
CI task configs set `artifacts = []` to avoid downloading full checkout snapshots
for every Base/Oracle/control case. Collection hooks still run, and successful
temporary case inputs are removed after preserving `prepared-task.toml` in the
local job results. Canonical task configs retain complete snapshots and collection
hooks for formal evaluations. GitHub Actions execution logs remain available.

Harbor 0.22.0 stores per-trial rewards in `stats.evals.*.reward_stats.reward`, while its `metrics` contains aggregate means. The result checker reads the per-trial rewards and requires exactly one completed, error-free trial with the expected reward; older direct reward metrics remain supported.

## Onboarding non-A100 accelerator runners (#142)

`.github/runner-classes.json` lists only runners that are **currently provisioned and online** in GitHub Actions (`CPU` and `A100`). Do not register unprovisioned accelerators (such as `B200` or `Ascend`) directly in `.github/runner-classes.json`, because PRs would pass discovery and then stall waiting for nonexistent self-hosted runners.

> **Status note:** This repository provides schema validation, local overlay examples, architecture-aware `hardware-check` probing, and fail-fast backend guards. **Self-hosted B200 and Ascend runners are not provisioned in GitHub Actions yet.**

### Local overlay validation path

Ready-to-use local overlays live under `examples/`:

- `examples/runner-classes.h20-3e.json` (H20-3e, `linux/amd64`, NVIDIA)
- `examples/runner-classes.b200.json` (B200, `linux/amd64`, NVIDIA)
- `examples/runner-classes.ascend.json` (Ascend C, `linux/arm64`, `device_backend: "ascend"`)

Validate an overlay and a task contract locally without modifying `.github/runner-classes.json`:

```bash
AI_INFRA_RUNNER_CLASSES_OVERLAY=examples/runner-classes.b200.json \
  python3 .github/scripts/task_ci.py runner-classes
AI_INFRA_RUNNER_CLASSES_OVERLAY=examples/runner-classes.b200.json \
  python3 .github/scripts/task_ci.py validate <task-id>

AI_INFRA_RUNNER_CLASSES_OVERLAY=examples/runner-classes.ascend.json \
  python3 .github/scripts/task_ci.py runner-classes
AI_INFRA_RUNNER_CLASSES_OVERLAY=examples/runner-classes.ascend.json \
  python3 .github/scripts/task_ci.py validate <task-id>
```

### Runner-class schema (`ai_infra_bench_runner_classes.v1`)

Both `.github/runner-classes.json` and any `AI_INFRA_RUNNER_CLASSES_OVERLAY` file are strictly validated:

- `github_labels`: unique, non-empty, trimmed strings (must include `self-hosted` and `harbor` plus OS/arch/device labels for self-hosted classes).
- `platform`: `linux/amd64` or `linux/arm64`. `task_ci.py hardware-check` matches the host `platform.machine()` against the runner's declared `platform`.
- `data_proxy_url` (optional): uncredentialed loopback HTTP URL (`http://127.0.0.1:<port>`).
- Accelerator entries (every key other than `CPU`):
  - `gpu_types`: unique, non-empty, trimmed strings matching `[environment].gpu_types` verbatim (exact string membership is enforced by `validate`).
  - `allowed_gpu_counts`: unique positive integers.
  - `device_backend` (optional, defaults to `"nvidia"`): `"nvidia"` or `"ascend"`. Unknown keys are rejected.
- `CPU` must omit `gpu_types`, `allowed_gpu_counts`, and `device_backend`.

### Promotion and approval requirements

Before adding a non-A100 class to `.github/runner-classes.json`:

1. Provision a dedicated CI account with Docker Engine, Buildx, Compose, pinned Harbor CLI, and (if registry access needs a proxy) a loopback HTTP CONNECT proxy with credentials stored outside git.
2. Configure cooperative device isolation:
   - NVIDIA hosts (`device_backend: "nvidia"`): configure `AI_INFRA_GPU_POOL_CONFIG` and reuse `gpu_pool.py` + `ci_gpu_docker:LeasedGpuDockerEnvironment`.
   - Ascend hosts (`device_backend: "ascend"`): implement and review an Ascend NPU Harbor allocation adapter before enabling CI execution. `run_task_validation.sh` fails fast when `device_backend != "nvidia"` instead of invoking CUDA device leasing.
3. Register the self-hosted runner(s) with the exact `github_labels` and gate PR execution behind the repository's `task-validation` approval environment.
4. On real target hardware, pass `python3 .github/scripts/task_ci.py hardware-check --task <task-id>` (`nvidia-smi` for NVIDIA; `npu-smi info -m` compute-row probe for Ascend) plus container smoke and cleanup verification (`smoke_gpu.py` / `smoke_gpu_cleanup.py` or Ascend equivalent).
5. Complete one real GitHub Actions validation run on a task targeting the new class before treating the runner class as live.
