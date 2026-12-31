# Non-Root Multi-Infra Python Harbor Template (`python-harbor-nonroot`)

Reusable environment template and shared verifier hardening library for Python-based AI infrastructure benchmark tasks (such as `verl`, `sglang`, `torchtitan`, `LMCache`, and other Python frameworks).

## Design Contract

1. **Empty-context deterministic builds**: `generate.py` embeds the locked `environment/lock/requirements.txt` inline in `environment/Dockerfile` and fetches the pinned upstream commit in a dedicated `source` stage. `build.py` invokes `docker buildx build --load --provenance=false` against an empty temporary context so task tests, Oracle patches, and host files can never leak into the container image.
2. **Non-root agent execution**: The image runs as an unprivileged `agent` user (`USER agent`) who owns only `<workdir>`. System `site-packages` is `root:root` and non-writable by group/others (`chmod -R go-w`), and editable `.pth` hooks in `site-packages` are removed when `strip_editable_pth` is enabled.
3. **Non-shallow Git checkout with strict integrity checks**: Unlike shallow clones (`--depth=N`), the `source` stage fetches full reachable history up to `base_commit` and asserts:
   - `test ! -e .git/shallow`
   - `test "$(git rev-list --all --count)" -gt 1`
   - `test "$(git rev-parse HEAD)" = "$BASE_SHA"`
   - `test -z "$(git remote)"` and no remote/tag refs, reflogs, `FETCH_HEAD`, or `ORIG_HEAD`
   - `git fsck --full --no-reflogs --unreachable --no-progress` produces empty output on **both stdout and stderr** (stderr is never discarded to `/dev/null`).
4. **Reproducible cutoff-bounded dependency locking**: `lock.py` resolves dependencies using `uv pip compile --exclude-newer <cutoff>` with explicit `index_urls` and `--torch-backend`, recording input file SHA-256 hashes, the exact resolver command, and output lock hashes in `environment/lock/manifest.json` (`schema_version: "python_dependency_lock.v1"`). Pair with `tools/check_dependency_cutoff.py` to independently audit upload timestamps of every pinned wheel/sdist.
   - **Why exact `==` pins + `inputs` hashes instead of mandatory `--require-hashes`**: Several AI-infra dependency graphs combine PyPI with custom accelerator wheel indices (`download.pytorch.org/whl/cpu` or `cu124`) where per-platform wheel sets differ across Linux/CUDA builds. Recording exact pinned versions, explicit `index_urls`, upstream input hashes, and verifying upload timestamps against `dependency_cutoff` provides portable, auditable reproducibility without breaking cross-wheel installs; tasks that need hash-locked installs may still pass `--generate-hashes` via `extra_compile_args`.

## Task Configuration (`environment/python-template.json`)

Place `environment/python-template.json` inside a task directory:

```json
{
  "schema_version": "python_harbor_nonroot.v1",
  "repository": "volcengine/verl",
  "git_url": "https://github.com/volcengine/verl.git",
  "workdir": "/workspace/verl",
  "base_image": "public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af",
  "python_version": "3.12",
  "python_platform": "x86_64-manylinux_2_28",
  "uv_version": "0.13.10",
  "agent_user": "agent",
  "apt_packages": ["bash", "ca-certificates", "curl", "git", "procps", "ripgrep", "util-linux"],
  "torch_backend": "cpu",
  "index_urls": ["https://pypi.org/simple", "https://download.pytorch.org/whl/cpu"],
  "index_strategy": "first-index",
  "source_requirement_files": ["requirements.txt"],
  "extras_file": "environment/lock/extras.in",
  "dependency_cutoff_overrides": [],
  "editable_package_name": "verl",
  "strip_editable_pth": true,
  "extra_env": {
    "PYTHONDONTWRITEBYTECODE": "1"
  }
}
```

## Workflow Commands

```bash
# 1. Resolve/check cutoff-bounded lockfile and lock/manifest.json
python3 templates/python-harbor-nonroot/lock.py --task tasks/<task-id>
python3 templates/python-harbor-nonroot/lock.py --task tasks/<task-id> --check

# 2. Audit every pinned package's upload timestamp against metadata.dependency_cutoff
python3 tools/check_dependency_cutoff.py --task tasks/<task-id>

# 3. Generate/check deterministic empty-context Dockerfile
python3 templates/python-harbor-nonroot/generate.py --task tasks/<task-id>
python3 templates/python-harbor-nonroot/generate.py --task tasks/<task-id> --check

# 4. Build image with empty context, verify labels, and update image-manifest.json
python3 templates/python-harbor-nonroot/build.py --task tasks/<task-id>
```

## Shared Verifier Security Library (`verifier_lib.py`)

Tasks using this template import `verifier_lib.py` from their root-owned verifier harness instead of duplicating process-cleanup, snapshotting, or worker-staging code. It mitigates the shared-verifier threat model (`TM-1` through `TM-9` in `templates/harbor-task/README.md`):

- `terminate_agent_processes(agent_uid, max_rounds=10)`: Convergent cleanup looping until **two consecutive `/proc` scans** report zero non-exempt processes owned by `agent_uid`. Exempts only PID 1 and a verified startup keepalive child (`ppid == 1`, `cmdline == sleep infinity`, AND `/proc/<pid>/stat` `starttime` within a tight startup window of PID 1's `starttime`), defeating agent-spawned keepalive spoofing (`TM-2`).
- `copy_tree_nofollow(src_dir, dst_dir)`: Root-side safe snapshot using `os.open(..., O_RDONLY | O_NOFOLLOW | O_NONBLOCK)` + `os.fstat`. Rejects symlinks and special files (FIFOs, sockets, devices) and never calls path-based `os.chmod` on agent-owned paths, eliminating root TOCTOU attacks (`TM-3`). Produces a root-owned read-only snapshot (`0555` dirs / `0444` files).
- `run_unprivileged_observation_worker(...)`: Runs an observation-only worker under `setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs`, `env -i`, and `python3 -I`, appending the read-only candidate snapshot **after** stdlib and root-owned `site-packages` (defeating top-level module shadowing `TM-5`). The worker returns raw observations to a root-verified output file; **all expected-value computation and pass/fail grading stay in the root parent** (`TM-1`, `TM-4`, `TM-6`).
- `sanitize_verifier_log_dir(log_dir)` secures the Harbor log directory and removes earlier reward files (`TM-9`).
- `write_reward_atomic(path, value)` atomically publishes mode-`0644` binary rewards in text and JSON (`TM-8`, `TM-9`).
- `apply_landlock_readonly(read_paths, write_paths, require=True)` opts a Linux worker into a filesystem allowlist. Call it in the worker bootstrap before loading candidate code. Declare the worker's runtime dependencies and input paths as readable, and its output directory as writable. Enforcement requires Landlock ABI 3 or later.

## Optional `O_CLOEXEC` Pipe Observation Channel (`verifier_pipe.py`)

Tasks that want observation transport without a worker-writable output file may also copy or import `templates/python-harbor-nonroot/verifier_pipe.py`:

- `create_cloexec_pipe()`: Creates an `O_CLOEXEC` `(read_fd, write_fd)` pipe so unrelated parent descriptors never leak across `execve`.
- `run_unprivileged_observation_worker_pipe(...)`: Runs an observation-only worker under `setpriv` + `env -i` + `python3 -I`, inheriting only the dedicated observation write FD (`--output-fd` / `VERIFIER_OUTPUT_FD`) while polling stdout/stderr concurrently, enforcing `max_output_bytes`, `timeout_sec` (killing the isolated process group), and strict `run_nonce` verification.
- `write_observation_fd(output_fd, payload)`: Worker-side helper that serializes a JSON object to the inherited pipe descriptor and closes it.
