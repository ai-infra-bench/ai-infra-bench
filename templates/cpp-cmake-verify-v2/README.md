# C++ / CMake Verify v2 Template (`cpp-cmake-verify-v2`)

Canonical gold verifier template for native C++ / CMake / CUDA C++ AI
infrastructure tasks (e.g., `llama.cpp`, `ggml`, TensorRT-LLM native ops,
NIXL/UCX C++ transports, and custom CPU/GPU collective engines).

## Native Security & Measurement Invariants

1. **Never build untrusted CMake/Makefiles as root**: `tests/grade.py` copies
   `/workspace/repo` with `copy_tree_nofollow` into a read-only snapshot,
   creates an unprivileged build directory owned by UID `65534`, and invokes
   `cmake` + `cmake --build` strictly under `setpriv --reuid=65534 --regid=65534
   --clear-groups --no-new-privs` and `env -i`. Hostile `CMakeLists.txt` hooks
   or compiler plugins can never execute as root.
2. **Cgroup-clamped build parallelism**: `cgroup_cpus()` reads
   `/sys/fs/cgroup/cpu.max` so `cmake --build -j "$JOBS"` respects container
   CPU/RAM quotas instead of spawning host-core-count compilers (`nproc`).
3. **Non-overlapping phase isolation**: terminates all non-exempt agent
   processes via `SIGKILL` (never `SIGSTOP`) before build and before timing.
4. **Parent-owned framed pipe driver**: the compiled native observation binary
   (`harness_driver`) runs unprivileged (`UID 65534`) and exchanges framed
   JSON observations over inherited `O_CLOEXEC` pipes (`--cmd-fd` / `--obs-fd`).
   All expected-value checks, timing statistics (`rounds >= 9`), dual-sided
   pre/post drift gating, and continuous roofline scoring remain in the root
   parent grader.
5. **Hard-gated coupled continuous rubric**: build cleanliness, output digest
   exactness, memory bounds, and drift stability act as strict `0.0` hard gates;
   throughput and memory footprint combine multiplicatively via
   `coupled_geometric_score`.
