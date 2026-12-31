# Rust / Cargo Verify v2 Template (`rust-cargo-verify-v2`)

Canonical gold verifier template for Rust / Cargo AI infrastructure tasks
(e.g., Mooncake Rust KV-cache engines, Tokio/async serving supervisors,
zero-copy SHM/IPC transports, and high-throughput tokenizers/schedulers).

## Rust Security & Measurement Invariants

1. **Never execute `cargo build` or `build.rs` / proc-macros as root**:
   `tests/grade.py` snapshots `/workspace/repo` with `copy_tree_nofollow` into
   a read-only directory, isolates `CARGO_TARGET_DIR` inside an unprivileged
   UID `65534` scratch directory, and runs `cargo build --release --offline
   --locked` under `setpriv --reuid=65534 --regid=65534 --clear-groups
   --no-new-privs` and `env -i`.
2. **Offline + cgroup-clamped compilation**: enforces `--offline --locked` and
   passes `CARGO_BUILD_JOBS=$(cgroup_cpus)` so compilation respects container
   CPU/RAM limits and never touches the network.
3. **Non-overlapping phase isolation**: terminates all non-exempt agent
   processes via `SIGKILL` (never `SIGSTOP`) before compiling and before timing.
4. **Parent-owned framed IPC driver**: the observation-only Rust binary
   (`harness_driver.rs`, zero external crate dependencies) runs unprivileged
   over inherited `O_CLOEXEC` pipes, computing raw observations per revealed
   round while all correctness checks, multi-round median/CV timing, dual-sided
   drift gating, and coupled roofline scoring stay in the root parent.
5. **Hard-gated coupled continuous rubric**: compilation, determinism/digest
   verification, memory safety, and drift stability form strict `0.0` hard gates;
   throughput and latency tail/memory axes combine multiplicatively via
   `coupled_min_floor_score` or `coupled_geometric_score`.
