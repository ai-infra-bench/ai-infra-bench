# Verifier Anti-Patterns & Admission Counterexamples

Every task in `ai-infra-bench` must evaluate **observable end-to-end behavior**, never a single implementation shape. This guide documents eight real-world anti-patterns rejected by our automated static gates (`.github/scripts/check_pr_hygiene.py`, `check_container_and_security.py`, `check_verifier_anti_patterns.py`, `check_task_prescreen.py`) together with compliant replacements.

---

## The Falsification Rule

Before opening a task PR, verify that your test suite satisfies **both directions** of behavioral soundness:

1. **False-negative falsification (fairness):** A clean, independent alternate implementation that satisfies `instruction.md`—with different internal helper names, class layouts, or module organization—MUST pass (`reward = 1`, covered by at least one alternate-implementation positive control in `validation/ci-cases.json`).
2. **False-positive falsification (anti-gaming):** An unchanged `base` checkout (`reward = 0`) and at least three negative controls—including at least one explicit anti-gaming control (`exit-zero`, `reward-spoof`, `symlink-escape`, stub/hardcode, or `sys.modules` tampering)—MUST fail (`reward = 0`).

If an alternate valid refactor fails the verifier, or if a trivial bypass passes, the verifier itself is defective.

---

## Eight Rejected Counterexamples (and Compliant Replacements)

### 1. `mock_only` — Asserting Mock Call History Without Observable Behavior

**Rejected:** Only checks that an internal helper was invoked; any stub that calls the mock without fixing the bug passes, while a valid refactor that inlines the logic fails.

```python
def test_cache_eviction(monkeypatch):
    evict_spy = MagicMock()
    monkeypatch.setattr(cache_mgr, "_evict_lru", evict_spy, raising=False)
    cache_mgr.allocate(4096)
    evict_spy.assert_called_once()  # Anti-pattern: zero observable state check
```

**Compliant:** Assert the observable capacity/eviction state after exercising the public API.

```python
def test_cache_eviction():
    mgr = CacheManager(capacity_bytes=4096)
    first = mgr.allocate(key="a", nbytes=3072)
    second = mgr.allocate(key="b", nbytes=2048)
    assert mgr.resident_bytes <= 4096
    assert not mgr.contains("a")
    assert mgr.contains("b")
```

---

### 2. `dunder_new` — Constructor Bypass via `object.__new__` / `Cls.__new__`

**Rejected:** Skips `__init__` and hand-populates private attributes, breaking any valid implementation that renames or restructures internal state.

```python
def test_scheduler_step():
    sched = object.__new__(Scheduler)  # Anti-pattern: brittle private layout
    sched._waiting = deque([req])
    sched._running = []
    out = sched.schedule()
    assert len(out.scheduled) == 1
```

**Compliant:** Construct via the real public constructor or factory helper.

```python
def test_scheduler_step():
    cfg = SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=512)
    sched = Scheduler(cfg)
    sched.add_request(make_request("r1", prompt_tokens=16))
    out = sched.schedule()
    assert [r.request_id for r in out.scheduled] == ["r1"]
```

---

### 3. `source_scan` — Parsing Candidate Source with `ast.parse` / `inspect.getsource`

**Rejected:** Inspects candidate source text or AST structure instead of running the code, which both rejects valid alternative implementations and fails to prove runtime correctness.

```python
def test_uses_lock():
    src = Path("/workspace/repo/pkg/store.py").read_text()  # Anti-pattern
    tree = ast.parse(src)
    assert any(isinstance(n, ast.With) for n in ast.walk(tree))
```

**Compliant:** Run a real multi-threaded concurrency stress test that fails under races.

```python
def test_concurrent_store_updates():
    store = ChunkStore(max_entries=32)
    errors = []
    def worker(tid):
        try:
            for i in range(200):
                store.put(f"k-{tid}-{i % 16}", b"x" * 64)
                store.get(f"k-{tid}-{i % 16}")
        except Exception as exc:
            errors.append(exc)
    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert store.entry_count() <= 32
```

---

### 4. `patch_object_no_create` — `patch.object` / `monkeypatch.setattr` Missing `create=True`

**Rejected:** Patching an imported symbol on a candidate module without `create=True` (or `raising=False` for `monkeypatch.setattr`) crashes with `AttributeError` if the candidate refactors imports into another module.

```python
with unittest.mock.patch.object(candidate_mod, "fetch_remote", fake_fetch):  # Anti-pattern
    res = candidate_mod.run()
```

**Compliant:** Pass `create=True` (or `raising=False`)—or better yet, inject dependencies through the public API or patch at the defining boundary.

```python
with unittest.mock.patch.object(candidate_mod, "fetch_remote", fake_fetch, create=True):
    res = candidate_mod.run()
assert res.status == "ok"
```

---

### 5. `reward-mode-0600` — Host-Unreadable `0600` Reward Permissions

**Rejected:** Writing `reward.txt` or `reward.json` with mode `0600` / `0o600` prevents unprivileged host artifact collectors from reading verifier results, turning valid runs into missing-reward failures.

```bash
printf '1\n' > /logs/verifier/reward.txt
chmod 0600 /logs/verifier/reward.txt  # Anti-pattern: unreadable on host
```

**Compliant:** Atomically publish both `reward.txt` and `reward.json` at mode `0644` (using `templates/python-harbor-nonroot/verifier_lib.py` or `templates/harbor-task/float_reward.py`), and restrict `/tests` at verifier startup (`chmod 700 /tests`).

```python
fd, tmp = tempfile.mkstemp(prefix=".reward.", dir="/logs/verifier")
with os.fdopen(fd, "w", encoding="utf-8") as handle:
    handle.write(f"{score}\n")
    handle.flush()
    os.fchmod(handle.fileno(), 0o644)
    os.fsync(handle.fileno())
os.replace(tmp, "/logs/verifier/reward.txt")
```

---

### 6. `snapshot-debian-org` & `unguarded-nproc-build` — Fragile Archive Mirrors and Unclamped `-j $(nproc)`

**Rejected:** `snapshot.debian.org` triggers global HTTP 509 rate limits during builds, and passing raw `$(nproc)` to `cmake --build -j` / `make -j` / `ninja -j` / `cargo build -j` spawns host-core-count compilers inside a CPU/RAM-limited container, causing OOM kills.

```dockerfile
RUN sed -i 's|deb.debian.org|snapshot.debian.org/archive/debian/20260101T000000Z|g' /etc/apt/sources.list
```

```bash
cmake --build build -j "$(nproc)"  # Anti-pattern: ignores cgroup cpu.max quota
```

**Compliant:** Use standard distribution mirrors with pinned package requirements in `environment/lock/`, and clamp build parallelism against cgroup `cpu.max`.

```bash
cgroup_cpus() {
  local raw quota period
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r raw period < /sys/fs/cgroup/cpu.max || true
    if [ "${raw:-max}" != "max" ] && [ "${period:-0}" -gt 0 ]; then
      echo $(( (raw + period - 1) / period ))
      return
    fi
  fi
  nproc
}
JOBS="$(cgroup_cpus)"
cmake --build build -j "$JOBS"
```

---

### 7. `short_timing_window` — Unguarded `< 5`-Round Micro-Timing Benchmarks

**Rejected:** Performance tasks (`task_type = "performance"`) that time 1–2 cold iterations without warmup or median aggregation flake under host jitter and allow noisy regressions to pass.

```python
rounds = 2  # Anti-pattern: too few rounds, no warmup, no median
t0 = time.perf_counter()
for _ in range(rounds):
    run_kernel(x)
elapsed = (time.perf_counter() - t0) / rounds
assert elapsed < 0.05
```

**Compliant:** Warm up first, run at least 5 timed rounds (with CUDA synchronization / `torch.cuda.Event` on GPU), and gate on the median (or trimmed mean) against a calibrated threshold.

```python
import statistics, time

for _ in range(3):  # warmup
    run_kernel(x)

rounds = 9
samples_ms = []
for _ in range(rounds):
    t0 = time.perf_counter()
    run_kernel(x)
    samples_ms.append((time.perf_counter() - t0) * 1000.0)

median_ms = statistics.median(samples_ms)
assert median_ms <= 12.0, f"median latency {median_ms:.2f}ms exceeded 12.0ms budget"
```

---

### 8. `S2_CHECKLIST_SATURATION` — Over-Specified 30-Bullet Recipe Prompts

**Rejected:** A 5,000-character prompt with 30 step-by-step bullets naming every file, function, and edge case turns a frontier engineering task into mechanical transcription (leading to 5/5 saturation across models).

```markdown
- Open `pkg/engine/cache.py` and add a field `self._pending_evictions = OrderedDict()` in `__init__`
- In `allocate_block()`, check `if len(self._pending_evictions) > self.limit:` ...
- Rename helper `_flush_blocks` to `_flush_pending_blocks` and pass `force=True` ...
... (27 more prescriptive bullets)
```

**Compliant:** Specify the **symptom, observable contract, boundary conditions, and acceptance invariants** concisely (typically 900–2,800 chars, <= 12 bullets), leaving architecture and decomposition to the engineer.

```markdown
Under concurrent prefix-cache eviction, blocks referenced by in-flight requests can be reclaimed prematurely, causing assertion failures or corrupted KV reads.

Fix KV block lifecycle management in `/workspace/repo` so that:
- Blocks referenced by any active or queued request are never evicted until released.
- Memory accounting stays consistent across cancellation, preemption, and completion.
- Throughput under high cache pressure does not regress below the baseline contract.
```

---

## Escape Hatch Policy (`# verifier-allow`)

Rare, legitimate exceptions (for example, checking that a generated schema file is valid Python syntax, or patching a specific third-party hook) may opt out of a Gate 3 AST rule using an inline comment on the flagged line or the immediately preceding line:

```python
# verifier-allow: source-scan (validates generated codegen output syntax only)
ast.parse(generated_kernel_source)
```

- A concrete parenthesized justification (`>= 5` characters) is **mandatory**.
- Bare `# verifier-allow: source-scan` comments without a reason are rejected.
- Security rules in Gate 2 (`reward-mode-0600`, root agent execution, network isolation, root `chmod -R /workspace`) have **no escape hatch**.
