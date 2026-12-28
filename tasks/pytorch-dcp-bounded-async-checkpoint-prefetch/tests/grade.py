import json, pwd, secrets, shutil, tempfile, traceback
from pathlib import Path
from verifier_lib import (
    copy_tree_nofollow,
    run_unprivileged_observation_worker,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
    write_reward_atomic,
)

log = Path("/logs/verifier")
log.mkdir(parents=True, exist_ok=True)
terminate_agent_processes(pwd.getpwnam("agent").pw_uid)
sanitize_verifier_log_dir(log)
reward = log / "reward.txt"
write_reward_atomic(reward, 0)
x = [100 * i + secrets.randbelow(90) for i in range(14)]
with tempfile.TemporaryDirectory(dir="/opt") as tmp:
    root = Path(tmp)
    root.chmod(0o755)
    copy_tree_nofollow(Path("/workspace/pytorch"), root / "src")
    snap = root / "src/torch/distributed"
    worker = root / "observe.py"
    shutil.copyfile("/tests/observe.py", worker)
    worker.chmod(0o444)
    run = run_unprivileged_observation_worker(
        worker,
        snap,
        {"x": x},
        required_keys=("run_nonce", "source"),
        extra_env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    o = run["observations"]
    if o["source"] != str(snap / "checkpoint/__init__.py"):
        raise RuntimeError("not executing snapshot")
(log / "observations.json").write_text(json.dumps(o, indent=2))


def rows(k):
    return [[-1, v + 1, v + 2, -1] for v in x[:k]]


def check_pressure(case):
    assert "exception" not in case, case
    spans = case["spans"]
    assert len(spans) == 13
    order = [0, *range(13)]
    batches = {i: [spans[i], spans[j]] for i, j in zip(order[::2], order[1::2])}
    costs = {i: sum(b - a for _, a, b in group) for i, group in batches.items()}
    budget = costs[0] + costs[1]
    assert costs[5] > budget >= sum(costs[i] for i in (7, 9, 11))
    assert sorted(case["calls"]) == sorted([[g, "raise"] for g in batches.values()])
    assert not case["opens"] and case["result"] == [True, None]
    assert case["values"] == rows(13)
    started, ready, outstanding = set(), set(), set()
    committed = 0
    for event, i in case["trace"]:
        if event == "start":
            assert i in batches and i not in started
            started.add(i)
            outstanding.add(i)
            assert len(outstanding) <= 4 and len(started - ready) <= 3
            total = sum(costs[j] for j in outstanding)
            assert len(outstanding) == 1 or total <= budget, (
                outstanding, total, budget, case["trace"]
            )
            # Worker starts may race within an eligible group, but the
            # oversized batch is a boundary in both directions.
            if i == 5:
                assert committed == 6
            if i > 5:
                assert committed >= 8
        elif event == "ready":
            assert i in started - ready
            ready.add(i)
        else:
            assert event == "commit" and i == order[committed]
            current = order[committed // 2 * 2]
            assert current in ready
            committed += 1
            if committed % 2 == 0:
                outstanding.remove(current)
    assert committed == len(order) and not outstanding


def check_retry(case):
    assert "exception" not in case, case
    assert case["error"] == ["PermissionError", "transient"], case
    assert case["prefix"] == case["old"] == [-1, x[0] + 1, x[1] + 1, x[1] + 2] + [-1] * 5
    assert case["fresh"] == [-1] + [v + 1 for v in x[:6]] + [x[5] + 2, -1]
    spans = case["spans"]
    assert len(spans) == 6 and not case["opens"] and case["result"] == [True, None]
    assert sorted(case["calls"]) == [[spans[i:i + 2], "raise"] for i in (0, 2, 4)]


def check_shared(mode):
    case = o['shared' + mode]
    assert 'exception' not in case, (mode, case)
    spans, trace = case['spans'], case['trace']
    failure = mode == 'failure'
    peer = [0] if mode == 'io' else [0, 8]
    other = list(range(1, 4 if failure else 8))
    groups = [other] * (2 if failure else 1) + [peer]
    assert len(spans) == 9 and not case['opens']
    assert sorted(case['calls']) == sorted(
        [[spans[i]], 'raise'] for group in groups for i in group
    ), (mode, trace)
    for k, (indices, result) in enumerate(zip(groups, case['results'], strict=True)):
        failed = failure and k == 0
        prefix = indices[:1] if failed else indices
        assert result == [
            ['PermissionError', 'middle'] if failed else [True, None],
            [[op, str(i), True] for i in prefix for op in ('resolve', 'commit')],
            [rows(9)[i] if i in prefix else [-1] * 4 for i in indices],
        ], (mode, result)

    sizes = [end - start for _, start, end in spans]
    limit = sum(sizes[:4 if failure else 2])
    assert sizes[8] > limit
    active, pending = set(), set()
    returned = 0
    held = False
    for event, i in trace:
        if event == 'start':
            assert i not in pending and (i in peer or held), trace
            pending.add(i)
            active.add(i)
            assert len(active) <= (3 if failure else 2), ('reader I/O', trace)
            if mode != 'io' and len(pending) > 1:
                assert sum(sizes[j] for j in pending) <= limit, ('reader bytes', trace)
        elif event == 'ready':
            active.remove(i)
        elif event == 'commit':
            assert i not in active
            pending.remove(i)
        elif event == 'hold':
            assert i in pending and (i in active) == (mode == 'io')
            held = True
        elif event == 'release':
            assert held and returned == len(groups) - 1
            held = False
        else:
            assert event == 'return' and i == groups[returned][0]
            assert not active.intersection(groups[returned]), trace
            if failure and returned == 0:
                pending.remove(2)
                pending.remove(3)
            assert not pending.intersection(groups[returned]), trace
            returned += 1
    assert returned == len(groups) and not held and not pending and not active


def check():
    for mode in ('bytes', 'io', 'failure'):
        check_shared(mode)
    assert o["roundtrip"] == [x, "book", 1]
    errors, empty, batches = o["limits"]
    assert len(errors) == 5 and empty == [True, None] and len(batches) == 2
    for (spans, calls), limit in zip(batches, [1, 3500]):
        groups = []
        size = 0
        for span in spans:
            length = span[2] - span[1]
            if not groups or size + length > limit:
                groups.append([[], "raise"])
                size = 0
            groups[-1][0].append(span)
            size += length
        assert len(spans) == 6 and calls == groups
    c = o["custom"]
    events = []
    for i in [0, *range(8)]:
        if i == 3:
            events.append([True, "3", "bytes", 0, x[i]])
        else:
            events.extend(
                [
                    [True, str(i), "resolve"],
                    [True, str(i), "commit", [x[i] + 1, x[i] + 2]],
                ]
            )
    spans = [c["spans"][0], *c["spans"]]
    assert c["events"] == events and not c["opens"] and c["result"] == [True, None]
    assert c["plan"] == list(map(str, [0, *reversed(range(8))]))
    assert c["calls"] == [[spans[i : i + 3], "raise"] for i in range(0, 9, 3)]
    a = o["overlap"]
    assert a["result"] == [True, None] and a["values"] == rows(len(x))
    assert a["committed"] == list(map(str, range(len(x)))) and a["loads"] == [
        ["cpu", True]
    ] * len(x)
    assert a["peaks"] == [2, 2] and a["active"] == [0, 0]
    assert max(a["retained"]) <= 6 and not a["live"]
    assert sorted(i for i, _ in a["scheduled"]) == list(range(0, len(x), 2))
    for count, (_, commits) in enumerate(a["scheduled"], 1):
        assert count <= commits // 2 + 3
    check_pressure(o["pressure"])
    check_retry(o["retry"])
    from statistics import median

    p = o["parallel_copies"]
    samples = p["samples"]
    assert len(samples) == 5
    for sample in [p["warmup"], *samples]:
        assert sample["values"] == rows(6) and sample["peak"] <= 2, sample
    # Measure concurrency, not machine-dependent wall time.
    assert median(sample["peak"] for sample in samples) == 2, samples
    alias = o["copiesalias"]
    assert (
        alias["peak"] <= 1
        and alias["base"] == [-1] + [v + 1 for v in x[:6]] + [x[5] + 2] + [-1] * 24
    )
    assert o["copiesstrided"]["values"] == rows(6)
    for kind in ["disabled", "sync", "wrapped", "cached"]:
        assert o["fallback" + kind] == [0, ["/bucket/a"], rows(2)]
    for kind in ("corrupt", "multiple"):
        case = o["coupled_failure" + kind]
        responses = case["responses"]
        assert sorted(responses) == [0, 3, 6], case
        assert responses.index(6) < responses.index(3), case
        assert case["error"] and not case["opens"], case
        if kind == "multiple":
            assert case["error"] == ["PermissionError", "middle"], case
        assert case["events"] == [
            [op, str(i)] for i in range(3) for op in ("resolve", "commit")
        ], case
        assert case["values"] == rows(3) + [[-1] * 4] * 6, case
    for kind in ["raised", "inline", "few", "many", "short", "long", "bad", "shape"]:
        error, count, opens, first = o["fault" + kind]
        assert error and count == 1 and not opens, kind
        if kind in ("raised", "inline"):
            assert error == ["PermissionError", "remote"]
        if kind not in ("bad", "shape"):
            assert first == [-1] * 4, kind


try:
    check()
except Exception:
    traceback.print_exc()
    for key, item in o.items():
        if isinstance(item, dict) and "exception" in item:
            print(key, item["exception"])
else:
    print("All checkpoint observations matched")
    write_reward_atomic(reward, 1)
