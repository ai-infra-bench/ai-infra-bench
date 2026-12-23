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


def check():
    assert o["roundtrip"] == [x, "book", 1]
    errors, empty, batches = o["limits"]
    assert len(errors) == 4 and empty == [True, None] and len(batches) == 2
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
    p = o["copiesparallel"]
    assert p["peak"] == 2 and p["values"] == rows(6)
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
