"""Root-side comparison. Never import the submitted package here."""

import json
import os
import pwd
import secrets
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, "/tests")
from verifier_lib import (
    copy_tree_nofollow,
    run_unprivileged_observation_worker,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
    write_reward_atomic,
)


def reference(chunk, values):
    unit = 65536
    x, y, z = [v * unit for v in values[:3]]
    empty = [0, 12 * unit]
    mixed = [[False, True, False, True], [True, False, True, False]]
    full = [True] + [False] * 19
    first = [False, True, False] + [True] * 17
    second = [False, False] + [True] * 18

    def offload(keep):
        return [
            True,
            [True, True],
            [False, True],
            [[keep, False], [False, True]],
            chunk + 7,
            [x, y],
            [True, False],
            1,
        ]

    return {
        "default": [False, 1, chunk],
        "zero": [False, 1, chunk],
        "configuration": {
            "tags": ["a", "b", "_unfull_chunks"],
            "sizes": [8 * unit, 8 * unit, 12 * unit],
            "params": [False, 8192, 23, 45],
            "lazy": False,
            "invalid": [True] * 6,
        },
        "admission": {
            "initial": empty,
            "tails": [4, [False, True], [5 * unit, 12 * unit], [0, 4]],
            "main": [8, [True, False], [9 * unit, 12 * unit], [0, 8]],
            "released": empty,
            "mixed": [[True] * 4, [False] * 4, mixed, [4, 0], empty],
        },
        "prefix": {
            "hits": [chunk, 2 * chunk + 8, 2 * chunk + 8],
            "bytes": [x, x, z],
            "locked": [1, 3],
            "shared": [0, 3],
            "suffix": [1, 2],
            "prefix": [2, 0],
            "empty": [0, 28 * unit],
            "reader": [x],
            "short": [7, 7, 0],
        },
        "retry": {
            "hits": [2 * chunk + 8, 2 * chunk + 8, 4],
            "peer": [x, y],
            "held": [0, 3],
            "released": [2, 0],
            "current": [z],
            "last": [1, 0],
            "usage": [0, 28 * unit],
        },
        "eviction": [0.95, 0.05, 1, [full, first], [x], [full, second], 0],
        "offload": offload(True),
        "skip": offload(False),
    }


def main():
    logs = Path("/logs/verifier")
    sanitize_verifier_log_dir(logs)
    reward = logs / "reward.txt"
    write_reward_atomic(reward, 0)
    terminate_agent_processes(pwd.getpwnam("agent").pw_uid)
    chunk = secrets.choice([32, 64])
    values = secrets.SystemRandom().sample(range(1, 255), 8)
    expected = reference(chunk, values)
    with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
        stage = Path(tmp)
        stage.chmod(0o755)
        snapshot = stage / "source"
        copy_tree_nofollow(Path("/workspace/LMCache"), snapshot)
        worker = stage / "observe.py"
        shutil.copyfile("/tests/observe.py", worker)
        worker.chmod(0o444)
        os.chmod("/tests", 0o700)
        if Path("/solution").is_dir() and not Path("/solution").is_symlink():
            os.chmod("/solution", 0o700)
        result = run_unprivileged_observation_worker(
            worker,
            snapshot,
            {"seed": secrets.randbits(64), "chunk": chunk, "values": values},
            work_dir=stage / "run",
            timeout_sec=300,
            extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            required_keys=("run_nonce", *expected),
        )
        observed = result["observations"]
        failures = []
        for name, want in expected.items():
            got = observed[name]
            if json.dumps(got, sort_keys=True) != json.dumps(want, sort_keys=True):
                print(name, "expected", want, "observed", got)
                failures.append(name)
            else:
                print(name, "passed")
        if failures:
            print("Failed:", ", ".join(failures))
            return
    write_reward_atomic(reward, 1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("Verification incomplete:")
        traceback.print_exc()
