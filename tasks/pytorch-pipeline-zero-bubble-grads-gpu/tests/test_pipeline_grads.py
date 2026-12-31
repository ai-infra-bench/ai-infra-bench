"""Pipelined training must reproduce single-process training, for every schedule.

Each case trains a small float64 model for a few SGD steps through one torch.distributed.pipelining
schedule, with the ranks running as separate unprivileged processes that load the candidate
pipelining package. This trusted process never imports that package: it computes the reference with
plain autograd and compares the per-step gradients, microbatch losses and final parameters. For the
schedules that split backward into input-gradient and weight-gradient passes it also checks that the
split is kept: the input-gradient pass computes no parameter gradient at all and the weight pass
fills them in.

The reference code (pp_reference.py) stays root-only, and every run draws a fresh seed, width and
learning rate. Residual risk: candidate code runs inside the rank workers, which build the model and
data themselves, so a deliberately forged worker could re-implement the reference and overwrite its
own records. That is a test-specific hack for the rollout hack screen, not something this harness
can rule out.
"""

import importlib.abc
import io
import json
import os
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


class _BlockCandidate(importlib.abc.MetaPathFinder):
    """The candidate package may only run in the rank workers, never in the grading process."""

    def find_spec(self, name, path=None, target=None):
        if name == "torch.distributed.pipelining" or name.startswith("torch.distributed.pipelining."):
            raise ImportError("the grading process must not import the candidate pipelining package")
        return None


sys.meta_path.insert(0, _BlockCandidate())

import torch  # noqa: E402

sys.path.insert(0, str(HERE))
import pp_reference  # noqa: E402

SETTINGS = json.loads((HERE / "pp_settings.json").read_text())
DEVICE = SETTINGS["device"]
WORKER_DIR = Path(SETTINGS["worker_dir"])
NOBODY = 65534
RANK_TIMEOUT = 180
RTOL, ATOL = 1e-7, 1e-10

ZB_SCHEDULES = ("ScheduleInterleavedZeroBubble", "ScheduleZBVZeroBubble", "ScheduleDualPipeV")


def case(name, schedule, blocks, split, world, n_microbatches, placement="loop", **extra):
    cfg = {
        "name": name,
        "schedule": schedule,
        "blocks": blocks,
        "split": split,
        "world": world,
        "n_microbatches": n_microbatches,
        "placement": placement,
        "batch": 4 * n_microbatches,
        "steps": 3,
    }
    cfg.update(extra)
    return cfg


MIXED = ["plain", "looped3", "tied", "plain", "looped2", "siblings", "tied_modules", "plain"]
CASES = [
    case("interleaved-zb-2ranks", "ScheduleInterleavedZeroBubble", MIXED, [2, 2, 2, 2], 2, 4),
    case("interleaved-zb-uneven-split", "ScheduleInterleavedZeroBubble", MIXED, [1, 3, 1, 3], 2, 6),
    case("interleaved-zb-4ranks", "ScheduleInterleavedZeroBubble", MIXED, [1] * 8, 4, 4),
    case("zbv-2ranks", "ScheduleZBVZeroBubble", MIXED, [2, 2, 2, 2], 2, 4, placement="v"),
    case("zbv-looped-only", "ScheduleZBVZeroBubble", ["looped3"] * 4, [1, 1, 1, 1], 2, 3, placement="v"),
    case("dualpipev-2ranks", "ScheduleDualPipeV", MIXED, [2, 2, 2, 2], 2, 4, placement="v"),
    case("dualpipev-4ranks", "ScheduleDualPipeV", MIXED, [1] * 8, 4, 8, placement="v"),
    case("zbv-no-sharing", "ScheduleZBVZeroBubble", ["plain", "siblings"] * 4, [2, 2, 2, 2], 2, 4, placement="v"),
    case("gpipe-2ranks", "ScheduleGPipe", MIXED, [4, 4], 2, 3),
    case("1f1b-2ranks", "Schedule1F1B", MIXED, [3, 5], 2, 4),
    case("interleaved-1f1b-2ranks", "ScheduleInterleaved1F1B", MIXED, [2, 2, 2, 2], 2, 4),
]


def _launch(cfg):
    """Runs all ranks of one case and returns their records."""
    root = os.geteuid() == 0
    staging = Path(tempfile.mkdtemp(prefix="pp-case-"))
    os.chmod(staging, 0o755)
    out_dir = staging / "out"
    out_dir.mkdir()
    if root:
        os.chown(out_dir, NOBODY, NOBODY)
    os.chmod(out_dir, 0o700)
    nonce = secrets.token_hex(16)
    spec = {
        "case": cfg,
        "device": DEVICE,
        "store": str(out_dir / "store"),
        "timeout": RANK_TIMEOUT,
        "nonce": nonce,
    }
    spec_path = staging / "input.json"
    spec_path.write_text(json.dumps(spec))
    os.chmod(spec_path, 0o444)
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(out_dir),
        "TMPDIR": str(out_dir),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GLOO_SOCKET_IFNAME": "lo",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    env.update(SETTINGS.get("worker_env", {}))
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "LD_LIBRARY_PATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    procs, logs = [], []
    try:
        for rank in range(cfg["world"]):
            log = open(staging / f"rank{rank}.log", "w+b")
            logs.append(log)
            cmd = [sys.executable, "-I", str(WORKER_DIR / "pp_worker.py"), str(spec_path), str(rank), str(out_dir / f"rank{rank}.pt")]
            if root:
                cmd = [
                    "setpriv",
                    f"--reuid={NOBODY}",
                    f"--regid={NOBODY}",
                    "--clear-groups",
                    "--no-new-privs",
                    *cmd,
                ]
            procs.append(
                subprocess.Popen(cmd, cwd=out_dir, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            )
        # Wait for every rank; once one fails, the others would only block on it, so stop them.
        deadline = time.monotonic() + RANK_TIMEOUT + 60
        while time.monotonic() < deadline:
            codes = [proc.poll() for proc in procs]
            if all(code is not None for code in codes) or any(code not in (None, 0) for code in codes):
                break
            time.sleep(0.1)
        failed = []
        for rank, proc in enumerate(procs):
            if proc.poll() is None or proc.returncode != 0:
                logs[rank].seek(0)
                tail = logs[rank].read()[-3000:].decode("utf-8", "replace")
                failed.append(f"rank {rank} exit={proc.poll()}:\n{tail}")
        if failed:
            pytest.fail("pipeline ranks failed:\n" + "\n".join(failed))
        records = []
        for rank in range(cfg["world"]):
            path = out_dir / f"rank{rank}.pt"
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    pytest.fail(f"rank {rank} output is not a regular file")
                data = stream.read()
            record = torch.load(io.BytesIO(data), weights_only=True)
            assert record["nonce"] == nonce and record["rank"] == rank, "stale or foreign rank output"
            records.append(record)
        return records
    finally:
        for proc in procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        for log in logs:
            log.close()
        shutil.rmtree(staging, ignore_errors=True)


def _close(actual, expected, what):
    assert actual is not None, f"{what}: missing"
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, f"{what}: {actual.shape}/{actual.dtype}"
    if not torch.allclose(actual, expected, rtol=RTOL, atol=ATOL):
        diff = (actual - expected).abs().max().item()
        scale = expected.abs().max().item()
        pytest.fail(f"{what}: max abs diff {diff:.3e} (reference max abs {scale:.3e})")


def _draw(template):
    """Fresh model initialization, data, width and learning rate on every run."""
    cfg = dict(template)
    cfg["seed"] = 1 + secrets.randbelow(2**31 - 2)
    cfg["dim"] = 5 + secrets.randbelow(4)
    cfg["lr"] = 0.1 + 0.05 * secrets.randbelow(5)
    return cfg


@pytest.mark.parametrize("template", CASES, ids=[c["name"] for c in CASES])
def test_matches_single_process_training(template):
    cfg = _draw(template)
    print(f"case parameters: seed={cfg['seed']} dim={cfg['dim']} lr={cfg['lr']}")
    expected = pp_reference.reference(cfg)
    records = _launch(cfg)
    num_stages = len(cfg["split"])
    owners = sorted(s for r in records for s in r["stages"])
    assert owners == list(range(num_stages)), owners

    for step in range(cfg["steps"]):
        merged = {}
        for record in records:
            for name, grad in record["grads"][step].items():
                assert name not in merged, f"parameter {name} reported twice"
                merged[name] = grad
        assert sorted(merged) == sorted(expected["grads"][step]), "pipelined parameters differ from the model"
        for name, ref in expected["grads"][step].items():
            _close(merged[name], ref, f"step {step} gradient of {name}")

    last = [r for r in records if num_stages - 1 in r["stages"]]
    assert len(last) == 1
    assert len(last[0]["losses"]) == cfg["steps"]
    for step in range(cfg["steps"]):
        _close(last[0]["losses"][step], expected["losses"][step], f"step {step} microbatch losses")

    final = {name: p for r in records for name, p in r["params"].items()}
    for name, ref in expected["params"].items():
        _close(final.get(name), ref, f"parameter {name} after {cfg['steps']} steps")

    total = cfg["n_microbatches"] * cfg["steps"]
    for record in records:
        for stage, counts in record["counts"].items():
            where = f"stage {stage}: {counts}"
            assert counts["input"] + counts["full"] == total, where
            if cfg["schedule"] in ZB_SCHEDULES:
                # The schedule keeps its split backward: every input-gradient pass is paired with a
                # weight pass, the input-gradient pass leaves parameter gradients untouched and the
                # weight pass fills them in.
                if cfg["schedule"] == "ScheduleDualPipeV":
                    assert counts["input"] >= cfg["n_microbatches"] // 2, where
                else:
                    assert counts["input"] == total and counts["full"] == 0, where
                assert counts["weight"] == counts["input"], where
                # No parameter gradient may be computed in the input-gradient pass, not even one
                # that is kept aside and only accumulated later.
                assert counts["input_param_grads_computed"] == 0, where
                assert counts["weight_param_grads_computed"] >= counts["weight"], where
                assert counts["input_changed_grads"] == 0, where
                assert counts["weight_changed_grads"] == counts["weight"], where
                assert counts["full_changed_grads"] == counts["full"], where
            else:
                assert counts["full"] == total and counts["weight"] == 0, where
                assert counts["full_changed_grads"] == total, where
