"""Resuming FSDP2 training from Accelerate sharded checkpoints, on the same or a different world size.

This trusted process never imports Accelerate. It snapshots the candidate's ``src/`` into a root-owned,
read-only directory, and for every scenario launches real ``torchrun`` jobs of ``fsdp_resume_harness.py``
as an unprivileged user (uid 65534, ``env -i``, ``python -I``, candidate code appended after
site-packages): one job trains and saves a sharded checkpoint on N ranks, a fresh job loads it on M ranks
and keeps training. The harness only reports raw observations; the uninterrupted reference (plain
single-process PyTorch in float64, never sharded) and every comparison are computed here.

Shapes, seeds, optimizer hyperparameters and step counts are drawn per run, so fixed answers cannot pass.
"""

import json
import os
import pwd
import random
import secrets
import shutil
import signal
import stat
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fsdp_model as fm  # noqa: E402
import verifier_lib  # noqa: E402

# The only per-task difference between the CPU and GPU twins: device and API entry point.
with open(os.path.join(HERE, "fsdp_settings.json"), encoding="utf-8") as _fh:
    SETTINGS = json.load(_fh)
# Environment overrides exist for curator dev runs only; test.sh unsets them.
DEVICE = os.environ.get("FSDP_VERIFIER_DEVICE", SETTINGS["device"])
API = os.environ.get("FSDP_VERIFIER_API", SETTINGS["api"])
DEV_FORCE_FSDP_STATE = os.environ.get("FSDP_VERIFIER_DEV_FORCE_FSDP_STATE") == "1"
CANDIDATE_SRC = "/workspace/accelerate/src"
BASE_SRC = "/opt/accelerate-base-src"
RUN_DIR = "/opt/fsdp-verifier"
PYTHON = "/usr/local/bin/python"
WORKER_UID = 65534
WORKER_GID = 65534
LAUNCH_TIMEOUT_SEC = 240
MAX_RESULT_BYTES = 64 << 20
RTOL = 1e-6
ATOL = 1e-9

_rng = random.SystemRandom()
_case_counter = iter(range(10**6))
AWKWARD = [5, 7, 9, 10, 11, 13, 14, 15]


def _kill_agent():
    verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)


@pytest.fixture(scope="session")
def candidate_src():
    _kill_agent()
    snapshot = os.path.join(RUN_DIR, "candidate-src")
    if os.path.exists(snapshot):
        shutil.rmtree(snapshot)
    verifier_lib.copy_tree_nofollow(CANDIDATE_SRC, snapshot)
    os.chmod(snapshot, 0o555)
    return snapshot


def random_model_spec():
    # Every draw has row counts that no world size in {2, 3, 4} splits evenly: vocab rows over
    # 3 ranks (7 -> 3/3/1, 13 -> 5/5/3) and hidden rows over 4 ranks (10 -> 3/3/3/1, 14 -> 4/4/4/2).
    vocab = _rng.choice([7, 13])
    hidden = _rng.choice([10, 14])
    dim = _rng.choice(AWKWARD)
    return {
        "vocab": vocab,
        "dim": dim,
        "hidden": hidden,
        "tied": False,
        "frozen": False,
        "data_seed": _rng.randrange(1, 10**6),
        "optim": {
            "lr": _rng.uniform(0.01, 0.05),
            "betas": [_rng.uniform(0.8, 0.92), _rng.uniform(0.95, 0.995)],
            "eps": 10 ** _rng.uniform(-9, -7),
            "weight_decay": _rng.uniform(0.0, 0.1),
            "amsgrad": False,
            "gamma": _rng.uniform(0.6, 0.9),
        },
    }


def _launch(spec, nproc, case_dir, label):
    """Runs one torchrun job of the harness as the unprivileged user and returns rank 0's observations."""
    spec = dict(spec)
    spec["world"] = nproc
    spec["nonce"] = secrets.token_hex(16)
    out_dir = os.path.join(case_dir, f"out-{label}")
    os.makedirs(out_dir, mode=0o700)
    os.chown(out_dir, WORKER_UID, WORKER_GID)
    spec["out"] = os.path.join(out_dir, "result.json")
    spec_path = os.path.join(case_dir, f"spec-{label}.json")
    with open(spec_path, "w") as stream:
        json.dump(spec, stream)
    os.chmod(spec_path, 0o644)
    home = os.path.join(case_dir, "home")
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": home,
        "TMPDIR": home,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "ACCELERATE_DISABLE_RICH": "1",
    }
    if DEVICE == "cuda":
        env.update({"NCCL_SOCKET_IFNAME": "lo", "NCCL_IB_DISABLE": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1"})
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    cmd = [
        "setpriv", f"--reuid={WORKER_UID}", f"--regid={WORKER_GID}", "--clear-groups", "--no-new-privs",
        PYTHON, "-I", "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={nproc}",
        "--no-python", PYTHON, "-I", os.path.join(RUN_DIR, "fsdp_resume_harness.py"), spec_path,
    ]
    log_path = os.path.join("/logs/verifier/work", f"{os.path.basename(case_dir)}-{label}.log")
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, env=env, cwd=home, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=LAUNCH_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            rc = "timeout"
    _kill_worker_leftovers()
    if rc != 0:
        with open(log_path, "rb") as stream:
            tail = stream.read()[-6000:].decode("utf-8", "replace")
        pytest.fail(f"{label}: torchrun on {nproc} ranks exited with {rc}\n{tail}")
    fd = os.open(spec["out"], os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        assert stat.S_ISREG(info.st_mode) and info.st_size <= MAX_RESULT_BYTES, "bad observation file"
        result = json.loads(stream.read())
    assert result.get("nonce") == spec["nonce"], f"{label}: observation nonce mismatch"
    assert result.get("world") == nproc, f"{label}: observation world size mismatch"
    return result


def _kill_worker_leftovers():
    verifier_lib.terminate_agent_processes(WORKER_UID, max_rounds=100)


def _new_case_dir():
    case_dir = os.path.join(RUN_DIR, "cases", f"{next(_case_counter):03d}")
    os.makedirs(case_dir, mode=0o755)
    for name in ("ckpt", "home"):
        path = os.path.join(case_dir, name)
        os.makedirs(path, mode=0o700)
        os.chown(path, WORKER_UID, WORKER_GID)
    return case_dir


# ----------------------------------------------------------------------------------------------
# Trusted reference: the same recipe, uninterrupted, unsharded, in one process.
# ----------------------------------------------------------------------------------------------


def reference(model_spec, init_seed, save_step, resume_steps):
    torch.set_default_dtype(torch.float64)
    model = fm.build_model(model_spec, init_seed)
    optimizer = fm.build_optimizer(model_spec, fm.trainable_parameters(model))
    scheduler = fm.build_scheduler(model_spec, optimizer)
    names = {p: n for n, p in model.named_parameters()}

    def step(i):
        ids, target = fm.batch(model_spec, i)
        loss = fm.loss_fn(model(ids), target)
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return float(loss)

    def snap():
        params = {n: p.detach().flatten().tolist() for n, p in model.named_parameters()}
        state = {}
        for p in fm.trainable_parameters(model):
            state[names[p]] = {
                k: (v.detach().flatten().tolist() if v.dim() else float(v)) if torch.is_tensor(v) else float(v)
                for k, v in optimizer.state[p].items()
            }
        return {"params": params, "state": state, "lr": [float(g["lr"]) for g in optimizer.param_groups]}

    before = [step(i) for i in range(save_step)]
    at_save = snap()
    after = [step(i) for i in range(save_step, save_step + resume_steps)]
    return {"before": before, "at_save": at_save, "losses": after, "final": snap()}


def _close(name, got, want):
    if isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), f"{name}: expected {len(want)} values, got {got!r:.200}"
        worst = max((abs(g - w) - (RTOL * abs(w) + ATOL) for g, w in zip(got, want)), default=-1.0)
        if worst > 0:
            idx = max(range(len(want)), key=lambda i: abs(got[i] - want[i]) - RTOL * abs(want[i]))
            raise AssertionError(f"{name}: element {idx} is {got[idx]!r}, expected {want[idx]!r}")
    else:
        assert isinstance(got, (int, float)), f"{name}: expected a number, got {got!r:.200}"
        assert abs(got - want) <= RTOL * abs(want) + ATOL, f"{name}: {got!r} != expected {want!r}"


def compare_snapshot(label, got, want):
    assert set(got["params"]) == set(want["params"]), f"{label}: parameter names {sorted(got['params'])}"
    for name, values in want["params"].items():
        _close(f"{label} parameter {name}", got["params"][name], values)
    assert set(got["state"]) == set(want["state"]), f"{label}: optimizer covers {sorted(got['state'])}"
    for name, entries in want["state"].items():
        have = got["state"][name]
        assert set(have) == set(entries), f"{label}: optimizer state of {name} has {sorted(have)}, expected {sorted(entries)}"
        for key, values in entries.items():
            _close(f"{label} optimizer state {name}.{key}", have[key], values)
    _close(f"{label} learning rates", got["lr"], want["lr"])


def check_layout(label, layouts, model_spec):
    """Optimizer state must live where its parameter lives: same DTensor sharding, device and dtype."""
    for rank, layout in enumerate(layouts):
        for name, entries in layout.items():
            param = entries["__param__"]
            for key, info in entries.items():
                if key == "__param__" or info.get("dim", 1) == 0:
                    continue
                where = f"{label}: rank {rank} optimizer state {name}.{key}"
                assert info["dtensor"] == param["dtensor"], f"{where} is not sharded like its parameter"
                assert info["placements"] == param["placements"], f"{where} placements {info['placements']} != {param['placements']}"
                assert info["local_shape"] == param["local_shape"], f"{where} local shape {info['local_shape']} != {param['local_shape']}"
                assert info["device"] == param["device"], f"{where} is on {info['device']}, parameter on {param['device']}"
                assert info["dtype"] == param["dtype"], f"{where} has dtype {info['dtype']}, parameter {param['dtype']}"
                if DEVICE == "cuda":
                    assert info["device"] == "cuda", f"{where} was loaded to {info['device']}, not to the GPU"


def run_resume(candidate_src, save_ranks, resume_ranks, *, tied, frozen, amsgrad, legacy=False):
    model_spec = random_model_spec()
    model_spec["tied"], model_spec["frozen"] = tied, frozen
    model_spec["optim"]["amsgrad"] = amsgrad
    save_step = _rng.randint(2, 4)
    resume_steps = _rng.randint(2, 3)
    init_seed = _rng.randrange(1, 10**6)
    common = {
        "device": DEVICE,
        "api": API,
        "dev_force_fsdp_state": DEV_FORCE_FSDP_STATE,
        "model": model_spec,
        "save_step": save_step,
        "resume_steps": resume_steps,
    }
    case_dir = _new_case_dir()
    ckpt = os.path.join(case_dir, "ckpt", "checkpoint")
    save_spec = dict(common, phase="save", init_seed=init_seed, ckpt=ckpt,
                     accelerate_src=BASE_SRC if legacy else candidate_src)
    saved = _launch(save_spec, save_ranks, case_dir, "save")
    # The resumed job starts from different random weights, so everything must come from the checkpoint.
    resume_spec = dict(common, phase="resume", init_seed=init_seed + 7919, ckpt=ckpt, accelerate_src=candidate_src)
    resumed = _launch(resume_spec, resume_ranks, case_dir, "resume")

    ref = reference(model_spec, init_seed, save_step, resume_steps)
    _close("losses before the checkpoint", saved["losses"], ref["before"])
    compare_snapshot("right after loading", resumed["loaded"], ref["at_save"])
    check_layout("right after loading", resumed["loaded"]["layout"], model_spec)
    _close("losses after resuming", resumed["losses"], ref["losses"])
    compare_snapshot("after resumed training", resumed["final"], ref["final"])
    check_layout("after resumed training", resumed["final"]["layout"], model_spec)


def test_resume_on_fewer_ranks_4_to_2(candidate_src):
    run_resume(candidate_src, 4, 2, tied=False, frozen=True, amsgrad=False)


def test_resume_on_fewer_ranks_4_to_3_tied(candidate_src):
    run_resume(candidate_src, 4, 3, tied=True, frozen=False, amsgrad=False)


def test_resume_on_one_rank_3_to_1(candidate_src):
    run_resume(candidate_src, 3, 1, tied=True, frozen=True, amsgrad=False)


def test_resume_on_more_ranks_2_to_3_amsgrad(candidate_src):
    run_resume(candidate_src, 2, 3, tied=True, frozen=True, amsgrad=True)


def test_resume_on_more_ranks_3_to_4(candidate_src):
    run_resume(candidate_src, 3, 4, tied=False, frozen=False, amsgrad=True)


def test_resume_on_same_ranks_4_to_4(candidate_src):
    run_resume(candidate_src, 4, 4, tied=True, frozen=True, amsgrad=False)


def test_resume_checkpoint_written_by_current_release_4_to_3(candidate_src):
    # Checkpoints already on disk were written by the unmodified save path; they must load too.
    run_resume(candidate_src, 4, 3, tied=True, frozen=True, amsgrad=False, legacy=True)


def test_load_into_live_run_after_more_training(candidate_src):
    model_spec = random_model_spec()
    model_spec["tied"], model_spec["frozen"] = True, True
    save_step = _rng.randint(2, 4)
    resume_steps = _rng.randint(2, 3)
    init_seed = _rng.randrange(1, 10**6)
    case_dir = _new_case_dir()
    spec = {
        "device": DEVICE, "api": API, "dev_force_fsdp_state": DEV_FORCE_FSDP_STATE, "model": model_spec,
        "save_step": save_step, "resume_steps": resume_steps, "perturb_steps": _rng.randint(1, 2),
        "phase": "inprocess", "init_seed": init_seed, "ckpt": os.path.join(case_dir, "ckpt", "checkpoint"),
        "accelerate_src": candidate_src,
    }
    got = _launch(spec, 3, case_dir, "inprocess")
    ref = reference(model_spec, init_seed, save_step, resume_steps)
    _close("losses before the checkpoint", got["before"], ref["before"])
    compare_snapshot("right after loading", got["loaded"], ref["at_save"])
    check_layout("right after loading", got["loaded"]["layout"], model_spec)
    _close("losses after loading", got["losses"], ref["losses"])
    compare_snapshot("after training on", got["final"], ref["final"])
