"""Trainer runs on FSDP2-sharded models must match single-process training.

This trusted process never imports Transformers. For every scenario it writes a tiny randomized
Qwen3 checkpoint, token ids and training arguments, then runs ``fsdp_harness.py`` twice:

- the reference, on one process with the whole global batch, as ``nobody``, importing a copy of the
  Base ``src/transformers`` tree that is exported from Git and checked here against the Base tree
  hash, so neither the candidate's tree nor anything it planted is involved;
- the candidate, under ``torchrun`` with ``--nproc-per-node`` ranks, with the model sharded at load
  time by ``DistributedConfig`` (FSDP2, and HSDP in one scenario). It imports a root-owned read-only
  snapshot of the candidate's ``src/transformers`` (symlinks and special files rejected), never the
  live checkout.

Every run is unprivileged: ``setpriv`` to ``nobody`` with no new privileges, ``env -i`` with a fixed
environment, ``python -I -S`` for the launcher and each rank (see ``fsdp_harness._isolate``), and a
fresh scratch directory as its only writable place. This process reads the results back with
``O_NOFOLLOW`` and size limits.

Rank 0 reports the per-step losses and gradient norms, evaluation losses, the layout of every
parameter, the modules that hold full weights between a training forward and its backward, and
the final full parameters (safetensors). Every comparison happens here, at the tolerances the
instruction states. The mixed-precision scenario cannot be matched exactly by a float32 reference,
so it compares two candidate runs, with and without a forward pass before training, and checks the
losses loosely against the reference.

``verifier_config.json`` selects the device: ``cpu`` (gloo) for this task, ``cuda`` (NCCL) for the
GPU variant, which also adds the GPU-only scenarios listed there.
"""

import hashlib
import json
import math
import os
import random
import shutil
import signal
import stat
import subprocess
import sys
import tarfile

from pathlib import Path

import pytest
import torch
import verifier_lib
from safetensors.torch import load_file

NOBODY_UID = 65534
NOBODY_GID = 65534
REPO = "/workspace/transformers"
BASE_COMMIT = "3117d533fd96de2ca7052a507bc1958d8de012a9"
# `git rev-parse 3117d533fd96de2ca7052a507bc1958d8de012a9:src/transformers`
BASE_SRC_TREE = "53c7e3025e529c8cc2bacd1b898b1df562f1493b"
# test.sh installs the harness here, readable by the candidate; /tests itself stays root-only.
RUN_DIR = "/opt/fsdp-verifier"
HARNESS = os.path.join(RUN_DIR, "fsdp_harness.py")
REFERENCE_ROOT = os.path.join(RUN_DIR, "reference")
REFERENCE_SRC = os.path.join(REFERENCE_ROOT, "src")
CANDIDATE_ROOT = os.path.join(RUN_DIR, "candidate")
CANDIDATE_SRC = os.path.join(CANDIDATE_ROOT, "src")
LOG_DIR = "/logs/verifier/work"
RUN_TIMEOUT_SEC = 900
MAX_RESULT_BYTES = 16 << 20
MAX_PARAMS_BYTES = 64 << 20

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verifier_config.json")) as _stream:
    CONFIG = json.load(_stream)
DEVICE = CONFIG["device"]

# Tolerances stated in the instruction.
STEP_RTOL, STEP_ATOL = 1e-3, 1e-5  # per-step training loss and gradient norm, evaluation losses
PARAM_RTOL, PARAM_ATOL = 1e-3, 1e-3  # final parameters
MP_PARAM_ATOL = 1e-4  # mixed precision: with vs without a forward pass before training
MP_LOSS_RTOL = 2e-2  # mixed precision: losses against the float32 reference


def _kill(uid):
    verifier_lib.terminate_agent_processes(uid, max_rounds=100)


def _demote(uid, gid):
    def preexec():
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)

    return preexec


def _git_blob_sha(path):
    with open(path, "rb") as stream:
        data = stream.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _git_tree_sha(path):
    """The Git tree hash of a directory of regular files and directories."""
    entries = []
    for name in os.listdir(path):
        full = os.path.join(path, name)
        info = os.lstat(full)
        if stat.S_ISDIR(info.st_mode):
            entries.append((name + "/", b"40000", name, _git_tree_sha(full)))
        elif stat.S_ISREG(info.st_mode):
            mode = b"100755" if info.st_mode & 0o100 else b"100644"
            entries.append((name, mode, name, _git_blob_sha(full)))
        else:
            raise AssertionError(f"unexpected entry in the reference tree: {full}")
    entries.sort(key=lambda entry: entry[0].encode())
    body = b"".join(mode + b" " + name.encode() + b"\0" + bytes.fromhex(sha) for _, mode, name, sha in entries)
    return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()


@pytest.fixture(scope="session")
def reference_src():
    """Exports Base ``src/transformers`` from the repository's objects and verifies its tree hash.

    Git runs as ``nobody`` in a fresh bare repository that only borrows the object store, so no
    configuration, hook or attribute of the candidate's repository is used; the result is accepted
    only if it hashes to the Base tree.
    """
    shutil.rmtree(REFERENCE_ROOT, ignore_errors=True)
    git_dir = os.path.join(RUN_DIR, "reference-git")
    shutil.rmtree(git_dir, ignore_errors=True)
    env = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
    subprocess.run(["git", "init", "-q", "--bare", git_dir], check=True, env=env)
    with open(os.path.join(git_dir, "objects", "info", "alternates"), "w") as stream:
        stream.write(os.path.join(REPO, ".git", "objects") + "\n")
    for parent, dirs, files in os.walk(git_dir):
        for name in dirs:
            os.chmod(os.path.join(parent, name), 0o755)
        for name in files:
            os.chmod(os.path.join(parent, name), 0o644)
    archive = os.path.join(RUN_DIR, "reference.tar")
    with open(archive, "wb") as out:
        proc = subprocess.run(
            ["git", f"--git-dir={git_dir}", "archive", "--format=tar", BASE_SRC_TREE],
            stdout=out,
            stderr=subprocess.PIPE,
            env=env,
            cwd="/",
            preexec_fn=_demote(NOBODY_UID, NOBODY_GID),
            timeout=600,
        )
    assert proc.returncode == 0, f"cannot export the Base tree: {proc.stderr.decode(errors='replace')[-2000:]}"
    target = os.path.join(REFERENCE_SRC, "transformers")
    os.makedirs(target)
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    os.unlink(archive)
    assert _git_tree_sha(target) == BASE_SRC_TREE, "the exported reference does not match the Base tree"
    for parent, dirs, files in os.walk(REFERENCE_ROOT):
        os.chmod(parent, 0o555)
        for name in files:
            path = os.path.join(parent, name)
            os.chmod(path, 0o444)
    return REFERENCE_SRC


@pytest.fixture(scope="session")
def candidate_src():
    """Snapshots the candidate's ``src/transformers`` into a root-owned read-only tree.

    test.sh has stopped every agent process, so the tree no longer changes. Each path component is
    checked to be a real directory, and the copy opens every entry with ``O_NOFOLLOW`` and rejects
    symlinks, FIFOs, sockets and devices.
    """
    shutil.rmtree(CANDIDATE_ROOT, ignore_errors=True)
    source = REPO
    for part in ("", "src", "transformers"):
        source = os.path.join(source, part) if part else source
        if not stat.S_ISDIR(os.lstat(source).st_mode):
            pytest.fail(f"{source} is not a directory")
    os.makedirs(CANDIDATE_SRC, mode=0o755)
    try:
        verifier_lib.copy_tree_nofollow(Path(source), Path(CANDIDATE_SRC) / "transformers", strict=True)
    except ValueError as exc:
        pytest.fail(f"cannot snapshot the candidate's src/transformers: {exc}")
    for path in (CANDIDATE_SRC, CANDIDATE_ROOT):
        os.chmod(path, 0o555)
    return CANDIDATE_SRC


def _read_bounded(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise AssertionError(f"{path} is not a regular file of bounded size")
        return stream.read()


def _run(tag, spec, nproc=None):
    """Runs the harness as ``nobody`` and returns (result, params) read back by this process.

    ``nproc`` ranks under ``torchrun`` for the candidate, one process otherwise.
    """
    case_dir = os.path.join(RUN_DIR, "cases", tag)
    shutil.rmtree(case_dir, ignore_errors=True)
    os.makedirs(case_dir, mode=0o755)
    # The run's only writable place, fresh for every run.
    out_dir = os.path.join(case_dir, "out")
    os.makedirs(out_dir)
    os.chown(out_dir, NOBODY_UID, NOBODY_GID)
    os.chmod(out_dir, 0o700)
    spec = dict(spec, nonce=os.urandom(16).hex())
    spec_path = os.path.join(case_dir, "spec.json")
    with open(spec_path, "w") as stream:
        json.dump(spec, stream)
    os.chmod(spec_path, 0o644)
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": out_dir,
        "TMPDIR": out_dir,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "HF_HOME": os.path.join(out_dir, "hf"),
    }
    env.update(CONFIG.get("env", {}))
    python = [sys.executable, "-I", "-S"]
    if nproc is None:
        # The reference and the checkpoint writer: one process. It must see exactly one device: with several
        # visible GPUs the Trainer would wrap the model in DataParallel and change the batch.
        if DEVICE == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = "0"
        cmd = [*python, HARNESS, spec_path, out_dir]
    else:
        # The launcher and every rank it starts run `python -I -S` on the harness (--no-python: no implicit
        # interpreter, which would run site start-up).
        cmd = [*python, HARNESS, "--launch", "--standalone", f"--nproc-per-node={nproc}", "--no-python",
               *python, HARNESS, spec_path, out_dir]
    cmd = ["setpriv", f"--reuid={NOBODY_UID}", f"--regid={NOBODY_GID}", "--clear-groups", "--no-new-privs",
           "env", "-i", *(f"{key}={value}" for key, value in sorted(env.items())), *cmd]
    os.makedirs(LOG_DIR, exist_ok=True)
    # The scenario as run, so a failure can be replayed.
    with open(os.path.join(LOG_DIR, f"{tag}.spec.json"), "w") as stream:
        json.dump(spec, stream)
    log_path = os.path.join(LOG_DIR, f"{tag}.log")
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                cwd=out_dir, env={"PATH": "/usr/bin:/bin"})
        try:
            rc = proc.wait(timeout=RUN_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            rc = None
        finally:
            _kill(NOBODY_UID)
    if rc is None:
        raise AssertionError(f"{tag} did not finish within {RUN_TIMEOUT_SEC}s")
    result_path = os.path.join(out_dir, "result.json")
    params_path = os.path.join(out_dir, "params.safetensors")
    if rc != 0 or not os.path.lexists(result_path):
        tail = open(log_path, errors="replace").read()[-3000:]
        raise AssertionError(f"{tag} failed (exit code {rc})\n{tail}")
    result = json.loads(_read_bounded(result_path, MAX_RESULT_BYTES))
    if not isinstance(result, dict) or result.get("nonce") != spec["nonce"]:
        raise AssertionError(f"{tag}: the result does not belong to this run")
    if spec["role"] == "checkpoint":
        return result, None
    blob = _read_bounded(params_path, MAX_PARAMS_BYTES)
    copy = os.path.join(case_dir, "params.safetensors")
    with open(copy, "wb") as stream:
        stream.write(blob)
    return result, load_file(copy)


def _scenario(name, world, actions, *, model="qwen3", replicate=1, accum=1, tie=False, plan=None, freeze=(), mixed=False):
    rng = random.Random(int.from_bytes(os.urandom(8), "little"))
    seed = rng.randrange(1 << 30)
    vocab = rng.randrange(90, 140)
    if tie:
        # The instruction scopes tied embeddings to vocabulary sizes divisible by the FSDP size.
        vocab -= vocab % (world // replicate)
    heads, head_dim = 3, rng.choice([8, 12])
    model_config = {
        "model_type": model,
        "vocab_size": vocab,
        "hidden_size": rng.choice([36, 39, 42, 45, 51]),
        "intermediate_size": rng.randrange(40, 80),
        "num_hidden_layers": 2,
        "num_attention_heads": heads,
        "num_key_value_heads": 1,
        "head_dim": head_dim,
        "max_position_embeddings": 64,
        "tie_word_embeddings": tie,
    }
    per_rank, steps, seq = 2, 3, rng.randrange(8, 15)
    rows = world * per_rank * accum * steps
    train_ids = [[rng.randrange(vocab) for _ in range(seq)] for _ in range(rows)]
    eval_ids = [[rng.randrange(vocab) for _ in range(seq)] for _ in range(world * per_rank * 2)]
    names = {}
    if freeze:
        names = {"freeze": list(freeze)}
    return {
        "name": name,
        "world": world,
        "replicate": replicate,
        "mixed": mixed,
        "tie": tie,
        "plan": plan,
        "steps": steps,
        "checkpoint": {"role": "checkpoint", "seed": seed, "model_config": model_config},
        "spec": {
            "seed": seed,
            "device": DEVICE,
            "world": world,
            "dp_size": world,
            "train": {"input_ids": train_ids, "labels": train_ids},
            "eval": {"input_ids": eval_ids, "labels": eval_ids},
            "probe_input_ids": eval_ids[: world * per_rank],
            "per_rank_train_batch": per_rank,
            "per_rank_eval_batch": per_rank,
            "actions": actions,
            "parallel": {"fsdp_size": world // replicate, "dp_replicate_size": replicate, "fsdp_plan": plan,
                         "mixed_precision": mixed},
            "training_args": {
                "max_steps": steps,
                "learning_rate": rng.choice([5e-3, 1e-2]),
                "gradient_accumulation_steps": accum,
                "max_grad_norm": rng.choice([0.3, 0.5, 0.8]),
                "lr_scheduler_type": "linear",
                "warmup_steps": 0,
                "seed": seed,
                "data_seed": seed,
            },
            **names,
        },
    }


SCENARIOS = {
    "evaluate_then_train_fsdp2": dict(world=2, actions=["evaluate", "train"]),
    "evaluate_then_train_fsdp3_grad_accum": dict(world=3, actions=["evaluate", "train"], accum=2),
    "predict_then_train_fsdp4": dict(world=4, actions=["predict", "train"]),
    "own_forward_then_train_fsdp2": dict(world=2, actions=["forward", "train"]),
    "evaluate_then_train_hsdp2x2_grad_accum": dict(
        world=4, model="llama", replicate=2, actions=["evaluate", "train"], accum=2
    ),
    "evaluate_then_train_tied_embeddings_fsdp3": dict(world=3, model="llama", tie=True, actions=["evaluate", "train"]),
    "evaluate_then_train_custom_plan_fsdp2": dict(
        world=2, model="llama", plan={"model.embed_tokens": "keep_full_weight"}, actions=["evaluate", "train"]
    ),
    "evaluate_then_train_frozen_params_fsdp3": dict(
        world=3, freeze=["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"],
        actions=["evaluate", "predict", "train"],
    ),
    "train_evaluate_train_fsdp2": dict(world=2, actions=["train", "evaluate", "train"]),
    "train_only_fsdp4": dict(world=4, actions=["train"]),
}
SCENARIOS.update({name: dict(kwargs) for name, kwargs in CONFIG.get("extra_scenarios", {}).items()})
MIXED = {"evaluate_then_train_mixed_precision_fsdp2": dict(world=2, actions=["evaluate", "train"], mixed=True)}
MIXED.update({name: dict(kwargs) for name, kwargs in CONFIG.get("extra_mixed_scenarios", {}).items()})


def _limit_world(world):
    if world > CONFIG["max_world"]:
        raise AssertionError(f"scenario needs {world} ranks, the verifier allows {CONFIG['max_world']}")


def _prepare(case, reference_src, candidate_src):
    name = case["name"]
    checkpoint_spec = dict(case["checkpoint"], device="cpu", reference_src=reference_src)
    _run(f"{name}-checkpoint", checkpoint_spec)
    source = os.path.join(RUN_DIR, "cases", f"{name}-checkpoint", "out", "checkpoint")
    checkpoint = os.path.join(RUN_DIR, "checkpoints", name)
    os.makedirs(os.path.dirname(checkpoint), mode=0o755, exist_ok=True)
    shutil.rmtree(checkpoint, ignore_errors=True)
    verifier_lib.copy_tree_nofollow(source, checkpoint)
    return dict(case["spec"], checkpoint=checkpoint, reference_src=reference_src, candidate_src=candidate_src)


def _expected_full(case):
    held = {"lm_head", "model.norm"}
    if case["tie"]:
        held.add("model.embed_tokens")
    for module, style in (case["plan"] or {}).items():
        if style == "keep_full_weight":
            held.add(module)
    return sorted(held)


def _close(actual, expected, rtol, atol, what):
    if not (math.isfinite(actual) and abs(actual - expected) <= atol + rtol * abs(expected)):
        raise AssertionError(f"{what}: {actual!r} vs reference {expected!r}")


def _check_steps(candidate, reference, steps, rtol, atol, losses_only=False):
    assert len(candidate["train"]) == len(reference["train"]), "a train() call reported no steps"
    for call, (got, want) in enumerate(zip(candidate["train"], reference["train"])):
        assert len(want) == steps, f"the reference logged {len(want)} steps, expected {steps}"
        assert len(got) == steps, f"train() call {call} logged {len(got)} steps, expected {steps}"
        for step, ((loss, norm), (ref_loss, ref_norm)) in enumerate(zip(got, want)):
            _close(loss, ref_loss, rtol, atol, f"train() call {call}, step {step + 1} loss")
            if not losses_only:
                _close(norm, ref_norm, rtol, atol, f"train() call {call}, step {step + 1} gradient norm")


def _check_layout(case, candidate):
    world, replicate = case["world"], case["replicate"]
    mesh = [world] if replicate == 1 else [replicate, world // replicate]
    placements = ["Shard(dim=0)"] if replicate == 1 else ["Replicate()", "Shard(dim=0)"]
    for name, info in candidate["layout"].items():
        assert info.get("dtensor") is True, f"{name} is no longer sharded"
        assert info.get("mesh") == mesh, f"{name} lives on mesh {info.get('mesh')}, expected {mesh}"
        assert info.get("placements") == placements, f"{name} has placements {info.get('placements')}"
    assert candidate["held_full_in_backward"] == _expected_full(case), (
        "modules holding full weights between forward and backward: "
        f"{candidate['held_full_in_backward']}, expected {_expected_full(case)}"
    )


def _check_params(candidate, reference, rtol, atol, what):
    assert sorted(candidate) == sorted(reference), f"{what}: parameter names differ"
    for name, ref in reference.items():
        got = candidate[name]
        assert got.shape == ref.shape and got.dtype == torch.float32, f"{what}: {name} has shape {tuple(got.shape)}"
        error = (got - ref).abs()
        bound = atol + rtol * ref.abs()
        if not bool(torch.isfinite(got).all()) or bool((error > bound).any()):
            worst = float((error - bound).max())
            raise AssertionError(f"{what}: {name} differs from the reference (worst excess {worst:.3g})")


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_sharded_training_matches_single_process(name, reference_src, candidate_src):
    case = _scenario(name, **SCENARIOS[name])
    _limit_world(case["world"])
    spec = _prepare(case, reference_src, candidate_src)
    reference, ref_params = _run(f"{name}-reference", dict(spec, role="reference"))
    candidate, cand_params = _run(f"{name}-candidate", dict(spec, role="candidate"), nproc=case["world"])
    for key in ("eval", "predict"):
        assert len(candidate[key]) == len(reference[key]), f"missing {key} results"
        for got, want in zip(candidate[key], reference[key]):
            _close(got, want, STEP_RTOL, STEP_ATOL, f"{key} loss")
    _check_steps(candidate, reference, case["steps"], STEP_RTOL, STEP_ATOL)
    _check_layout(case, candidate)
    _check_params(cand_params, ref_params, PARAM_RTOL, PARAM_ATOL, "final parameters")


@pytest.mark.parametrize("name", sorted(MIXED))
def test_mixed_precision_training_ignores_earlier_forward(name, reference_src, candidate_src):
    case = _scenario(name, **MIXED[name])
    _limit_world(case["world"])
    spec = _prepare(case, reference_src, candidate_src)
    reference, _ = _run(f"{name}-reference", dict(spec, role="reference"))
    plain_spec = dict(spec, role="candidate", actions=[a for a in spec["actions"] if a == "train"])
    plain, plain_params = _run(f"{name}-train-only", plain_spec, nproc=case["world"])
    candidate, cand_params = _run(f"{name}-candidate", dict(spec, role="candidate"), nproc=case["world"])
    _check_steps(candidate, reference, case["steps"], MP_LOSS_RTOL, 0.0, losses_only=True)
    _check_steps(candidate, plain, case["steps"], 0.0, MP_PARAM_ATOL)
    _check_layout(case, candidate)
    _check_params(cand_params, plain_params, 0.0, MP_PARAM_ATOL, "final parameters against training without the forward")
