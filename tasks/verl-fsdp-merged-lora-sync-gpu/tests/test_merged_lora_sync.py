"""Merged-LoRA rollout weight sync of verl's FSDP2 engine.

This trusted process never imports candidate code. For every scenario it writes a random Qwen2 checkpoint and
random LoRA adapters, runs ``sync_harness.py`` under torchrun as the unprivileged agent user against a
root-owned, read-only snapshot of the candidate's ``verl`` package, and reads back what the rollout engine
received and the trainer's state around every sync. Expected values are computed here with PEFT itself
(``merge_adapter`` on a single-process copy of the model), never by candidate code.

Scenarios: world sizes 2, 3 and 4 with uneven shards, float32 and bfloat16 training weights, tied and untied
embeddings, adapters set directly and adapters moved by real optimizer steps, consumers that stop early by
closing the stream or by failing, a peak-memory bound, and the unchanged merge=False and non-LoRA paths.
"""

import json
import os
import pwd
import random
import shutil
import signal
import stat
import subprocess
import sys

import pytest
import torch
import verifier_lib
from peft import LoraConfig, TaskType, get_peft_model
from peft.tuners.lora import LoraLayer
from safetensors.torch import load as load_safetensors
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

CANDIDATE_USER = "agent"
VERL_SRC = "/workspace/verl/verl"
RUN_ROOT = "/opt/verl-verifier"
HARNESS = os.path.join(RUN_ROOT, "sync_harness.py")
LOG_DIR = "/logs/verifier/work"
SCENARIO_TIMEOUT_SEC = int(os.environ.get("VERIFIER_SCENARIO_TIMEOUT_SEC", "1200"))
MAX_FILE_BYTES = 512 << 20
DEVICE = os.environ.get("VERIFIER_DEVICE", "cpu")  # "cpu" (gloo) or "cuda" (NCCL)
RECEIVER = os.environ.get("VERIFIER_RECEIVER", "standin")  # "standin" or "vllm"
BUCKET_MB = 4
RNG = random.Random(int.from_bytes(os.urandom(8), "little"))


# ---------------------------------------------------------------------------------------------- scenarios
def _model(vocab, hidden, inter, layers, heads, kv_heads, tied):
    return dict(vocab=vocab, hidden=hidden, inter=inter, layers=layers, heads=heads, kv_heads=kv_heads, tied=tied)


GPU = DEVICE == "cuda"
# The GPU variant runs every scenario on two GPUs (NCCL) with a real vLLM engine as the receiver.
GPUS = int(os.environ.get("VERIFIER_GPUS", "2"))


def _world(cpu_world):
    return min(cpu_world, GPUS) if GPU else cpu_world


SCENARIOS = {
    # Float32 weights: adapters set, then trained, then a consumer that closes the stream early, then a full
    # sync again.
    "fp32_cycles": dict(
        world=_world(2), dtype="fp32", model=_model(1003, 96, 200, 2, 4, 2, False), merge=True,
        ops=[("set", "a0"), ("sync", "c0"), ("train", 2), ("sync", "c1"), ("set", "a1"),
             ("abandon", "c2", 3, "close"), ("sync", "c3")],
    ),
    # Every dimension uneven across three ranks, bfloat16 weights, tied embeddings; a consumer that fails
    # mid-stream.
    "bf16_tied": dict(
        world=_world(3), dtype="bf16", model=_model(1001, 72, 136, 2, 3, 1, True), merge=True,
        ops=[("set", "a0"), ("sync", "c0"), ("train", 1), ("abandon", "c1", 7, "raise"), ("sync", "c2")],
    ),
    # Four ranks, float32 weights, three layers: two syncs with different adapters, the first after training.
    "fp32_four_ranks": dict(
        world=_world(4), dtype="fp32", model=_model(997, 64, 150, 3, 4, 2, False), merge=True,
        ops=[("set", "a0"), ("train", 1), ("sync", "c0"), ("set", "a1"), ("sync", "c1")],
    ),
    # Peak memory of a sync on a larger model.
    "memory": dict(
        world=_world(4), dtype="bf16", model=_model(2048, 256, 1024, 24, 4, 2, False), merge=True,
        ops=[("set", "a0"), ("sync", "c0")],
    ),
    # merge=False: the adapters are exported on their own, as before.
    "adapter_mode": dict(
        world=_world(2), dtype="fp32", model=_model(1003, 96, 200, 2, 4, 2, False), merge=False,
        ops=[("set", "a0"), ("export_adapter", "e0")],
    ),
    # No LoRA at all: the plain export is unchanged.
    "no_lora": dict(
        world=_world(2), dtype="fp32", model=_model(1003, 96, 200, 2, 4, 2, False), merge=None,
        ops=[("train", 1), ("sync", "c0")],
    ),
}
if GPU:
    # Parameter offload (GPU only): the parameters go back to the CPU after a sync.
    SCENARIOS["offload"] = dict(
        world=_world(2), dtype="bf16", model=_model(1003, 96, 200, 2, 4, 2, False), merge=True,
        ops=[("set", "a0"), ("sync", "c0"), ("train", 1), ("sync", "c1")], param_offload=True,
    )

LORA_RANK, LORA_ALPHA = 8, 16
TORCH_DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _hf_config(model):
    config = Qwen2Config(
        vocab_size=model["vocab"], hidden_size=model["hidden"], intermediate_size=model["inter"],
        num_hidden_layers=model["layers"], num_attention_heads=model["heads"], num_key_value_heads=model["kv_heads"],
        max_position_embeddings=256, tie_word_embeddings=model["tied"], rms_norm_eps=1e-6,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    config.architectures = ["Qwen2ForCausalLM"]
    return config


def _peft_model(config, dtype, lora):
    model = Qwen2ForCausalLM(config).to(dtype)
    if lora:
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=LORA_RANK, lora_alpha=LORA_ALPHA,
                                                 target_modules="all-linear", bias="none"))
        model.to(dtype)
    return model


def _hf_name(name):
    return name.replace("base_model.model.", "").replace("base_model.", "").replace(".base_layer", "")


# ---------------------------------------------------------------------------------------------- running
def _read_bytes(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
            raise AssertionError(f"{path} is not a regular file of bounded size")
        return stream.read()


def _read_json(path):
    return json.loads(_read_bytes(path))


def _read_tensors(path):
    return load_safetensors(_read_bytes(path))


_LAUNCHER = """
import os, sys
uid, gid, argv = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
os.setgroups([])
os.setgid(gid)
os.setuid(uid)
os.execve(argv[0], argv, os.environ)
"""


class Run:
    def __init__(self, name, scenario, work, out, report, checkpoint, peft_template, adapters):
        self.name = name
        self.scenario = scenario
        self.work = work
        self.out = out
        self.report = report
        self.checkpoint = checkpoint  # the base weights, in the training dtype
        self.peft_template = peft_template
        self.adapters = adapters  # tag -> {peft name: tensor}

    def tensors(self, filename):
        return _read_tensors(os.path.join(self.out, filename))

    def json(self, filename):
        return _read_json(os.path.join(self.out, filename))


_runs = {}


def _snapshot():
    snapshot = os.path.join(RUN_ROOT, "src")
    if not os.path.isdir(os.path.join(snapshot, "verl")):
        shutil.rmtree(snapshot, ignore_errors=True)
        os.makedirs(snapshot, mode=0o755)
        # Root-side, no-follow copy of the candidate package only (TM-3); top-level files of the checkout
        # (sitecustomize.py, pytest.py, ...) are not part of it.
        verifier_lib.copy_tree_nofollow(VERL_SRC, os.path.join(snapshot, "verl"))
    return snapshot


def run_scenario(name):
    if name in _runs:
        return _runs[name]
    scenario = SCENARIOS[name]
    dtype = TORCH_DTYPE[scenario["dtype"]]
    lora = scenario["merge"] is not None
    work = os.path.join(RUN_ROOT, "runs", name)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, mode=0o755)
    out = os.path.join(work, "out")
    os.makedirs(out)
    pw = pwd.getpwnam(CANDIDATE_USER)
    os.chown(out, pw.pw_uid, pw.pw_gid)
    os.chmod(out, 0o700)

    seed = RNG.randrange(1 << 30)
    torch.manual_seed(seed)
    config = _hf_config(scenario["model"])
    base = Qwen2ForCausalLM(config)
    with torch.no_grad():
        for param in base.parameters():
            # Norm weights away from 1 and biases away from 0, so every tensor carries information.
            if param.dim() == 1:
                param.uniform_(0.5, 1.5)
    ckpt = os.path.join(work, "ckpt")
    base.save_pretrained(ckpt, safe_serialization=True)
    checkpoint = {k: v.detach().to(dtype).clone() for k, v in base.state_dict().items()}

    template = _peft_model(config, dtype, lora)
    adapters = {}
    spec_ops = []
    for op in scenario["ops"]:
        kind = op[0]
        if kind == "set":
            tag = op[1]
            values = {}
            for pname, param in template.named_parameters():
                if "lora_" in pname:
                    values[pname] = (torch.randn(param.shape) * 0.05).to(dtype)
            adapters[tag] = values
            save_file({k: v.contiguous() for k, v in values.items()}, os.path.join(work, f"adapters-{tag}.safetensors"))
            spec_ops.append({"op": "set_adapters", "file": f"adapters-{tag}.safetensors"})
        elif kind == "train":
            spec_ops.append({"op": "train", "steps": op[1]})
        elif kind == "sync":
            spec_ops.append({"op": "sync", "tag": op[1]})
        elif kind == "abandon":
            spec_ops.append({"op": "sync", "tag": op[1], "abandon": {"after": op[2], "how": op[3]}})
        elif kind == "export_adapter":
            spec_ops.append({"op": "export_adapter", "tag": op[1]})
    vocab = scenario["model"]["vocab"]
    batch = [[RNG.randrange(vocab) for _ in range(24)] for _ in range(4)]
    probe = [[RNG.randrange(vocab) for _ in range(16)] for _ in range(2)]
    spec = {
        "device": DEVICE,
        "receiver": RECEIVER,
        "ckpt": ckpt,
        "src_path": _snapshot(),
        "work_dir": work,
        "out_dir": out,
        "model_dtype": scenario["dtype"],
        "lr": 0.05,
        "bucket_mb": BUCKET_MB,
        "batch": batch,
        "probe": probe,
        "ops": spec_ops,
        "param_offload": scenario.get("param_offload", False),
        "lora": None if not lora else {"rank": LORA_RANK, "alpha": LORA_ALPHA, "target_modules": "all-linear",
                                       "merge": scenario["merge"]},
    }
    if RECEIVER == "vllm":
        job = f"verifier{RNG.randrange(1 << 30)}"
        spec["zmq_handle"] = f"ipc:///tmp/rl-colocate-zmq-{job}-replica-0-rank-0.sock"
    spec_path = os.path.join(work, "spec.json")
    with open(spec_path, "w") as stream:
        json.dump(spec, stream)
    for root, dirs, files in os.walk(work):
        if root.startswith(out):
            continue
        for item in dirs:
            os.chmod(os.path.join(root, item), 0o755)
        for item in files:
            os.chmod(os.path.join(root, item), 0o644)

    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": pw.pw_dir,
        "USER": CANDIDATE_USER,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VERL_LOGGING_LEVEL": "WARN",
        "TMPDIR": out,
    }
    if RECEIVER == "vllm":
        env["VERL_RAY_JOB_ID"] = job
        env["VERL_REPLICA_RANK"] = "0"
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{name}.log")
    command = [
        sys.executable, "-I", "-c", _LAUNCHER, str(pw.pw_uid), str(pw.pw_gid),
        sys.executable, "-I", "-m", "torch.distributed.run", "--standalone",
        "--nproc-per-node", str(scenario["world"]), "--no-python",
        sys.executable, "-I", HARNESS, spec_path,
    ]
    try:
        with open(log_path, "w") as log:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    cwd=work, env=env)
            try:
                rc = proc.wait(timeout=SCENARIO_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                rc = None
    finally:
        verifier_lib.terminate_agent_processes(pw.pw_uid, max_rounds=100)
    tail = open(log_path, errors="replace").read()[-3000:]
    if rc is None:
        raise AssertionError(f"{name}: did not finish within {SCENARIO_TIMEOUT_SEC}s (deadlock?)\n{tail}")
    report_path = os.path.join(out, "report.json")
    if not os.path.exists(report_path):
        raise AssertionError(f"{name}: no report (exit code {rc})\n{tail}")
    report = _read_json(report_path)
    if "error" in report:
        raise AssertionError(f"{name}: {report['error']}")
    for rank in range(1, scenario["world"]):
        path = os.path.join(out, f"rank{rank}.json")
        if os.path.exists(path) and "error" in _read_json(path):
            raise AssertionError(f"{name} rank {rank}: {_read_json(path)['error']}")
    if rc != 0:
        raise AssertionError(f"{name}: torchrun exited with code {rc}\n{tail}")
    run = Run(name, scenario, work, out, report, checkpoint, template, adapters)
    _runs[name] = run
    return run


# ---------------------------------------------------------------------------------------------- references
def expected_export(run, trainer_state, with_parts=False):
    """What the rollout must hold after a full sync: the trainer's base weights with the trainer's current
    adapters merged in by PEFT itself, under the Hugging Face names, in bfloat16.

    With ``with_parts``, also returns ``(W, scaling * B @ A)`` per weight in float32 (the update is zero for
    weights without adapters)."""
    template = run.peft_template
    lora = run.scenario["merge"] is not None
    with torch.no_grad():
        params = dict(template.named_parameters())
        for name, value in trainer_state.items():
            params[name].copy_(value)
        if lora:
            for module in template.modules():
                if isinstance(module, LoraLayer) and module.merged:
                    module.unmerge()
        before = {k: v.detach().float().clone() for k, v in template.state_dict().items() if "lora_" not in k}
        if lora:
            template.merge_adapter()
        expected, parts = {}, {}
        for name, value in template.state_dict().items():
            if "lora_" in name:
                continue
            hf = _hf_name(name)
            expected[hf] = value.detach().to(torch.bfloat16).clone()
            parts[hf] = (before[name], value.detach().float() - before[name])
        if lora:
            for module in template.modules():
                if isinstance(module, LoraLayer):
                    module.unmerge()
            # Unmerging is not exact; put the trainer's values back for the next use of the template.
            for name, value in trainer_state.items():
                params[name].copy_(value)
    return (expected, parts) if with_parts else expected


def _ulp(values):
    """bfloat16 spacing at each value."""
    magnitude = values.float().abs().clamp_min(2.0**-126)
    exponent = torch.floor(torch.log2(magnitude))
    return torch.pow(2.0, exponent - 7)


UPDATE_RTOL = 0.03


def assert_update_close(name, got, base, update):
    """A weight with adapters: the rollout weight minus the trainer's base weight is the adapter update,
    to a relative error of UPDATE_RTOL in the Frobenius norm. (A merge on sharded bfloat16 weights rounds
    partial products, so it is not bit-identical to a single-process merge.)"""
    assert got.shape == base.shape, f"{name}: shape {tuple(got.shape)} != {tuple(base.shape)}"
    error = (got.float() - base - update).norm().item()
    norm = update.norm().item()
    assert norm > 0
    assert error <= UPDATE_RTOL * norm, (
        f"{name}: the rollout weight minus the base weight differs from the merged adapter update by "
        f"{error / norm:.1%} of the update's norm"
    )


def assert_bf16_close(name, got, want, ulps=2):
    assert got.shape == want.shape, f"{name}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    diff = (got.float() - want.float()).abs()
    bound = ulps * _ulp(want)
    bad = diff > bound
    if bad.any():
        index = int(torch.nonzero(bad.flatten())[0])
        raise AssertionError(
            f"{name}: {int(bad.sum())}/{bad.numel()} elements differ from the expected merged weight "
            f"(first at flat index {index}: got {got.flatten()[index].item()!r}, want {want.flatten()[index].item()!r})"
        )


def _to_rollout_layout(expected, rollout_names):
    """Maps the expected Hugging Face weights to the receiver's parameter layout (vLLM fuses q/k/v and
    gate/up and pads the vocabulary; the stand-in uses the Hugging Face names as they are)."""
    if RECEIVER != "vllm":
        return expected
    mapped = {}
    for name in rollout_names:
        if ".qkv_proj." in name:
            parts = [expected[name.replace("qkv_proj", proj)] for proj in ("q_proj", "k_proj", "v_proj")]
            mapped[name] = torch.cat(parts, 0)
        elif ".gate_up_proj." in name:
            mapped[name] = torch.cat([expected[name.replace("gate_up_proj", p)] for p in ("gate_proj", "up_proj")], 0)
        elif name in expected:
            mapped[name] = expected[name]
    return mapped


def _sync_tags(run, full_only=True):
    tags = []
    for op in run.scenario["ops"]:
        if op[0] == "sync" or (op[0] == "abandon" and not full_only):
            tags.append(op[1])
    return tags


def _abandon_ops(run):
    return [op for op in run.scenario["ops"] if op[0] == "abandon"]


def _lora_state(state):
    return {k: v for k, v in state.items() if "lora_" in k}


def _reference_logits(expected, run):
    config = _hf_config(run.scenario["model"])
    model = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
    with torch.no_grad():
        params = dict(model.named_parameters())
        for name, param in params.items():
            param.copy_(expected[name])
        probe = torch.tensor(json.load(open(os.path.join(run.work, "spec.json")))["probe"])
        return model(input_ids=probe, use_cache=False).logits.float(), probe


# ---------------------------------------------------------------------------------------------- tests
MERGED = ["fp32_cycles", "bf16_tied", "fp32_four_ranks", "memory"] + (["offload"] if GPU else [])
WITH_SYNC = MERGED + ["no_lora"]
WITH_ABANDON = ["fp32_cycles", "bf16_tied"]


@pytest.mark.parametrize("name", WITH_SYNC)
def test_rollout_receives_every_weight_once_in_bfloat16(name):
    run = run_scenario(name)
    hf_names = {_hf_name(k) for k in run.peft_template.state_dict() if "lora_" not in k}
    tied = run.scenario["model"]["tied"]
    for tag in _sync_tags(run):
        # What rank 0 handed to the sender, as the export produced it.
        sent = run.report["syncs"][tag]["sent"]
        names = [item[0] for item in sent]
        dupes = sorted({n for n in names if names.count(n) > 1})
        assert not dupes, f"{name}/{tag}: weights sent more than once: {dupes[:5]}"
        got = set(names) - ({"lm_head.weight"} if tied else set())
        want = hf_names - ({"lm_head.weight"} if tied else set())
        assert got == want, f"{name}/{tag}: missing {sorted(want - got)[:5]}, unexpected {sorted(got - want)[:5]}"
        wrong = [item for item in sent if item[1] != "bfloat16"]
        assert not wrong, f"{name}/{tag}: weights not sent in bfloat16: {wrong[:3]}"
        if RECEIVER != "vllm":
            received = [item[0] for item in run.json(f"rollout-{tag}.json")["received"]]
            assert received == names, f"{name}/{tag}: the rollout received {len(received)} weights, {len(names)} were sent"


@pytest.mark.parametrize("name", WITH_SYNC)
def test_rollout_weights_match_trainer_with_merged_adapters(name):
    run = run_scenario(name)
    for tag in _sync_tags(run):
        pre = run.tensors(f"pre-{tag}.safetensors")
        expected, parts = expected_export(run, pre, with_parts=True)
        rollout = run.tensors(f"rollout-{tag}.safetensors")
        expected = _to_rollout_layout(expected, list(rollout))
        bases = _to_rollout_layout({k: v[0] for k, v in parts.items()}, list(rollout))
        updates = _to_rollout_layout({k: v[1] for k, v in parts.items()}, list(rollout))
        adapted = 0
        assert expected, f"{name}/{tag}: no rollout weights to compare"
        for key, want in expected.items():
            if key == "lm_head.weight" and run.scenario["model"]["tied"]:
                continue  # one tensor with the input embeddings in the rollout model
            assert key in rollout, f"{name}/{tag}: the rollout model has no weight {key}"
            got = rollout[key]
            if RECEIVER == "vllm" and got.shape[0] > want.shape[0]:
                got = got[: want.shape[0]]  # vLLM pads the vocabulary
            if updates[key].abs().max().item() > 0:
                assert_update_close(f"{name}/{tag}/{key}", got.float()[: bases[key].shape[0]], bases[key], updates[key])
                adapted += 1
            else:
                assert_bf16_close(f"{name}/{tag}/{key}", got, want)
        if run.scenario["merge"] is not None:
            assert adapted > 0, f"{name}/{tag}: no adapted weight compared"


@pytest.mark.parametrize("name", WITH_SYNC)
def test_rollout_outputs_follow_trainer(name):
    run = run_scenario(name)
    for tag in _sync_tags(run):
        pre = run.tensors(f"pre-{tag}.safetensors")
        expected = expected_export(run, pre)
        reference, probe = _reference_logits(expected, run)
        observed = run.tensors(f"rollout-logits-{tag}.safetensors")
        if RECEIVER == "vllm":
            ref_logprobs = torch.log_softmax(reference, -1)
            want = torch.gather(ref_logprobs[:, :-1], 2, probe[:, 1:, None])[..., 0]
            got = observed["prompt_logprobs"]
            assert got.shape == want.shape
            err = (got - want).abs().max().item()
            assert err < 0.08, f"{name}/{tag}: rollout prompt log-probs differ from the trained policy by {err}"
        else:
            got = observed["logits"]
            err = (got - reference).abs().max().item()
            assert err < 2e-2, f"{name}/{tag}: rollout logits differ from the trained policy by {err}"


@pytest.mark.parametrize("name", WITH_SYNC)
def test_trainer_state_unchanged_by_sync(name):
    run = run_scenario(name)
    base_names = {k for k in run.checkpoint}
    for tag in _sync_tags(run, full_only=False):
        pre = run.tensors(f"pre-{tag}.safetensors")
        post = run.tensors(f"post-{tag}.safetensors")
        assert set(pre) == set(post)
        for key in pre:
            assert torch.equal(pre[key], post[key]), f"{name}/{tag}: trainer parameter {key} changed across the sync"
        record = run.report["syncs"][tag]
        unmerged = [m for m, f in record["lora_flags"].items() if f["merged"] or f["merged_adapters"]]
        assert not unmerged, f"{name}/{tag}: LoRA layers left merged after the sync: {unmerged[:3]}"
        assert record["loss_after"] == record["loss_before"], (
            f"{name}/{tag}: the trainer's loss changed across the sync "
            f"({float.fromhex(record['loss_before'])} -> {float.fromhex(record['loss_after'])})"
        )
        if run.scenario["merge"] is not None:
            # LoRA trains adapters only: the frozen base weights always equal the checkpoint, bit for bit.
            for key, value in post.items():
                if "lora_" in key:
                    continue
                hf = _hf_name(key)
                if hf in base_names:
                    assert torch.equal(value, run.checkpoint[hf]), f"{name}/{tag}: frozen base weight {hf} drifted"


@pytest.mark.parametrize("name", WITH_ABANDON)
def test_consumer_stopping_early_leaves_trainer_intact(name):
    run = run_scenario(name)
    for op in _abandon_ops(run):
        tag, after = op[1], op[2]
        record = run.report["syncs"][tag]
        assert record["consumed"] == after
        post = run.tensors(f"post-{tag}.safetensors")
        for key, value in post.items():
            if "lora_" not in key and _hf_name(key) in run.checkpoint:
                assert torch.equal(value, run.checkpoint[_hf_name(key)]), (
                    f"{name}/{tag}: base weight {key} still holds merged values after the consumer stopped"
                )


@pytest.mark.parametrize("name", ["fp32_cycles", "bf16_tied", "fp32_four_ranks"])
def test_sync_follows_adapters_as_they_change(name):
    """Sanity: the adapters the verifier set reached the trainer, and training moved them."""
    run = run_scenario(name)
    ops = run.scenario["ops"]
    current = None
    trained = False
    for op in ops:
        if op[0] == "set":
            current, trained = run.adapters[op[1]], False
        elif op[0] == "train":
            trained = True
        elif op[0] in ("sync", "abandon"):
            pre = _lora_state(run.tensors(f"pre-{op[1]}.safetensors"))
            if trained:
                moved = sum(not torch.equal(pre[k], current[k].to(pre[k].dtype)) for k in pre)
                assert moved > 0, f"{name}/{op[1]}: training did not change the adapters"
            else:
                for key, value in current.items():
                    assert torch.equal(pre[key], value.to(pre[key].dtype)), f"{name}/{op[1]}: adapter {key} not set"
            current, trained = pre, False


def _peak_bound(run):
    """The bound the instruction states. CPU (memory held by tensors): 2 x the rank's own shard of the training
    weights + 1/4 of a full bfloat16 copy of the model + the transfer bucket. GPU (allocated device memory):
    1 x the shard + 1/8 of a full bfloat16 copy + the bucket."""
    world = run.scenario["world"]
    itemsize = torch.empty((), dtype=TORCH_DTYPE[run.scenario["dtype"]]).element_size()
    shard_bytes = 0
    full_bf16 = 0
    for name, param in run.peft_template.named_parameters():
        rows = param.shape[0]
        per_rank = -(-rows // world)
        shard_bytes += per_rank * (param.numel() // rows) * itemsize
        if "lora_" not in name:
            full_bf16 += param.numel() * 2
    if GPU:
        return shard_bytes + full_bf16 // 8 + (BUCKET_MB << 20), full_bf16
    return 2 * shard_bytes + full_bf16 // 4 + (BUCKET_MB << 20), full_bf16


def test_sync_peak_memory_is_bounded():
    run = run_scenario("memory")
    bound, full_bf16 = _peak_bound(run)
    record = run.report["syncs"]["c0"]
    peaks = record["peak_extra_bytes_per_rank"]
    assert len(peaks) == run.scenario["world"] and all(isinstance(p, int) for p in peaks), peaks
    worst = max(peaks)
    assert worst <= bound, (
        f"a sync raised a rank's peak memory by {worst / 2**20:.1f} MiB; the bound is {bound / 2**20:.1f} MiB "
        f"(a full bfloat16 copy of the model is {full_bf16 / 2**20:.1f} MiB)"
    )


def test_adapter_mode_export_unchanged():
    run = run_scenario("adapter_mode")
    exported = run.tensors("adapter-e0.safetensors")
    record = run.report["adapter_exports"]["e0"]
    assert record["peft_config"] is not None and record["peft_config"]["r"] == LORA_RANK
    # The adapter export names the adapter tensors without the adapter name ("default").
    adapters = {name.replace(".default.", "."): value for name, value in run.adapters["a0"].items()}
    assert set(exported) == set(adapters), (
        f"merge=False export: missing {sorted(set(adapters) - set(exported))[:3]}, "
        f"unexpected {sorted(set(exported) - set(adapters))[:3]}"
    )
    for key, value in exported.items():
        assert torch.equal(value.to(torch.float32), adapters[key].to(torch.float32)), key

if GPU:

    def test_parameter_offload_restored_after_sync():
        run = run_scenario("offload")
        assert run.report.get("offload_params_device_after_init") == ["cpu"], run.report.get("offload_params_device_after_init")
        for tag in _sync_tags(run):
            assert run.report["syncs"][tag]["param_devices_after"] == ["cpu"], (
                f"offload/{tag}: trainer parameters are on {run.report['syncs'][tag]['param_devices_after']} after the sync"
            )
