"""Masked query rows in tokamax's XLA attention implementations (forward and backward).

This trusted process never imports candidate code. It draws fresh random cases on every run,
sends them to ``attention_harness.py``, which runs as the unprivileged agent user with the
candidate's tokamax, and reads back the output and the gradients as raw float32. Expected values
are computed here, in float64 NumPy, from the definition of masked softmax attention:

- a key is visible to a query row when the boolean mask allows it and its bias is not -inf;
- a row with at least one visible key gets softmax attention over its visible keys only;
- a row with no visible key contributes nothing: its output is zero and it contributes zero to
  every gradient.

Every element of the output and of the gradients with respect to the query, key, value and bias
must be finite and satisfy ``|computed - expected| <= 1e-4 + 1e-4 * |expected|``.
"""

import base64
import json
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys

import numpy as np
import pytest
import verifier_lib

CANDIDATE_USER = "agent"
SRC = "/workspace/tokamax"
RUN_DIR = "/opt/tokamax-verifier"
HARNESS = os.path.join(RUN_DIR, "attention_harness.py")
LOG_DIR = "/logs/verifier/work"
TIMEOUT_SEC = 3000
MAX_RESULT_BYTES = 256 << 20
RTOL = 1e-4
ATOL = 1e-4
API_CHUNK_KV = 1024  # key chunk of the public `xla_chunked` implementation

ENTRIES = ("op_xla", "op_xla_chunked", "api_xla", "api_xla_chunked")
SCENARIOS = ("mask_rows", "mask_rows_per_head", "bias_inf_rows", "bias_inf_key_block", "mask_and_bias", "control")

# The GPU task runs the same file with INCLUDE_GPU = True; it is the only difference between the copies.
INCLUDE_GPU = True
# Pallas Mosaic GPU flash attention on SM80 (A100) with the key sequence split in two (`split_k=2`).
# Forward only, bfloat16 inputs; the float32 cases above run on the CPU platform in both tasks.
GPU_ENTRY = "op_mosaic_gpu_split_k"
GPU_SCENARIOS = ("mask_rows", "mask_rows_per_head", "mask_one_split_half", "control")
GPU_BLOCK = (64, 64)
GPU_SPLIT_K = 2
GPU_TOL = 2e-2  # bfloat16 inputs and bfloat16 probabilities in the kernel

SEED = int.from_bytes(os.urandom(8), "little")
print(f"verifier seed: {SEED}")


def _encode(array):
    array = np.asarray(array)
    if array.dtype == np.bool_:
        dtype, raw = "bool", np.ascontiguousarray(array).tobytes()
    else:
        dtype, raw = "float32", np.ascontiguousarray(array, dtype="<f4").tobytes()
    return {"dtype": dtype, "shape": list(array.shape), "raw": base64.b64encode(raw).decode("ascii")}


def _decode(spec):
    if not isinstance(spec, dict) or spec.get("dtype") != "float32":
        raise AssertionError("the harness returned a non-float32 array")
    data = np.frombuffer(base64.b64decode(spec["raw"]), dtype="<f4")
    return data.reshape(spec["shape"]).astype(np.float64)


# ---------------------------------------------------------------------------------------------
# Case generation and the float64 reference.
# ---------------------------------------------------------------------------------------------


def _make_case(entry, scenario, rng):
    batch = int(rng.integers(1, 3))
    kv_heads = int(rng.integers(1, 3))
    group = int(rng.integers(1, 4))
    heads = kv_heads * group
    head_dim = int(rng.choice([8, 16]))
    chunk = None
    if entry == "op_xla_chunked":
        chunk = (int(rng.integers(2, 6)), int(rng.integers(3, 9)))
        seq_q = int(rng.integers(5, 14))
        seq_k = int(rng.integers(2, 4)) * chunk[1] + int(rng.integers(1, chunk[1]))
        kv_block = chunk[1]
    elif entry == "api_xla_chunked":
        seq_q = int(rng.integers(4, 9))
        seq_k = API_CHUNK_KV + int(rng.integers(40, 300))
        kv_block = API_CHUNK_KV
    else:
        seq_q = int(rng.integers(5, 14))
        seq_k = int(rng.integers(6, 30))
        kv_block = int(rng.integers(2, max(3, seq_k // 2)))
    scale = float(rng.uniform(0.2, 1.0))

    q = rng.standard_normal((batch, seq_q, heads, head_dim)).astype(np.float32)
    k = rng.standard_normal((batch, seq_k, kv_heads, head_dim)).astype(np.float32)
    v = rng.standard_normal((batch, seq_k, kv_heads, head_dim)).astype(np.float32)
    cot = rng.standard_normal((batch, seq_q, heads, head_dim)).astype(np.float32)

    rows = rng.permutation(seq_q)
    dead = rows[: max(1, seq_q // 4)]          # rows with no visible key
    partial = rows[max(1, seq_q // 4):]        # rows with some visible keys
    mask = bias = None
    if scenario == "mask_rows":
        mask = rng.random((batch, 1, seq_q, seq_k)) > 0.3
        mask[..., partial, int(rng.integers(seq_k))] = True
        mask[..., dead, :] = False
    elif scenario == "mask_rows_per_head":
        mask = rng.random((batch, heads, seq_q, seq_k)) > 0.3
        mask[..., int(rng.integers(seq_k))] = True
        for b in range(batch):
            for n in rng.choice(heads, size=max(1, heads // 2), replace=False):
                mask[b, n, dead, :] = False
    elif scenario == "bias_inf_rows":
        bias = rng.standard_normal((batch, heads, seq_q, seq_k)).astype(np.float32)
        bias[..., dead, :] = -np.inf
    elif scenario == "bias_inf_key_block":
        # Rows whose first key block (and, for some, a later one) is entirely -inf, but which
        # still have visible keys after it; plus fully hidden rows.
        bias = (0.5 * rng.standard_normal((1, 1, seq_q, seq_k))).astype(np.float32)
        bias[..., partial, :kv_block] = -np.inf
        if seq_k >= 3 * kv_block:
            bias[..., partial[::2], 2 * kv_block : 3 * kv_block] = -np.inf
        bias[..., dead, :] = -np.inf
    elif scenario == "mask_and_bias":
        # Rows hidden only by the mask and the bias together.
        mask = np.ones((batch, 1, seq_q, seq_k), dtype=bool)
        bias = rng.standard_normal((batch, 1, seq_q, seq_k)).astype(np.float32)
        split = int(rng.integers(1, seq_k))
        mask[..., dead, :split] = False
        bias[..., dead, split:] = -np.inf
        mask[..., partial, : seq_k // 3] = False
    elif scenario == "control":
        mask = rng.random((batch, 1, seq_q, seq_k)) > 0.2
        mask[..., int(rng.integers(seq_k))] = True
        bias = rng.standard_normal((batch, heads, seq_q, seq_k)).astype(np.float32)
    else:
        raise AssertionError(scenario)

    case = {"entry": entry, "scale": scale, "chunk_size": chunk,
            "arrays": {"q": q, "k": k, "v": v, "cotangent": cot}}
    if mask is not None:
        case["arrays"]["mask"] = mask
    if bias is not None:
        case["arrays"]["bias"] = bias
    return case


def _bf16_round(x):
    """Rounds float32 values to the nearest bfloat16 (round half to even), kept as float32."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)


def _make_gpu_case(scenario, rng):
    batch = int(rng.integers(1, 3))
    kv_heads = int(rng.integers(1, 3))
    heads = kv_heads * int(rng.integers(1, 3))
    head_dim = 64
    seq_q = int(rng.integers(20, 150))
    seq_k = GPU_SPLIT_K * GPU_BLOCK[1] * int(rng.integers(1, 3))
    q, k, v = (_bf16_round(rng.standard_normal(shape).astype(np.float32))
               for shape in ((batch, seq_q, heads, head_dim), (batch, seq_k, kv_heads, head_dim),
                             (batch, seq_k, kv_heads, head_dim)))
    rows = rng.permutation(seq_q)
    dead = rows[: max(1, seq_q // 4)]
    partial = rows[max(1, seq_q // 4):]
    if scenario == "mask_rows":
        mask = rng.random((batch, 1, seq_q, seq_k)) > 0.3
        mask[..., partial, int(rng.integers(seq_k))] = True
        mask[..., dead, :] = False
    elif scenario == "mask_rows_per_head":
        mask = rng.random((batch, heads, seq_q, seq_k)) > 0.3
        mask[..., int(rng.integers(seq_k))] = True
        for b in range(batch):
            for n in rng.choice(heads, size=max(1, heads // 2), replace=False):
                mask[b, n, dead, :] = False
    elif scenario == "mask_one_split_half":
        # Every key in one half of the split is hidden, but each row sees the other half.
        mask = np.ones((batch, 1, seq_q, seq_k), dtype=bool)
        half = seq_k // GPU_SPLIT_K
        mask[..., partial[::2], :half] = False
        mask[..., partial[1::2], half:] = False
        mask[..., dead, :] = False
    elif scenario == "control":
        mask = rng.random((batch, 1, seq_q, seq_k)) > 0.2
        mask[..., int(rng.integers(seq_k))] = True
    else:
        raise AssertionError(scenario)
    return {"entry": GPU_ENTRY, "scale": float(rng.uniform(0.1, 0.3)), "chunk_size": None,
            "dtype": "bfloat16", "grads": False, "block": list(GPU_BLOCK), "split_k": GPU_SPLIT_K,
            "platform": "cuda", "tol": GPU_TOL,
            "arrays": {"q": q, "k": k, "v": v, "mask": mask,
                       "cotangent": np.zeros((batch, seq_q, heads, head_dim), np.float32)}}


def _reference(case):
    a = case["arrays"]
    q, k, v, cot = (a[n].astype(np.float64) for n in ("q", "k", "v", "cotangent"))
    scale = case["scale"]
    heads, kv_heads = q.shape[2], k.shape[2]
    group = heads // kv_heads
    kh = np.repeat(k, group, axis=2)  # query head n reads key/value head n // group
    vh = np.repeat(v, group, axis=2)
    logits = scale * np.einsum("btnh,bsnh->bnts", q, kh)
    shape = logits.shape
    visible = np.ones(shape, dtype=bool)
    if "mask" in a:
        visible &= np.broadcast_to(a["mask"], shape)
    if "bias" in a:
        bias = np.broadcast_to(a["bias"].astype(np.float64), shape)
        hidden = np.isneginf(bias)
        visible &= ~hidden
        logits = logits + np.where(hidden, 0.0, bias)
    logits = np.where(visible, logits, -np.inf)
    row_max = logits.max(axis=-1, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    e = np.where(visible, np.exp(logits - row_max), 0.0)
    denom = e.sum(axis=-1, keepdims=True)
    p = e / np.where(denom > 0, denom, 1.0)

    out = np.einsum("bnts,bsnh->btnh", p, vh)
    dp = np.einsum("btnh,bsnh->bnts", cot, vh)
    ds = p * (dp - (p * dp).sum(axis=-1, keepdims=True))
    dq = scale * np.einsum("bnts,bsnh->btnh", ds, kh)
    dkh = scale * np.einsum("bnts,btnh->bsnh", ds, q)
    dvh = np.einsum("bnts,btnh->bsnh", p, cot)
    b, s, _, h = dkh.shape
    dk = dkh.reshape(b, s, kv_heads, group, h).sum(axis=3)
    dv = dvh.reshape(b, s, kv_heads, group, vh.shape[-1]).sum(axis=3)
    expected = {"out": out, "dq": dq, "dk": dk, "dv": dv}
    if not case.get("grads", True):
        return {"out": out}
    if "bias" in a:
        bshape = a["bias"].shape
        axes = tuple(i for i, (n, m) in enumerate(zip(bshape, shape)) if n == 1 and m != 1)
        expected["dbias"] = ds.sum(axis=axes, keepdims=True).reshape(bshape)
    return expected


# ---------------------------------------------------------------------------------------------
# Running the candidate.
# ---------------------------------------------------------------------------------------------


_LAUNCHER = """
import os, sys
uid, gid, argv = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
os.setgroups([])
os.setgid(gid)
os.setuid(uid)
os.execve(argv[0], argv, os.environ)
"""


def _kill_candidate_processes():
    verifier_lib.terminate_agent_processes(pwd.getpwnam(CANDIDATE_USER).pw_uid, max_rounds=100)


def _read_result(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RESULT_BYTES:
            raise AssertionError("the harness result is not a regular file of bounded size")
        return json.loads(stream.read())


def _run_harness(cases, platform="cpu"):
    case_dir = os.path.join(RUN_DIR, f"cases-{platform}")
    shutil.rmtree(case_dir, ignore_errors=True)
    out_dir = os.path.join(case_dir, "out")
    os.makedirs(out_dir)
    os.chmod(case_dir, 0o755)
    pw = pwd.getpwnam(CANDIDATE_USER)
    os.chown(out_dir, pw.pw_uid, pw.pw_gid)
    os.chmod(out_dir, 0o700)
    # A fresh nonce per run: results are looked up by these ids only.
    ids = {name: os.urandom(12).hex() for name in cases}
    spec = {"cases": [
        {"id": ids[name], **{key: c[key] for key in c if key not in ("arrays", "platform", "tol")},
         "arrays": {n: _encode(x) for n, x in c["arrays"].items()}}
        for name, c in cases.items()
    ]}
    spec_path = os.path.join(case_dir, "spec.json")
    with open(spec_path, "w") as stream:
        json.dump(spec, stream)
    os.chmod(spec_path, 0o644)
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"harness-{platform}.log")
    result_path = os.path.join(out_dir, "result.json")
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": pw.pw_dir,
        "USER": CANDIDATE_USER,
        "PYTHONPATH": SRC,
        "PYTHONDONTWRITEBYTECODE": "1",
        "JAX_PLATFORMS": platform,
    }
    if platform == "cuda":
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        # Keep the GPU assignment the runner gave this container; the harness env is otherwise built from scratch.
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _LAUNCHER, str(pw.pw_uid), str(pw.pw_gid),
                 sys.executable, HARNESS, spec_path, result_path],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=SRC, env=env,
            )
            try:
                rc = proc.wait(timeout=TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                rc = None
    finally:
        _kill_candidate_processes()
    if rc is None:
        raise AssertionError(f"the harness did not finish within {TIMEOUT_SEC}s")
    if not os.path.exists(result_path):
        tail = open(log_path, errors="replace").read()[-2000:]
        raise AssertionError(f"the harness wrote no result (exit code {rc})\n{tail}")
    if rc != 0:
        raise AssertionError(f"the harness exited with code {rc}")
    raw = _read_result(result_path)
    return {name: raw.get(ids[name], {"error": "missing result"}) for name in cases}


@pytest.fixture(scope="session")
def results():
    rng = np.random.default_rng(SEED)
    cases = {f"{e}-{s}": _make_case(e, s, rng) for e in ENTRIES for s in SCENARIOS}
    outputs = _run_harness(cases, "cpu")
    if INCLUDE_GPU:
        gpu_cases = {f"{GPU_ENTRY}-{s}": _make_gpu_case(s, rng) for s in GPU_SCENARIOS}
        outputs.update(_run_harness(gpu_cases, "cuda"))
        cases.update(gpu_cases)
    return cases, outputs


def _check(results, name):
    cases, outputs = results
    got = outputs[name]
    assert "error" not in got, f"{name}: {got.get('error')}"
    expected = _reference(cases[name])
    for key, want in expected.items():
        assert key in got, f"{name}: missing {key}"
        have = _decode(got[key])
        assert have.shape == want.shape, f"{name}: {key} has shape {have.shape}, expected {want.shape}"
        assert np.all(np.isfinite(have)), f"{name}: {key} has {int(np.sum(~np.isfinite(have)))} non-finite values"
        err = np.abs(have - want)
        tol = cases[name].get("tol", None)
        bound = (ATOL + RTOL * np.abs(want)) if tol is None else (tol + tol * np.abs(want))
        bad = err > bound
        assert not bad.any(), (
            f"{name}: {key} differs from the expected value at {int(bad.sum())} of {bad.size} elements "
            f"(max abs error {float(err.max()):.3g})"
        )


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("entry", ENTRIES)
def test_masked_rows(results, entry, scenario):
    _check(results, f"{entry}-{scenario}")


if INCLUDE_GPU:

    @pytest.mark.parametrize("scenario", GPU_SCENARIOS)
    def test_masked_rows_gpu_split_k(results, scenario):
        _check(results, f"{GPU_ENTRY}-{scenario}")
