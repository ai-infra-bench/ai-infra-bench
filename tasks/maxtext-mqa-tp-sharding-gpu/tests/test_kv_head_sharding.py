"""MaxText attention with K/V heads under tensor parallelism, checked against unsharded math.

This trusted process never imports MaxText. Every case writes its inputs (activations and every
projection weight, generated here) and runs ``maxtext_harness.py`` with the candidate's code as the
unprivileged agent user, on a simulated multi-device CPU mesh (or on real GPUs for the GPU task). The
harness only reports raw observations: outputs, gradients, parameter layouts, training metrics or the
error it hit. Expected values are computed here:

- Attention outputs and gradients are compared with an independent float64 implementation of the same
  layer (projections, rotary embedding, causal softmax attention with shared K/V heads, output
  projection), and every sharded run must match it to float32 precision.
- Layouts are read from the arrays the candidate's layer holds after MaxText's sharded initialization:
  query heads must stay split across the tensor shards, and the FSDP split of the embedding axis must be
  kept; a single K/V head must be replicated.
- The pre-training entry point runs a few optimizer steps of a small decoder on several meshes; every
  sharded run must reproduce the single-device run step by step.
"""

import itertools
import json
import math
import os
import pwd
import re
import shutil
import stat
import subprocess

import numpy as np
import pytest
import verifier_lib

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")
import jax.numpy as jnp  # noqa: E402

CANDIDATE_USER = "agent"
MAXTEXT = "/workspace/maxtext"
CONFIG_PATH = f"{MAXTEXT}/src/maxtext/configs/decoupled_base_test.yml"
RUN_DIR = "/opt/maxtext-verifier"
HARNESS = os.path.join(RUN_DIR, "maxtext_harness.py")
CASE_TIMEOUT_SEC = 900
MAX_RESULT_BYTES = 64 << 20
PLATFORM = os.environ.get("MAXTEXT_VERIFIER_PLATFORM", "cpu")
NUM_DEVICES = 4

EMB, HEAD_DIM = 64, 16
PREFILL, DECODE_STEPS = 64, 3
TOTAL = PREFILL + DECODE_STEPS
MAX_TARGET = 2 * PREFILL

_case_ids = itertools.count()


# --------------------------------------------------------------------------- running the candidate


def _kill_candidate_processes():
  verifier_lib.terminate_agent_processes(pwd.getpwnam(CANDIDATE_USER).pw_uid, max_rounds=100)


def _read_json(path):
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
  with os.fdopen(fd, "rb") as stream:
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RESULT_BYTES:
      raise AssertionError("the harness result is not a regular file of bounded size")
    return json.loads(stream.read())


def _read_npz(path):
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
  with os.fdopen(fd, "rb") as stream:
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RESULT_BYTES:
      raise AssertionError("the harness arrays are not a regular file of bounded size")
    with np.load(stream, allow_pickle=False) as data:
      return {key: np.array(data[key]) for key in data.files}


def _candidate_env(devices, home):
  env = {
      "PATH": "/usr/local/bin:/usr/bin:/bin",
      "HOME": home,
      "PYTHONPATH": f"{MAXTEXT}/src:{MAXTEXT}",
      "PYTHONDONTWRITEBYTECODE": "1",
      "DECOUPLE_GCLOUD": "TRUE",
      "HF_HUB_OFFLINE": "1",
      "TRANSFORMERS_OFFLINE": "1",
      "JAX_DEFAULT_MATMUL_PRECISION": "highest",
      "TMPDIR": home,
  }
  if PLATFORM == "gpu":
    env["JAX_PLATFORMS"] = "cuda"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(devices))
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["NVIDIA_TF32_OVERRIDE"] = "0"
  else:
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={devices}"
  return env


def run_harness(spec, arrays=None, devices=NUM_DEVICES):
  """Runs one case as the agent user and returns (result, arrays)."""
  case_dir = os.path.join(RUN_DIR, "cases", f"{next(_case_ids):03d}")
  shutil.rmtree(case_dir, ignore_errors=True)
  in_dir, out_dir, home = (os.path.join(case_dir, name) for name in ("in", "out", "home"))
  for path in (case_dir, in_dir):
    os.makedirs(path, mode=0o755, exist_ok=True)
  pw = pwd.getpwnam(CANDIDATE_USER)
  for path in (out_dir, home):
    os.makedirs(path, mode=0o700)
    os.chown(path, pw.pw_uid, pw.pw_gid)
  for name, value in (arrays or {}).items():
    np.save(os.path.join(in_dir, f"{name}.npy"), np.asarray(value, dtype=np.float32))
  spec = dict(spec, config_path=CONFIG_PATH)
  spec_path = os.path.join(case_dir, "spec.json")
  with open(spec_path, "w") as stream:
    json.dump(spec, stream)

  try:
    proc = subprocess.run(
        ["/usr/local/bin/python", HARNESS, spec_path, in_dir, out_dir],
        cwd=home,
        env=_candidate_env(devices, home),
        user=pw.pw_uid,
        group=pw.pw_gid,
        extra_groups=[],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=CASE_TIMEOUT_SEC,
        check=False,
    )
    log = proc.stdout.decode("utf-8", "replace")
  except subprocess.TimeoutExpired:
    log = "timeout"
  finally:
    _kill_candidate_processes()
  result_path = os.path.join(out_dir, "result.json")
  if not os.path.lexists(result_path):
    raise AssertionError(f"the harness produced no result; output tail:\n{log[-4000:]}")
  result = _read_json(result_path)
  arrays_path = os.path.join(out_dir, "arrays.npz")
  out_arrays = _read_npz(arrays_path) if result.get("ok") and os.path.lexists(arrays_path) else {}
  return result, out_arrays


def _require_ok(result):
  if not result.get("ok"):
    raise AssertionError(
        f"the candidate failed with {result.get('error_type')}: {result.get('error')}\n{result.get('traceback', '')[-3000:]}"
    )


# --------------------------------------------------------------------------- the independent reference


def _rope(x, positions):
  half = HEAD_DIM // 2
  timescale = 1.0 * (10_000.0 / 1.0) ** (2 * jnp.arange(half) / HEAD_DIM)
  angle = positions[:, :, None, None] / timescale
  sin, cos = jnp.sin(angle), jnp.cos(angle)
  x1, x2 = x[..., :half], x[..., half:]
  return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def reference_attention(params, inputs):
  """Causal self-attention in float64: every query head attends with its group's K/V head."""
  batch, length, _ = inputs.shape
  positions = jnp.broadcast_to(jnp.arange(length, dtype=jnp.float64), (batch, length))
  query = _rope(jnp.einsum("bte,ehd->bthd", inputs, params["query.kernel"]), positions)
  key = _rope(jnp.einsum("bte,ehd->bthd", inputs, params["key.kernel"]), positions)
  value = jnp.einsum("bte,ehd->bthd", inputs, params["value.kernel"])
  group = query.shape[2] // key.shape[2]
  key, value = jnp.repeat(key, group, axis=2), jnp.repeat(value, group, axis=2)
  logits = jnp.einsum("bqhd,bkhd->bhqk", query, key)
  causal = jnp.tril(jnp.ones((length, length), dtype=bool))
  probs = jax.nn.softmax(jnp.where(causal[None, None], logits, -jnp.inf), axis=-1)
  heads = jnp.einsum("bhqk,bkhd->bqhd", probs, value)
  return jnp.einsum("bqhd,hde->bqe", heads, params["out.kernel"])


def make_problem(num_query_heads, num_kv_heads, batch, seed):
  rng = np.random.default_rng(seed)
  scale = 1.0 / math.sqrt(EMB)
  params = {
      "query.kernel": rng.normal(size=(EMB, num_query_heads, HEAD_DIM)) * scale / math.sqrt(HEAD_DIM) * 4,
      "key.kernel": rng.normal(size=(EMB, num_kv_heads, HEAD_DIM)) * scale * 2,
      "value.kernel": rng.normal(size=(EMB, num_kv_heads, HEAD_DIM)) * scale,
      "out.kernel": rng.normal(size=(num_query_heads, HEAD_DIM, EMB)) / math.sqrt(num_query_heads * HEAD_DIM),
  }
  params = {name: value.astype(np.float32) for name, value in params.items()}
  inputs = rng.normal(size=(batch, TOTAL, EMB)).astype(np.float32)
  cotangent = rng.normal(size=(batch, TOTAL, EMB)).astype(np.float32)
  return params, inputs, cotangent


def _as64(tree):
  return {name: jnp.asarray(value, dtype=jnp.float64) for name, value in tree.items()}


def assert_close(actual, expected, name, rtol, atol_scale):
  expected = np.asarray(expected, dtype=np.float64)
  actual = np.asarray(actual, dtype=np.float64)
  assert actual.shape == expected.shape, f"{name}: shape {actual.shape}, expected {expected.shape}"
  assert np.all(np.isfinite(actual)), f"{name}: non-finite values"
  atol = atol_scale * float(np.max(np.abs(expected)))
  err = np.abs(actual - expected)
  bad = err > atol + rtol * np.abs(expected)
  assert not bad.any(), (
      f"{name}: {int(bad.sum())} of {bad.size} values differ from the unsharded reference "
      f"(max abs error {float(err.max()):.3g}, allowed {atol:.3g} + {rtol:g}*|expected|)"
  )


# --------------------------------------------------------------------------- attention cases


def attention_spec(num_query_heads, num_kv_heads, tensor, fsdp, build_mode, steps, dtype="float32", quantize=False):
  devices = tensor * fsdp
  return {
      "kind": "attention",
      "per_device_batch_size": 1,
      "max_target_length": MAX_TARGET,
      "prefill_length": PREFILL,
      "emb_dim": EMB,
      "num_query_heads": num_query_heads,
      "num_kv_heads": num_kv_heads,
      "head_dim": HEAD_DIM,
      "tensor": tensor,
      "fsdp": fsdp,
      "build_mode": build_mode,
      "action": "run",
      "steps": steps,
      "dtype": dtype,
      "quantize_kvcache": quantize,
  }, devices


def check_layout(result, num_query_heads, num_kv_heads, tensor, fsdp):
  layout = result["layout"]
  assert set(layout) == {"query.kernel", "key.kernel", "value.kernel", "out.kernel"}, sorted(layout)
  assert result["mesh"].get("tensor") == tensor and result["mesh"].get("fsdp") == fsdp, result["mesh"]
  query, out = layout["query.kernel"], layout["out.kernel"]
  # Query heads stay split across the tensor shards, in both projections that carry them.
  assert "tensor" in query["spec"][1], f"query projection heads are not split over tensor: {query}"
  assert query["shard_shape"][1] == num_query_heads // tensor, query
  assert "tensor" in out["spec"][0], f"output projection heads are not split over tensor: {out}"
  assert out["shard_shape"][0] == num_query_heads // tensor, out
  for name in ("key.kernel", "value.kernel"):
    kv = layout[name]
    if num_kv_heads == 1:
      assert kv["spec"][1] == [], f"{name}: a single K/V head must be replicated, got {kv}"
    else:
      assert "tensor" in kv["spec"][1], f"{name}: K/V heads are not split over tensor: {kv}"
      assert kv["shard_shape"][1] == num_kv_heads // tensor, kv
  if fsdp > 1:
    # The FSDP split of the embedding axis stays in place.
    for name, dim in (("query.kernel", 0), ("key.kernel", 0), ("value.kernel", 0), ("out.kernel", 2)):
      assert "fsdp" in layout[name]["spec"][dim], f"{name}: embedding axis no longer split over fsdp: {layout[name]}"


TRAIN_LAYOUTS = [
    # (query heads, kv heads, tensor, fsdp)
    pytest.param(4, 1, 4, 1, id="mqa-tensor4"),
    pytest.param(4, 1, 2, 2, id="mqa-fsdp2-tensor2"),
    pytest.param(8, 1, 4, 1, id="mqa-8q-tensor4"),
]


@pytest.mark.parametrize("num_query_heads,num_kv_heads,tensor,fsdp", TRAIN_LAYOUTS)
def test_train_forward_and_gradients_match_unsharded(num_query_heads, num_kv_heads, tensor, fsdp):
  batch = tensor * fsdp
  params, inputs, cotangent = make_problem(num_query_heads, num_kv_heads, batch, seed=num_query_heads * 10 + tensor)
  spec, devices = attention_spec(num_query_heads, num_kv_heads, tensor, fsdp, "train", [{"kind": "train"}, {"kind": "grad"}])
  arrays = {f"param.{name}": value for name, value in params.items()}
  arrays.update(inputs=inputs, cotangent=cotangent)
  result, out = run_harness(spec, arrays, devices)
  _require_ok(result)
  check_layout(result, num_query_heads, num_kv_heads, tensor, fsdp)

  p64, x64, c64 = _as64(params), jnp.asarray(inputs, jnp.float64), jnp.asarray(cotangent, jnp.float64)
  assert_close(out["train"], reference_attention(p64, x64), "train output", 1e-4, 1e-5)

  def loss(p, x):
    return jnp.sum(reference_attention(p, x) * c64)

  param_grads, input_grad = jax.grad(loss, argnums=(0, 1))(p64, x64)
  assert_close(out["grad.inputs"], input_grad, "input gradient", 1e-4, 2e-5)
  grads = {key.removeprefix("grad.param."): value for key, value in out.items() if key.startswith("grad.param.")}
  assert set(grads) == set(params), sorted(grads)
  for name, grad in grads.items():
    assert_close(grad, param_grads[name], f"{name} gradient", 1e-4, 2e-5)


INFERENCE_LAYOUTS = [
    pytest.param(4, 1, 4, 1, id="mqa-tensor4"),
    pytest.param(4, 1, 2, 2, id="mqa-fsdp2-tensor2"),
    pytest.param(8, 1, 4, 1, id="mqa-8q-tensor4"),
    pytest.param(4, 4, 4, 1, id="mha-tensor4"),
    pytest.param(4, 2, 2, 2, id="gqa-fsdp2-tensor2"),
    pytest.param(8, 4, 4, 1, id="gqa-8q4kv-tensor4"),
]


@pytest.mark.parametrize("num_query_heads,num_kv_heads,tensor,fsdp", INFERENCE_LAYOUTS)
def test_prefill_and_decode_match_unsharded(num_query_heads, num_kv_heads, tensor, fsdp):
  batch = tensor * fsdp
  params, inputs, _ = make_problem(num_query_heads, num_kv_heads, batch, seed=1000 + num_query_heads * 10 + num_kv_heads)
  steps = [
      {"kind": "train"},
      {"kind": "prefill", "length": PREFILL},
      {"kind": "decode", "start": PREFILL, "stop": TOTAL},
  ]
  spec, devices = attention_spec(num_query_heads, num_kv_heads, tensor, fsdp, "prefill", steps)
  arrays = {f"param.{name}": value for name, value in params.items()}
  arrays["inputs"] = inputs
  result, out = run_harness(spec, arrays, devices)
  _require_ok(result)
  check_layout(result, num_query_heads, num_kv_heads, tensor, fsdp)
  expected = np.asarray(reference_attention(_as64(params), jnp.asarray(inputs, jnp.float64)))
  assert_close(out["train"], expected, "train output", 1e-4, 1e-5)
  assert_close(out["prefill"], expected[:, :PREFILL], "prefill output", 1e-4, 1e-5)
  assert_close(out["decode"], expected[:, PREFILL:], "decode output", 1e-4, 1e-5)


def test_mqa_decode_with_int8_kv_cache():
  num_query_heads, num_kv_heads, tensor, fsdp = 4, 1, 4, 1
  params, inputs, _ = make_problem(num_query_heads, num_kv_heads, tensor, seed=77)
  steps = [{"kind": "prefill", "length": PREFILL}, {"kind": "decode", "start": PREFILL, "stop": TOTAL}]
  spec, devices = attention_spec(num_query_heads, num_kv_heads, tensor, fsdp, "prefill", steps, dtype="bfloat16", quantize=True)
  arrays = {f"param.{name}": value for name, value in params.items()}
  arrays["inputs"] = inputs
  result, out = run_harness(spec, arrays, devices)
  _require_ok(result)
  check_layout(result, num_query_heads, num_kv_heads, tensor, fsdp)
  expected = np.asarray(reference_attention(_as64(params), jnp.asarray(inputs, jnp.float64)))
  # bfloat16 activations and an int8 cache: a few percent of the output scale.
  assert_close(out["prefill"], expected[:, :PREFILL], "prefill output (bfloat16)", 0.0, 5e-2)
  assert_close(out["decode"], expected[:, PREFILL:], "decode output (int8 KV cache)", 0.0, 5e-2)


def assert_clear_kv_head_rejection(result, what):
  assert not result.get("ok"), f"{what} with 2 K/V heads over 4 tensor shards ran; it must be rejected"
  assert result["error_type"] == "ValueError", (
      f"{what}: expected a ValueError that explains the K/V head split, got {result['error_type']}: {result['error'][:500]}"
  )
  message = result["error"]
  assert re.search(r"(?<![\d.])2(?![\d.])", message) and re.search(r"(?<![\d.])4(?![\d.])", message), (
      f"{what}: the error must state the K/V head count (2) and the shard count (4): {message[:1000]}"
  )


@pytest.mark.parametrize("build_mode", ["train", "prefill", "autoregressive"])
def test_indivisible_gqa_is_rejected_when_the_layer_is_built(build_mode):
  spec, devices = attention_spec(8, 2, 4, 1, build_mode, [])
  spec["action"] = "construct"
  result, _ = run_harness(spec, None, devices)
  assert_clear_kv_head_rejection(result, f"building a {build_mode} attention layer")


# --------------------------------------------------------------------------- flash attention

FLASH_SEQ, FLASH_BLOCK = 128, 64


def reference_flash(query, key, value):
  group = query.shape[2] // key.shape[2]
  logits = jnp.einsum("bqhd,bkhd->bhqk", query, jnp.repeat(key, group, axis=2))
  causal = jnp.tril(jnp.ones((query.shape[1], key.shape[1]), dtype=bool))
  probs = jax.nn.softmax(jnp.where(causal[None, None], logits, -jnp.inf), axis=-1)
  return jnp.einsum("bhqk,bkhd->bqhd", probs, jnp.repeat(value, group, axis=2))


def assert_relative_l2(actual, expected, name, tolerance):
  actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
  assert actual.shape == expected.shape, f"{name}: shape {actual.shape}, expected {expected.shape}"
  assert np.all(np.isfinite(actual)), f"{name}: non-finite values"
  error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
  assert error < tolerance, f"{name}: relative L2 error {error:.3g} against the unsharded reference (allowed {tolerance})"


def flash_spec(num_query_heads, num_kv_heads, tensor, fsdp, grad):
  return {
      "kind": "flash",
      "per_device_batch_size": 1,
      "seq_len": FLASH_SEQ,
      "block": FLASH_BLOCK,
      "num_query_heads": num_query_heads,
      "num_kv_heads": num_kv_heads,
      "head_dim": HEAD_DIM,
      "tensor": tensor,
      "fsdp": fsdp,
      "grad": grad,
  }, tensor * fsdp


def flash_problem(num_query_heads, num_kv_heads, batch, seed):
  rng = np.random.default_rng(seed)
  shape = lambda heads: (batch, FLASH_SEQ, heads, HEAD_DIM)  # noqa: E731
  return {
      "query": rng.normal(size=shape(num_query_heads)).astype(np.float32),
      "key": rng.normal(size=shape(num_kv_heads)).astype(np.float32),
      "value": rng.normal(size=shape(num_kv_heads)).astype(np.float32),
      "cotangent": rng.normal(size=shape(num_query_heads)).astype(np.float32),
  }


@pytest.mark.parametrize(
    "num_query_heads,num_kv_heads,tensor,fsdp",
    [
        pytest.param(4, 1, 4, 1, id="mqa-tensor4"),
        pytest.param(8, 1, 4, 1, id="mqa-8q-tensor4"),
        pytest.param(8, 1, 2, 2, id="mqa-8q-fsdp2-tensor2"),
        pytest.param(8, 4, 4, 1, id="gqa-8q4kv-tensor4"),
    ],
)
def test_flash_attention_matches_unsharded(num_query_heads, num_kv_heads, tensor, fsdp):
  spec, devices = flash_spec(num_query_heads, num_kv_heads, tensor, fsdp, grad=True)
  arrays = flash_problem(num_query_heads, num_kv_heads, devices, seed=500 + num_query_heads * 10 + tensor)
  result, out = run_harness(spec, arrays, devices)
  _require_ok(result)
  assert result["mesh"].get("tensor") == tensor and result["mesh"].get("fsdp") == fsdp, result["mesh"]
  q, k, v, c = (jnp.asarray(arrays[name], jnp.float64) for name in ("query", "key", "value", "cotangent"))
  # The kernel computes logits in bfloat16, so compare by relative L2 error, as upstream's flash tests do.
  assert_relative_l2(out["out"], reference_flash(q, k, v), "flash output", 2e-2)
  grads = jax.grad(lambda q, k, v: jnp.sum(reference_flash(q, k, v) * c), argnums=(0, 1, 2))(q, k, v)
  for name, expected in zip(("query", "key", "value"), grads):
    assert_relative_l2(out[f"grad.{name}"], expected, f"flash {name} gradient", 5e-2)


def test_flash_attention_rejects_indivisible_gqa():
  spec, devices = flash_spec(8, 2, 4, 1, grad=False)
  result, _ = run_harness(spec, flash_problem(8, 2, devices, seed=9), devices)
  assert_clear_kv_head_rejection(result, "flash attention")


# --------------------------------------------------------------------------- end-to-end pre-training


TRAIN_OVERRIDES = {
    "run_name": "verifier",
    "steps": 5,
    "dataset_type": "synthetic",
    "enable_checkpointing": False,
    "base_emb_dim": 64,
    "base_num_query_heads": 4,
    "base_mlp_dim": 128,
    "base_num_decoder_layers": 2,
    "head_dim": 16,
    "vocab_size": 256,
    "max_target_length": 64,
    "attention": "dot_product",
    "dtype": "float32",
    "weight_dtype": "float32",
    "matmul_precision": "highest",
    "learning_rate": 1e-2,
    "learning_rate_schedule_steps": 100,
    "warmup_steps_fraction": 0,
    "log_period": 1000,
}
METRICS = ("learning/loss", "learning/raw_grad_norm", "learning/param_norm")
_single_device_metrics = {}


def _train(num_kv_heads, devices, **mesh):
  overrides = dict(TRAIN_OVERRIDES, base_num_kv_heads=num_kv_heads, per_device_batch_size=NUM_DEVICES // devices, **mesh)
  result, _ = run_harness({"kind": "train", "overrides": overrides}, None, devices)
  _require_ok(result)
  assert result["devices"] == devices, result["devices"]
  rows = result["metrics"]
  assert [int(row["step"]) for row in rows] == list(range(TRAIN_OVERRIDES["steps"])), [row.get("step") for row in rows]
  return np.array([[row[name] for name in METRICS] for row in rows], dtype=np.float64)


def _single_device(num_kv_heads):
  if num_kv_heads not in _single_device_metrics:
    metrics = _train(num_kv_heads, 1, ici_fsdp_parallelism=1, ici_tensor_parallelism=1)
    # The loss of a freshly initialized model is close to log(vocab), and training lowers it.
    assert abs(metrics[0, 0] - math.log(256)) < 1.0, metrics[0]
    assert metrics[-1, 0] < metrics[0, 0] - 0.1, metrics[:, 0]
    _single_device_metrics[num_kv_heads] = metrics
  return _single_device_metrics[num_kv_heads]


@pytest.mark.parametrize(
    "num_kv_heads,fsdp,tensor",
    [
        pytest.param(1, 1, 4, id="mqa-tensor4"),
        pytest.param(1, 2, 2, id="mqa-fsdp2-tensor2"),
        pytest.param(2, 2, 2, id="gqa-fsdp2-tensor2"),
    ],
)
def test_pretraining_steps_match_single_device(num_kv_heads, fsdp, tensor):
  reference = _single_device(num_kv_heads)
  metrics = _train(num_kv_heads, NUM_DEVICES, ici_fsdp_parallelism=fsdp, ici_tensor_parallelism=tensor)
  for column, name in enumerate(METRICS):
    assert_close(metrics[:, column], reference[:, column], f"{name} per step", 1e-4, 0.0)
