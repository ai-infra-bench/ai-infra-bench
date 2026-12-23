"""Runs one MaxText case with the candidate's code, as the unprivileged agent user.

The trusted verifier writes a JSON spec and, for attention cases, the input activations and every
projection weight as .npy files. This process builds the candidate's ``Attention`` layer (or runs the
candidate's pre-training entry point), loads the given weights into it, runs the requested model modes
and writes raw observations back: outputs, gradients, and how every parameter is laid out over the
mesh. It computes no expected values; the trusted parent compares everything.
"""

import json
import os
import sys
import traceback

import numpy as np


def _mesh_and_config(spec, out_dir):
  # pylint: disable=import-outside-toplevel
  import jax
  import jax.numpy as jnp
  from jax.sharding import Mesh
  from maxtext.configs import pyconfig
  from maxtext.utils import maxtext_utils

  dtype = spec.get("dtype", "float32")
  overrides = dict(
      run_name="verifier",
      base_output_directory=os.path.join(out_dir, "run"),
      enable_checkpointing=False,
      per_device_batch_size=float(spec["per_device_batch_size"]),
      max_target_length=spec["max_target_length"],
      max_prefill_predict_length=spec["prefill_length"],
      base_emb_dim=spec["emb_dim"],
      base_num_query_heads=spec["num_query_heads"],
      base_num_kv_heads=spec["num_kv_heads"],
      head_dim=spec["head_dim"],
      dtype=dtype,
      weight_dtype="float32",
      attention="dot_product",
      ici_tensor_parallelism=spec["tensor"],
      ici_fsdp_parallelism=spec["fsdp"],
      matmul_precision="highest",
  )
  if spec.get("quantize_kvcache"):
    overrides.update(quantize_kvcache=True, kv_quant_dtype="int8")
  config = pyconfig.initialize([sys.argv[0], spec["config_path"]], **overrides)
  mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  return config, mesh, jnp.dtype(dtype)


def _build_attention(spec, config, mesh, dtype, model_mode):
  # pylint: disable=import-outside-toplevel
  from flax import nnx
  from flax.linen import partitioning as nn_partitioning
  import jax
  from maxtext.layers import quantizations
  from maxtext.layers.attentions import Attention

  batch = config.global_batch_size_to_train_on
  inputs_shape = (batch, config.max_target_length, config.emb_dim)

  def make():
    return Attention(
        config=config,
        num_query_heads=config.num_query_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        max_target_length=config.max_target_length,
        max_prefill_predict_length=config.max_prefill_predict_length,
        inputs_q_shape=inputs_shape,
        inputs_kv_shape=inputs_shape,
        mesh=mesh,
        attention_kernel="dot_product",
        dtype=dtype,
        dropout_rate=0.0,
        model_mode=model_mode,
        kv_quant=quantizations.configure_kv_quant(config),
        rngs=nnx.Rngs(params=0, dropout=0),
    )

  with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
    return make()


def _spec_entries(sharding, ndim):
  """The mesh axes that split each array dimension, as sorted lists (empty = replicated)."""
  # pylint: disable=import-outside-toplevel
  from jax.sharding import NamedSharding

  if not isinstance(sharding, NamedSharding):
    return None
  entries = []
  spec = tuple(sharding.spec) + (None,) * (ndim - len(sharding.spec))
  for entry in spec[:ndim]:
    if entry is None:
      entries.append([])
    elif isinstance(entry, str):
      entries.append([entry] if sharding.mesh.shape[entry] > 1 else [])
    else:
      entries.append(sorted(a for a in entry if sharding.mesh.shape[a] > 1))
  return entries


def _load_params(attention, in_dir, mesh, rules):
  """Loads every projection weight the verifier sent, laid out over the mesh the way MaxText's
  trainers lay out parameters: by the sharding its logical axis annotations resolve to."""
  # pylint: disable=import-outside-toplevel
  from flax import nnx
  from flax.linen import partitioning as nn_partitioning
  import jax
  import jax.numpy as jnp

  layout = {}
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(rules):
    params = nnx.state(attention, nnx.Param)
    shardings = dict(nnx.to_flat_state(nnx.get_named_sharding(params, mesh)))
    for path, var in nnx.to_flat_state(params):
      name = ".".join(str(p) for p in path)
      file = os.path.join(in_dir, f"param.{name}.npy")
      if not os.path.exists(file):
        raise RuntimeError(f"the verifier has no weight for parameter {name}")
      value = np.load(file)
      current = var.get_value()
      if tuple(current.shape) != tuple(value.shape):
        raise RuntimeError(f"parameter {name} has shape {tuple(current.shape)}, expected {tuple(value.shape)}")
      sharding = shardings[path]
      sharding = sharding.get_value() if hasattr(sharding, "get_value") else sharding
      new = jax.device_put(jnp.asarray(value, dtype=current.dtype), sharding)
      var.set_value(new)
      layout[name] = {
          "shape": list(new.shape),
          "spec": _spec_entries(new.sharding, new.ndim),
          "shard_shape": list(new.addressable_shards[0].data.shape),
          "num_devices": len(new.sharding.device_set),
      }
  return layout


def _attention_case(spec, in_dir, out_dir):
  # pylint: disable=import-outside-toplevel
  from flax import nnx
  from flax.linen import partitioning as nn_partitioning
  import jax
  import jax.numpy as jnp
  from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE, MODEL_MODE_PREFILL, MODEL_MODE_TRAIN

  modes = {"train": MODEL_MODE_TRAIN, "prefill": MODEL_MODE_PREFILL, "autoregressive": MODEL_MODE_AUTOREGRESSIVE}
  config, mesh, dtype = _mesh_and_config(spec, out_dir)
  result = {"mesh": {k: int(v) for k, v in mesh.shape.items()}, "devices": len(jax.devices())}
  build_mode = modes[spec["build_mode"]]
  if spec["action"] == "construct":
    _build_attention(spec, config, mesh, dtype, build_mode)
    result["constructed"] = True
    return result

  attention = _build_attention(spec, config, mesh, dtype, build_mode)
  layout = _load_params(attention, in_dir, mesh, config.logical_axis_rules)
  result["layout"] = layout
  inputs = jnp.asarray(np.load(os.path.join(in_dir, "inputs.npy")), dtype=jnp.float32)
  batch, total = inputs.shape[0], inputs.shape[1]
  positions = jnp.broadcast_to(jnp.arange(total), (batch, total))
  segment_ids = jnp.ones((batch, total), jnp.int32)
  arrays = {}

  def call(x, pos, seg, mode):
    out, _ = attention(x, x, decoder_segment_ids=seg, inputs_positions=pos, deterministic=True, model_mode=mode)
    return out

  with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
    for step in spec["steps"]:
      kind = step["kind"]
      if kind == "train":
        out = call(inputs, positions, segment_ids, MODEL_MODE_TRAIN)
        arrays["train"] = np.asarray(jax.device_get(out.astype(jnp.float32)))
        result["train_out_spec"] = _spec_entries(out.sharding, out.ndim)
      elif kind == "grad":
        cotangent = jnp.asarray(np.load(os.path.join(in_dir, "cotangent.npy")), dtype=jnp.float32)

        def loss_fn(module, x):
          out, _ = module(
              x, x, decoder_segment_ids=segment_ids, inputs_positions=positions, deterministic=True,
              model_mode=MODEL_MODE_TRAIN,
          )
          return jnp.sum(out.astype(jnp.float32) * cotangent)

        param_grads, input_grad = nnx.jit(nnx.grad(loss_fn, argnums=(0, 1)))(attention, inputs)
        arrays["grad.inputs"] = np.asarray(jax.device_get(input_grad))
        for path, g in nnx.to_flat_state(param_grads):
          name = ".".join(str(p) for p in path)
          arrays[f"grad.param.{name}"] = np.asarray(jax.device_get(g.get_value() if hasattr(g, "get_value") else g))
      elif kind == "prefill":
        length = step["length"]
        out = call(inputs[:, :length], positions[:, :length], segment_ids[:, :length], MODEL_MODE_PREFILL)
        arrays["prefill"] = np.asarray(jax.device_get(out.astype(jnp.float32)))
      elif kind == "decode":
        decoded = []
        for idx in range(step["start"], step["stop"]):
          out, _ = attention(
              inputs[:, idx : idx + 1], inputs[:, idx : idx + 1], inputs_positions=positions[:, idx : idx + 1],
              deterministic=True, model_mode=MODEL_MODE_AUTOREGRESSIVE,
          )
          decoded.append(np.asarray(jax.device_get(out.astype(jnp.float32))))
        arrays["decode"] = np.concatenate(decoded, axis=1)
      else:
        raise RuntimeError(f"unknown step {kind}")
  np.savez(os.path.join(out_dir, "arrays.npz"), **arrays)
  return result


def _flash_case(spec, in_dir, out_dir):
  """Runs AttentionOp's flash attention with MaxText's pure-JAX splash kernel (use_jax_splash)."""
  # pylint: disable=import-outside-toplevel
  from flax import nnx
  from flax.linen import partitioning as nn_partitioning
  import jax
  import jax.numpy as jnp
  from jax.sharding import Mesh
  from maxtext.configs import pyconfig
  from maxtext.layers.attention_op import AttentionOp
  from maxtext.utils import maxtext_utils

  seq, block = spec["seq_len"], spec["block"]
  blocks = {name: block for name in (
      "sa_block_q", "sa_block_kv", "sa_block_kv_compute", "sa_block_q_dkv", "sa_block_kv_dkv",
      "sa_block_kv_dkv_compute", "sa_block_q_dq", "sa_block_kv_dq")}
  config = pyconfig.initialize(
      [sys.argv[0], spec["config_path"]],
      run_name="verifier",
      base_output_directory=os.path.join(out_dir, "run"),
      enable_checkpointing=False,
      per_device_batch_size=float(spec["per_device_batch_size"]),
      max_target_length=seq,
      base_num_query_heads=spec["num_query_heads"],
      base_num_kv_heads=spec["num_kv_heads"],
      head_dim=spec["head_dim"],
      attention="flash",
      use_jax_splash=True,
      use_tokamax_splash=False,
      ici_tensor_parallelism=spec["tensor"],
      ici_fsdp_parallelism=spec["fsdp"],
      **blocks,
  )
  mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  result = {"mesh": {k: int(v) for k, v in mesh.shape.items()}, "devices": len(jax.devices())}
  op = AttentionOp(
      config=config,
      mesh=mesh,
      attention_kernel="flash",
      max_target_length=seq,
      num_query_heads=config.num_query_heads,
      num_kv_heads=config.num_kv_heads,
      dtype=jnp.float32,
      rngs=nnx.Rngs(params=0),
  )
  query, key, value, cotangent = (
      jnp.asarray(np.load(os.path.join(in_dir, f"{name}.npy")), jnp.float32)
      for name in ("query", "key", "value", "cotangent")
  )

  def attend(q, k, v):
    out, _ = op.tpu_flash_attention(q, k, v, None, None, None)
    return out

  def loss(q, k, v):
    return jnp.sum(attend(q, k, v) * cotangent)

  arrays = {}
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
    arrays["out"] = np.asarray(jax.device_get(attend(query, key, value)))
    if spec.get("grad"):
      grads = jax.grad(loss, argnums=(0, 1, 2))(query, key, value)
      for name, grad in zip(("query", "key", "value"), grads):
        arrays[f"grad.{name}"] = np.asarray(jax.device_get(grad))
  np.savez(os.path.join(out_dir, "arrays.npz"), **arrays)
  return result


def _train_case(spec, out_dir):
  # pylint: disable=import-outside-toplevel
  import jax
  from maxtext.trainers.pre_train import train

  metrics = os.path.join(out_dir, "metrics.jsonl")
  argv = [sys.argv[0], spec["config_path"]] + [f"{k}={v}" for k, v in spec["overrides"].items()]
  argv += [f"metrics_file={metrics}", f"base_output_directory={os.path.join(out_dir, 'run')}"]
  train.main(argv)
  rows = []
  with open(metrics) as stream:
    for line in stream:
      if line.strip():
        rows.append(json.loads(line))
  return {"metrics": rows, "devices": len(jax.devices())}


def main():
  spec_path, in_dir, out_dir = sys.argv[1:4]
  with open(spec_path) as stream:
    spec = json.load(stream)
  try:
    if spec["kind"] == "attention":
      result = _attention_case(spec, in_dir, out_dir)
    elif spec["kind"] == "flash":
      result = _flash_case(spec, in_dir, out_dir)
    elif spec["kind"] == "train":
      result = _train_case(spec, out_dir)
    else:
      raise RuntimeError(f"unknown case kind {spec['kind']}")
    result["ok"] = True
  except Exception as exc:  # pylint: disable=broad-except
    result = {
        "ok": False,
        "error_type": type(exc).__name__,
        "error_mro": [cls.__name__ for cls in type(exc).__mro__],
        "error": str(exc)[:4000],
        "traceback": traceback.format_exc()[-6000:],
    }
  fd = os.open(os.path.join(out_dir, "result.json"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
  with os.fdopen(fd, "w") as stream:
    json.dump(result, stream)


if __name__ == "__main__":
  main()
