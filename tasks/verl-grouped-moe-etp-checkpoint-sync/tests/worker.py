#!/usr/bin/env python3
"""Unprivileged observation-only CPU worker for verl-grouped-moe-etp-checkpoint-sync.

Exercises real verl modules (delta_export, sharded_nixl_layout,
sharded_nixl_checkpoint_engine, delta_checkpoint_engine, delta_loader,
vllm_weight_transfer, engine.utils, and MegatronEngine.get_per_tensor_param_hf_shard)
while stubbing only unavailable GPU/Megatron/vLLM/NIXL external packages.

Does NOT depend on private helper names introduced by any specific patch.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import dataclasses
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import traceback
from types import ModuleType, SimpleNamespace
from typing import Any

import torch


def _install_megatron_stubs(
    *,
    pp_world: int = 1,
    tp_world: int = 1,
    tp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
    etp_size: int = 1,
    etp_rank: int = 0,
    dp_world: int = 1,
    dp_rank: int = 0,
    edp_world: int = 1,
    edp_rank: int = 0,
    tp_group: Any = "tp",
    etp_group: Any = "etp",
    etp_ep_group: Any = "etp_ep",
) -> None:
    """Install minimal megatron.core and megatron.bridge stubs for CPU testing."""

    class MegatronParamMapping:
        pass

    def _get_pg_size(g):
        if g is None:
            return 1
        if isinstance(g, tuple) and len(g) == 2:
            return int(g[0])
        if g == tp_group:
            return tp_world
        if g == etp_group:
            return etp_size
        return 1

    def _get_pg_rank(g):
        if g is None:
            return 0
        if isinstance(g, tuple) and len(g) == 2:
            return int(g[1])
        if g == tp_group:
            return tp_rank
        if g == etp_group:
            return etp_rank
        return 0

    mc = ModuleType("megatron.core")
    mpu = ModuleType("megatron.core.parallel_state")
    mpu.get_pipeline_model_parallel_world_size = lambda: pp_world
    mpu.get_tensor_model_parallel_group = lambda: tp_group
    mpu.get_tensor_model_parallel_world_size = lambda: tp_world
    mpu.get_tensor_model_parallel_rank = lambda: tp_rank
    mpu.get_expert_model_parallel_world_size = lambda: ep_size
    mpu.get_expert_model_parallel_rank = lambda: ep_rank
    mpu.get_expert_tensor_parallel_world_size = lambda: etp_size
    mpu.get_expert_tensor_parallel_group = lambda: etp_group
    mpu.get_expert_tensor_parallel_rank = lambda: etp_rank
    mpu.get_expert_data_parallel_world_size = lambda: edp_world
    mpu.get_expert_data_parallel_rank = lambda: edp_rank
    mpu.get_expert_tensor_and_model_parallel_group = lambda: etp_ep_group
    mpu.get_data_parallel_world_size = lambda with_context_parallel=False: dp_world
    mpu.get_data_parallel_rank = lambda with_context_parallel=False: dp_rank
    mc.parallel_state = mpu

    mc_utils = ModuleType("megatron.core.utils")
    mc_utils.get_pg_size = _get_pg_size
    mc_utils.get_pg_rank = _get_pg_rank
    mc.utils = mc_utils

    mb = ModuleType("megatron.bridge")
    mb_models = ModuleType("megatron.bridge.models")
    mb_conv = ModuleType("megatron.bridge.models.conversion")
    mb_pm = ModuleType("megatron.bridge.models.conversion.param_mapping")
    mb_pm.MegatronParamMapping = MegatronParamMapping

    root = ModuleType("megatron")
    root.core = mc
    root.bridge = mb

    for name, mod in (
        ("megatron", root),
        ("megatron.core", mc),
        ("megatron.core.parallel_state", mpu),
        ("megatron.core.utils", mc_utils),
        ("megatron.bridge", mb),
        ("megatron.bridge.models", mb_models),
        ("megatron.bridge.models.conversion", mb_conv),
        ("megatron.bridge.models.conversion.param_mapping", mb_pm),
    ):
        sys.modules[name] = mod
    return MegatronParamMapping


def _load_megatron_get_per_tensor_param_hf_shard():
    """Extract MegatronEngine.get_per_tensor_param_hf_shard from the real source file
    without importing heavy GPU-only megatron_utils modules. Relative imports inside
    the method resolve against the real candidate verl package."""
    import verl.workers.engine.megatron as meg_pkg

    impl_path = Path(meg_pkg.__file__).resolve().parent / "transformer_impl.py"
    src = impl_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(impl_path))
    method_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "MegatronEngine":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "get_per_tensor_param_hf_shard":
                    method_node = item
                    break
    if method_node is None:
        raise RuntimeError("MegatronEngine.get_per_tensor_param_hf_shard not found")
    mod_ast = ast.Module(body=[method_node], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns: dict[str, Any] = {
        "__name__": "verl.workers.engine.megatron.transformer_impl",
        "__package__": "verl.workers.engine.megatron",
        "__file__": str(impl_path),
    }
    exec(compile(mod_ast, str(impl_path), "exec"), ns)
    return ns["get_per_tensor_param_hf_shard"]


def _load_sharded_nixl_engine_mod():
    try:
        from verl.checkpoint_engine import sharded_nixl_checkpoint_engine as mod

        return mod
    except ImportError:
        pass

    import verl.checkpoint_engine as ce_pkg

    mod_name = "_verl_sharded_nixl_ce_verify"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    stub_name = "verl.checkpoint_engine.nixl_checkpoint_engine"
    stub = ModuleType(stub_name)

    @dataclasses.dataclass
    class NixlAgentMetadata:
        agent_name: str
        agent_metadata: bytes
        zmq_ip: str
        zmq_port: int

    class NixlAgent:
        pass

    stub.NixlAgentMetadata = NixlAgentMetadata
    stub.NixlAgent = NixlAgent
    path = Path(ce_pkg.__file__).resolve().parent / "sharded_nixl_checkpoint_engine.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    prev = sys.modules.get(stub_name)
    sys.modules[stub_name] = stub
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    finally:
        if prev is None:
            sys.modules.pop(stub_name, None)
        else:
            sys.modules[stub_name] = prev
    return mod


def _install_fake_vllm_weight_transfer() -> None:
    @dataclasses.dataclass(frozen=True)
    class _ParamMeta:
        name: str
        dtype: torch.dtype
        shape: tuple[int, ...]
        owners: tuple[int, ...] | None = None
        mesh_shape: tuple[int, ...] | None = None
        placements: tuple | None = None

    @dataclasses.dataclass
    class _SparseWeightPatch:
        name: str
        indices: torch.Tensor
        values: torch.Tensor
        full_shape: tuple[int, ...]

    @dataclasses.dataclass
    class _NCCLTrainerInitInfo:
        master_address: str
        master_port: int
        world_size: int
        rank: int
        packed: bool = True
        packed_buffer_size_bytes: int = 0
        packed_num_buffers: int = 2
        use_load_plan: bool = False

    @dataclasses.dataclass
    class _SparseNCCLTrainerInitInfo:
        master_address: str
        master_port: int
        world_size: int
        rank: int

    vllm_mod = ModuleType("vllm")
    vllm_dist = ModuleType("vllm.distributed")
    vllm_wt = ModuleType("vllm.distributed.weight_transfer")
    vllm_base = ModuleType("vllm.distributed.weight_transfer.base")
    vllm_base.WeightTransferInitInfo = object
    vllm_base.WeightTransferUpdateInfo = object
    vllm_nccl = ModuleType("vllm.distributed.weight_transfer.nccl_engine")
    vllm_nccl.NCCLTrainerInitInfo = _NCCLTrainerInitInfo
    vllm_sparse = ModuleType("vllm.distributed.weight_transfer.sparse_nccl_engine")
    vllm_sparse.SparseNCCLTrainerInitInfo = _SparseNCCLTrainerInitInfo
    vllm_sparse.SparseWeightPatch = _SparseWeightPatch
    vllm_sparse.SparseNCCLWeightTransferEngine = object

    vllm_mod.distributed = vllm_dist
    vllm_dist.weight_transfer = vllm_wt
    vllm_wt.base = vllm_base
    vllm_wt.nccl_engine = vllm_nccl
    vllm_wt.sparse_nccl_engine = vllm_sparse

    for name, mod in (
        ("vllm", vllm_mod),
        ("vllm.distributed", vllm_dist),
        ("vllm.distributed.weight_transfer", vllm_wt),
        ("vllm.distributed.weight_transfer.base", vllm_base),
        ("vllm.distributed.weight_transfer.nccl_engine", vllm_nccl),
        ("vllm.distributed.weight_transfer.sparse_nccl_engine", vllm_sparse),
    ):
        sys.modules[name] = mod


def _reassemble_from_layout(layout, recv_bufs: list[bytearray], name: str) -> torch.Tensor:
    entry = layout.entry_by_name[name]
    raw = bytearray()
    for slot in layout.slots_by_name[name]:
        raw.extend(recv_bufs[slot.bucket_id][slot.offset : slot.offset + slot.chunk_size])
    assert len(raw) == entry.nbytes
    return torch.frombuffer(bytes(raw), dtype=entry.dtype).reshape(entry.shape).clone()


def _patch_dist(overrides: dict[str, Any]):
    saved = {k: getattr(torch.distributed, k) for k in overrides}
    for k, v in overrides.items():
        setattr(torch.distributed, k, v)
    return saved


def _restore_dist(saved: dict[str, Any]) -> None:
    for k, v in saved.items():
        setattr(torch.distributed, k, v)


# ---------------------------------------------------------------------------
# P1: Standalone ETP > 1 routing in build_export_index
# ---------------------------------------------------------------------------
def run_p1(ch: dict[str, Any]) -> dict[str, Any]:
    from verl.workers.engine.megatron.utils import delta_export as de

    rows_i, cols_i = int(ch["p1_rows"]), int(ch["p1_cols"])
    full = torch.arange(rows_i * cols_i * 2, dtype=torch.bfloat16).view(rows_i, cols_i * 2)
    shards = list(full.chunk(2, dim=1))
    out: dict[str, Any] = {}

    class DummyMapping:
        is_expert = True
        is_grouped_export = False

        def __init__(self, etp_rank: int):
            self.etp_rank = etp_rank
            self.tp_size = 2
            self.tp_rank = etp_rank
            self._etp_group = (2, etp_rank)
            self._tp_group = (1, 0)
            self.ep_group = (1, 0)
            self.pp_group = (1, 0)

        def gather_from_tp_ranks(self, tensor):
            return [tensor, tensor]

        def megatron_to_hf(self, buf, module):
            chunks = self.gather_from_tp_ranks(buf)
            return {"model.layers.0.mlp.experts.0.down_proj.weight": torch.cat(chunks, dim=1)}

    contributing = []
    gathered_indices = []
    gathered_values = []
    gather_groups = []
    for etp_rank in (0, 1):
        base_cls = _install_megatron_stubs(
            pp_world=1,
            tp_world=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            etp_size=2,
            etp_rank=etp_rank,
            edp_world=1,
            edp_rank=0,
            tp_group="tp_only",
            etp_group="etp_only",
            etp_ep_group="etp_ep_group",
        )
        col_cls = type("ColMap", (DummyMapping, base_cls), {})
        mapping = col_cls(etp_rank)
        module = SimpleNamespace(config=SimpleNamespace(num_moe_experts=4))
        task = SimpleNamespace(
            mapping=mapping,
            param_weight=shards[etp_rank].clone(),
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.weight0",
            megatron_module=module,
        )
        bridge = SimpleNamespace(get_conversion_tasks=lambda model, t=task: [t])

        def _all_gather(dst, local):
            dst[:] = [local, local]

        saved = _patch_dist(
            {
                "get_world_size": lambda group=None: 1 if group == "tp_only" else 2,
                "all_gather_object": _all_gather,
            }
        )
        try:
            idx_list = de.build_export_index(bridge, None, {})
        finally:
            _restore_dist(saved)

        assert len(idx_list) == 1
        rec = idx_list[0]
        contributing.append(bool(rec.spec.contributes))
        gather_groups.append(rec.spec.gather_group)

        lval = shards[etp_rank].flatten()
        lidx = torch.arange(lval.numel(), dtype=torch.int64)
        slots, _dt, counts, hf_idx, hf_val = de.mcore_hf_delta_entry(rec, 0, lidx, lval, {})
        assert slots == [("model.layers.0.mlp.experts.0.down_proj.weight", tuple(full.shape))]
        gathered_indices.append(hf_idx)
        gathered_values.append(hf_val)

    # Reassemble full tensor from both standalone ETP ranks' deltas
    reassembled = torch.full((full.numel(),), float("nan"), dtype=torch.bfloat16)
    for gi, gv in zip(gathered_indices, gathered_values, strict=True):
        reassembled[gi.long()] = gv
    reassembled = reassembled.view_as(full)
    out["contributing"] = contributing
    out["gather_groups_non_none"] = all(g is not None for g in gather_groups)
    out["gather_groups_are_etp_ep"] = gather_groups == ["etp_ep_group", "etp_ep_group"]
    out["disjoint_count_sum"] = int(sum(g.numel() for g in gathered_indices))
    out["expected_numel"] = int(full.numel())
    out["exact_match"] = bool(torch.equal(reassembled, full))
    return out


# ---------------------------------------------------------------------------
# P2: Grouped-export 3D MoE delta, replay, 1D/multi-key, shape guards, int64
# ---------------------------------------------------------------------------
def run_p2(ch: dict[str, Any]) -> dict[str, Any]:
    from safetensors.torch import save_file
    from verl.workers.engine.megatron.utils import delta_export as de

    base_cls = _install_megatron_stubs(pp_world=1, tp_world=1, ep_size=1, etp_size=1, edp_world=1)

    class SimpleMap(base_cls):
        def __init__(self, fn, *, is_expert=True, is_grouped=True, transpose=False, hf_param=None, group_key=None):
            self._fn = fn
            self.is_expert = is_expert
            self.is_grouped_export = is_grouped
            self.transpose_on_export = transpose
            self.hf_param = hf_param
            self.group_key = group_key
            self.pp_group = (1, 0)
            self._tp_group = (1, 0)
            self._etp_group = (1, 0)
            self.ep_group = (1, 0)

        def megatron_to_hf(self, buf, module):
            return self._fn(buf, module)

    def _build_one(task, *, bridge_extra=None, model=None, slot_cache=None):
        def _all_gather(dst, local):
            dst[:] = [local]

        saved = _patch_dist({"get_world_size": lambda group=None: 1, "all_gather_object": _all_gather})
        try:
            bridge = SimpleNamespace(get_conversion_tasks=lambda m: [task], **(bridge_extra or {}))
            idx = de.build_export_index(bridge, model, slot_cache if slot_cache is not None else {})
            return idx[0]
        finally:
            _restore_dist(saved)

    # 2a. EP x ETP disjoint + bitwise exact + sparse subset + cached replay
    E, R, C = 4, 6, 5
    weights = torch.arange(E * R * C, dtype=torch.bfloat16).view(E, R, C)
    positions = torch.arange(weights.numel(), dtype=torch.int64).view_as(weights)
    ep_etp_ok = True
    for expert in range(E):
        for rank in range(2):
            shard = weights[expert].chunk(2)[rank]

            def conv(buf, module, rank=rank):
                other = torch.full_like(buf, float("nan") if buf.is_floating_point() else -1)
                return {"gate_up": torch.cat([other, buf] if rank else [buf, other])}

            module = SimpleNamespace(config=SimpleNamespace(num_moe_experts=E))
            # Vary parameter naming patterns across experts to test extraction
            pname = (
                f"decoder.layers.0.mlp.experts.local_experts.{expert}.linear_fc1.weight"
                if expert == 0
                else (
                    f"model.layers.0.mlp.experts.{expert}.gate_proj.weight"
                    if expert == 1
                    else f"decoder.layers.0.mlp.experts.linear_fc1.weight{expert}"
                )
            )
            task = SimpleNamespace(
                mapping=SimpleMap(conv),
                param_weight=shard,
                global_param_name=pname,
                megatron_module=module,
            )
            sc: dict = {}
            rec = _build_one(task, slot_cache=sc)
            flat = shard.flatten()
            slots, dt, counts, hf_idx, hf_val = de.mcore_hf_delta_entry(
                rec, 0, torch.arange(flat.numel()), flat, sc
            )
            expected = positions[expert].chunk(2)[rank].flatten()
            ok = (
                slots == [("gate_up", (E, R, C))]
                and dt == "bfloat16"
                and counts.tolist() == [shard.numel()]
                and hf_idx.dtype == torch.int32
                and torch.equal(hf_idx.long(), expected)
                and torch.equal(hf_val, flat)
            )
            # Cached replay (lidx=None) must match value order & counts
            rslots, _, rcounts, ridx, rval = de.mcore_hf_delta_entry(rec, 0, None, flat, sc)
            ok = ok and ridx is None and rslots == slots and torch.equal(rcounts, counts)
            ok = ok and torch.equal(rval.view(torch.int16), hf_val.view(torch.int16))
            # Sparse subset
            local = torch.tensor([0, min(4, flat.numel() - 1), flat.numel() - 1], dtype=torch.int64)
            _, _, scounts, sidx, sval = de.mcore_hf_delta_entry(rec, 0, local, flat[local], sc)
            ok = ok and scounts.tolist() == [3] and torch.equal(sidx.long(), expected[local]) and torch.equal(sval, flat[local])
            ep_etp_ok = ep_etp_ok and ok

    # 2b. 1D bias (transpose_on_export=True should be no-op) + multi-key split
    bias = torch.arange(4, dtype=torch.bfloat16)
    b_mod = SimpleNamespace(config=SimpleNamespace(num_moe_experts=3))
    b_task = SimpleNamespace(
        mapping=SimpleMap(lambda buf, m: {"b": buf}, transpose=True),
        param_weight=bias,
        global_param_name="decoder.layers.0.mlp.experts.linear_fc2.bias2",
        megatron_module=b_mod,
    )
    b_sc: dict = {}
    b_rec = _build_one(b_task, slot_cache=b_sc)
    bslots, _, bcounts, bidx, bval = de.mcore_hf_delta_entry(b_rec, 0, torch.arange(4), bias, b_sc)
    bias_ok = bslots == [("b", (3, 4))] and bcounts.tolist() == [4] and bidx.tolist() == [8, 9, 10, 11] and torch.equal(bval, bias)

    mk = torch.arange(24, dtype=torch.bfloat16).view(6, 4)
    mk_task = SimpleNamespace(
        mapping=SimpleMap(lambda buf, m: {"gate": buf.chunk(2)[0], "up": buf.chunk(2)[1]}),
        param_weight=mk,
        global_param_name="decoder.layers.0.mlp.experts.linear_fc1.weight2",
        megatron_module=b_mod,
    )
    mk_sc: dict = {}
    mk_rec = _build_one(mk_task, slot_cache=mk_sc)
    mslots, _, mcounts, midx, mval = de.mcore_hf_delta_entry(mk_rec, 0, torch.arange(24), mk.flatten(), mk_sc)
    multikey_ok = (
        mslots == [("gate", (3, 3, 4)), ("up", (3, 3, 4))]
        and mcounts.tolist() == [12, 12]
        and midx.tolist() == list(range(24, 36)) * 2
        and torch.equal(mval, mk.flatten())
    )

    # 2c. Non-grouped regression
    ng = torch.arange(12, dtype=torch.bfloat16).view(4, 3)
    ng_task = SimpleNamespace(
        mapping=SimpleMap(lambda buf, m: {"weight": buf}, is_expert=False, is_grouped=False),
        param_weight=ng,
        global_param_name="decoder.layers.0.self_attn.q_proj.weight",
        megatron_module=b_mod,
    )
    ng_sc: dict = {}
    ng_rec = _build_one(ng_task, slot_cache=ng_sc)
    nslots, _, ncounts, nidx, nval = de.mcore_hf_delta_entry(ng_rec, 0, torch.arange(12), ng.flatten(), ng_sc)
    nongrouped_ok = nslots == [("weight", (4, 3))] and ncounts.tolist() == [12] and nidx.tolist() == list(range(12)) and torch.equal(nval, ng.flatten())

    # 2d. Checkpoint shape guards via safetensors header lookup (indexed & unindexed scan)
    guard_errors = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        save_file({"weight": torch.zeros(4, 4, 3, dtype=torch.bfloat16)}, str(tmp / "a.safetensors"))
        save_file({"other": torch.zeros(4, 5, 7, dtype=torch.bfloat16)}, str(tmp / "b.safetensors"))

        for mode in ("indexed", "scan"):
            src_obj = SimpleNamespace(
                path=tmp,
                key_to_filename_map={"weight": "a.safetensors"} if mode == "indexed" else None,
            )
            hf_pre = SimpleNamespace(state=SimpleNamespace(source=src_obj))
            mod4 = SimpleNamespace(config=SimpleNamespace(num_moe_experts=4))
            t_ok = SimpleNamespace(
                mapping=SimpleMap(lambda buf, m: {"weight": buf}, hf_param="weight"),
                param_weight=torch.ones(4, 3, dtype=torch.bfloat16),
                global_param_name="decoder.layers.0.mlp.experts.linear_fc1.weight0",
                megatron_module=mod4,
            )
            rec_ok = _build_one(t_ok, bridge_extra={"hf_pretrained": hf_pre})
            _, _, c_ok, _, _ = de.mcore_hf_delta_entry(rec_ok, 0, torch.arange(12), torch.ones(12, dtype=torch.bfloat16), {})
            guard_errors[f"{mode}_valid"] = c_ok.tolist() == [12] and rec_ok.slots == [("weight", (4, 4, 3))]

            # Wrong num_experts must raise AssertionError matching checkpoint tensor shape
            mod8 = SimpleNamespace(config=SimpleNamespace(num_moe_experts=8))
            t_bad = SimpleNamespace(
                mapping=SimpleMap(lambda buf, m: {"weight": buf}, hf_param="weight"),
                param_weight=torch.ones(4, 3, dtype=torch.bfloat16),
                global_param_name="decoder.layers.0.mlp.experts.linear_fc1.weight0",
                megatron_module=mod8,
            )
            try:
                _build_one(t_bad, bridge_extra={"hf_pretrained": hf_pre})
                guard_errors[f"{mode}_wrong_experts"] = "NO_ERROR"
            except AssertionError as exc:
                guard_errors[f"{mode}_wrong_experts"] = "checkpoint tensor shape" in str(exc)

            # Already-stacked slice must raise AssertionError
            t_stacked = SimpleNamespace(
                mapping=SimpleMap(lambda buf, m: {"weight": buf}, hf_param="weight"),
                param_weight=torch.ones(4, 4, 3, dtype=torch.bfloat16),
                global_param_name="decoder.layers.0.mlp.experts.linear_fc1.weight0",
                megatron_module=mod4,
            )
            try:
                _build_one(t_stacked, bridge_extra={"hf_pretrained": hf_pre})
                guard_errors[f"{mode}_already_stacked"] = "NO_ERROR"
            except AssertionError as exc:
                guard_errors[f"{mode}_already_stacked"] = "checkpoint tensor shape" in str(exc)

    # Mismatched slot shape guard (non-grouped slot table fed to grouped record)
    slot_mismatch_ok = False
    try:
        ng_bad = SimpleNamespace(
            mapping=SimpleMap(lambda buf, m: {"weight": buf}, is_grouped=True),
            param_weight=torch.ones(4, 3, dtype=torch.bfloat16),
            global_param_name="decoder.layers.0.mlp.experts.linear_fc1.weight0",
            megatron_module=SimpleNamespace(config=SimpleNamespace(num_moe_experts=4)),
        )
        r_bad = _build_one(ng_bad)
        r_bad.slots = [("weight", (4, 3))]
        de.mcore_hf_delta_entry(r_bad, 0, torch.arange(12), torch.ones(12, dtype=torch.bfloat16), {})
    except AssertionError as exc:
        slot_mismatch_ok = "does not match slot shape" in str(exc)

    # 2e. PP placeholder and empty-row int32/int64 dtype alignment
    from verl.workers.engine.spec import ShardSpec

    dtype_align = {}
    for label, shape, expected_dt in (
        ("small", (8, 128, 64), torch.int32),
        ("large", (256, 4096, 4096), torch.int64),
    ):
        slots = [("weight", shape)]
        for kind, p in (("pp_none", None), ("empty_owned", torch.empty(4, 4, dtype=torch.bfloat16))):
            rec = de.McoreParamExport(
                megatron_name="fc.weight",
                param=p,
                spec=ShardSpec(full_shape=(4, 4), place=0, contributes=p is not None),
                probe=SimpleNamespace(megatron_to_hf=lambda buf, m: {"weight": buf}),
                module=None,
                slots=slots,
            )
            got_s, _, cnts, idx, vals = de.mcore_hf_delta_entry(
                rec, 0, torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.bfloat16), {}
            )
            dtype_align[f"{label}_{kind}"] = (
                got_s == slots
                and cnts.tolist() == [0]
                and idx.dtype == expected_dt
                and idx.numel() == 0
                and vals.numel() == 0
            )

    return {
        "ep_etp_ok": ep_etp_ok,
        "bias_ok": bias_ok,
        "multikey_ok": multikey_ok,
        "nongrouped_ok": nongrouped_ok,
        "guard_errors": guard_errors,
        "slot_mismatch_ok": slot_mismatch_ok,
        "dtype_align": dtype_align,
    }


# ---------------------------------------------------------------------------
# P3: Transposed fused experts & dual axis separation across PP stages
# ---------------------------------------------------------------------------
def run_p3(ch: dict[str, Any]) -> dict[str, Any]:
    from verl.checkpoint_engine.sharded_nixl_layout import expand_fused_moe_entry
    from verl.workers.engine.megatron.utils import delta_export as de

    get_hf_shard_fn = _load_megatron_get_per_tensor_param_hf_shard()
    prefix = "model.layers.0.mlp.experts."
    results: dict[str, Any] = {}

    for projection in ("gate_up_proj", "down_proj"):
        key = prefix + projection
        shape = (8, 6) if projection == "gate_up_proj" else (6, 4)
        for mode in ("native", "transposed", "no-header"):
            w = torch.arange(math.prod(shape), dtype=torch.bfloat16).view(shape)
            hf = w if mode == "native" else w.T.contiguous()
            hf_state = {key: torch.zeros(2, *hf.shape, dtype=torch.bfloat16)} if mode != "no-header" else {}
            bridge_extra = {"hf_pretrained": SimpleNamespace(state=hf_state)}

            base_cls = _install_megatron_stubs(pp_world=2, tp_world=1, ep_size=1, etp_size=1, edp_world=1)

            class TransposeMap(base_cls):
                is_expert = True
                is_grouped_export = True
                transpose_on_export = True
                hf_param = key
                pp_group = (1, 0)
                _tp_group = (1, 0)
                _etp_group = (1, 0)
                ep_group = (1, 0)

                def megatron_to_hf(self, buf, module):
                    return {key: buf}

            mod = SimpleNamespace(config=SimpleNamespace(num_moe_experts=2))
            owner_task = SimpleNamespace(
                mapping=TransposeMap(),
                param_weight=w.clone(),
                global_param_name=f"decoder.layers.0.mlp.experts.linear_fc.weight1",
                megatron_module=mod,
            )
            ph_task = SimpleNamespace(
                mapping=TransposeMap(),
                param_weight=None,
                global_param_name=f"decoder.layers.0.mlp.experts.linear_fc.weight0",
                megatron_module=mod,
            )

            # Build index on both PP stages with shared two-row all_gather_object
            built = []
            caches = [{}, {}]
            stage_tasks = [[owner_task, ph_task], [ph_task, owner_task]]

            # Compute local slot rows deterministically via sequential simulated gather
            def _run_stage(stage_idx: int, gather_rows: list):
                def _gather(dst, local):
                    gather_rows[stage_idx] = local
                    if all(x is not None for x in gather_rows):
                        dst[:] = gather_rows
                    else:
                        # On stage 0 first pass, simulate stage 1 having the mirrored row
                        dst[:] = [local, local[::-1]]

                saved = _patch_dist({"get_world_size": lambda group=None: 2, "all_gather_object": _gather})
                try:
                    bridge = SimpleNamespace(
                        get_conversion_tasks=lambda m, st=stage_tasks[stage_idx]: st,
                        **bridge_extra,
                    )
                    return de.build_export_index(bridge, None, caches[stage_idx])
                finally:
                    _restore_dist(saved)

            shared_rows: list = [None, None]
            idx0 = _run_stage(0, shared_rows)
            idx1 = _run_stage(1, shared_rows)
            rec_owner = idx0[0]
            rec_ph = idx1[0]

            # 1) Delta path MUST keep native HF checkpoint axes
            expected_idx = torch.arange(w.numel(), 2 * w.numel(), dtype=torch.int64)
            d_slots, _, d_cnts, d_idx, d_val = de.mcore_hf_delta_entry(
                rec_owner, 0, torch.arange(w.numel()), w.flatten(), caches[0]
            )
            delta_ok = (
                rec_owner.slots == rec_ph.slots == [(key, (2, *hf.shape))]
                and d_slots == [(key, (2, *hf.shape))]
                and d_cnts.tolist() == [w.numel()]
                and torch.equal(d_idx.long(), expected_idx)
                and torch.equal(d_val, hf.flatten())
            )

            # 2) Sharded HF export (via real MegatronEngine.get_per_tensor_param_hf_shard)
            # MUST expose canonical [out, in] Linear axes on both indexed and cached replay!
            cur_w = w.clone()
            fake_engine = SimpleNamespace(
                _delta_export_by_name={rec_owner.megatron_name: rec_owner},
                _delta_slot_cache=caches[0],
                get_per_tensor_param_shard=lambda: (
                    iter([(rec_owner.megatron_name, cur_w.flatten(), rec_owner.spec)]),
                    None,
                ),
            )
            fake_engine._hf_delta_entry = lambda n, s, p, li, lv: de.mcore_hf_delta_entry(
                fake_engine._delta_export_by_name[n], p, li, lv, fake_engine._delta_slot_cache
            )
            shard_ok = True
            for indexed in (True, False, False):
                gen, _ = get_hf_shard_fn(fake_engine, with_indices=indexed)
                (_name, s_slots, _dt, s_cnts, s_idx, s_val, _pg), = list(gen)
                if s_slots != [(key, (2, *shape))] or s_cnts.tolist() != [w.numel()]:
                    shard_ok = False
                if indexed and (s_idx is None or not torch.equal(s_idx.long(), expected_idx)):
                    shard_ok = False
                if not indexed and s_idx is not None:
                    shard_ok = False
                parts = expand_fused_moe_entry(key, s_slots[0][1], w.dtype)
                refs = cur_w.chunk(2) if projection == "gate_up_proj" else (cur_w,)
                for part, ref in zip(parts[len(refs) :], refs, strict=True):
                    off = part.src_elem_offset - cur_w.numel()
                    if not torch.equal(s_val[off : off + part.numel].view(part.shape), ref):
                        shard_ok = False
                cur_w.add_(1)

            # 3) Sparse delta after shard export still uses HF checkpoint axes!
            sp_slots, _, _, sp_idx, sp_val = de.mcore_hf_delta_entry(
                rec_owner, 0, torch.tensor([1], dtype=torch.int64), cur_w.flatten()[1:2], caches[0]
            )
            sparse_after_ok = (
                sp_slots == [(key, (2, *hf.shape))]
                and sp_idx.item() == w.numel() + (1 if mode == "native" else shape[0])
                and sp_val.item() == cur_w.flatten()[1].item()
            )

            # 4) PP placeholder stays lockstep with zero counts on sharded export too
            ph_engine = SimpleNamespace(
                _delta_export_by_name={rec_ph.megatron_name: rec_ph},
                _delta_slot_cache=caches[1],
                get_per_tensor_param_shard=lambda: (
                    iter([(rec_ph.megatron_name, torch.empty(0, dtype=torch.bfloat16), rec_ph.spec)]),
                    None,
                ),
            )
            ph_engine._hf_delta_entry = lambda n, s, p, li, lv: de.mcore_hf_delta_entry(
                ph_engine._delta_export_by_name[n], p, li, lv, ph_engine._delta_slot_cache
            )
            ph_gen, _ = get_hf_shard_fn(ph_engine, with_indices=True)
            (_pn, p_slots, _pdt, p_cnts, p_idx, p_val, _ppg), = list(ph_gen)
            ph_ok = p_slots == [(key, (2, *shape))] and p_cnts.tolist() == [0] and p_idx.numel() == 0 and p_val.numel() == 0

            results[f"{projection}_{mode}"] = {
                "delta_ok": bool(delta_ok),
                "shard_ok": bool(shard_ok),
                "sparse_after_ok": bool(sparse_after_ok),
                "ph_ok": bool(ph_ok),
            }
    return results


# ---------------------------------------------------------------------------
# P4: Coalesce ETP > 1 RowParallel expert shards in sharded HF export
# ---------------------------------------------------------------------------
def run_p4(ch: dict[str, Any]) -> dict[str, Any]:
    from verl.workers.engine.megatron.utils import delta_export as de

    get_hf_shard_fn = _load_megatron_get_per_tensor_param_hf_shard()
    prefix = "model.layers.0.mlp.experts."
    results: dict[str, Any] = {}

    for grouped in (False, True):
        R, C = 6, 8
        w0 = torch.arange(R * C, dtype=torch.bfloat16).view(R, C)
        w1 = (torch.arange(R * C, dtype=torch.bfloat16) + 100).view(R, C)
        shards0 = torch.stack(w0.chunk(2, dim=1))
        shards1 = torch.stack(w1.chunk(2, dim=1))
        key0 = prefix + ("down_proj" if grouped else "2.down_proj.weight")
        key1 = prefix + ("down_proj" if grouped else "3.down_proj.weight")
        expected_slot0 = (key0, (4, R, C) if grouped else (R, C))
        expected_slot1 = (key1, (4, R, C) if grouped else (R, C))

        owners_by_param: dict[int, list[int]] = {2: [], 3: []}
        all_ok = True
        delta_collective_called = False
        shard_collective_called = 0

        for etp_rank in (0, 1):
            base_cls = _install_megatron_stubs(
                pp_world=1,
                tp_world=1,
                ep_size=1,
                etp_size=2,
                etp_rank=etp_rank,
                edp_world=1,
                etp_group="etp_grp",
                etp_ep_group="etp_ep_grp",
            )

            class RowParallelMapping(base_cls):
                is_expert = True
                is_grouped_export = grouped
                transpose_on_export = False

                def __init__(self, key):
                    self.key = key
                    self.tp_size = 2
                    self.tp_rank = etp_rank
                    self._etp_group = "etp_grp"
                    self._tp_group = (1, 0)
                    self.ep_group = (1, 0)
                    self.pp_group = (1, 0)

                def gather_from_tp_ranks(self, buf):
                    nan = torch.full_like(buf, float("nan"))
                    return [nan, buf] if etp_rank else [buf, nan]

                def megatron_to_hf(self, buf, module):
                    return {self.key: torch.cat(self.gather_from_tp_ranks(buf), dim=1)}

            mod = SimpleNamespace(config=SimpleNamespace(num_moe_experts=4))
            p0 = shards0[etp_rank].clone()
            p0.partition_dim = 1
            p1 = shards1[etp_rank].clone()
            p1.partition_dim = 1
            t0 = SimpleNamespace(
                mapping=RowParallelMapping(key0),
                param_weight=p0,
                global_param_name="decoder.layers.0.mlp.experts.linear_fc2.weight2",
                megatron_module=mod,
            )
            t1 = SimpleNamespace(
                mapping=RowParallelMapping(key1),
                param_weight=p1,
                global_param_name="decoder.layers.0.mlp.experts.linear_fc2.weight3",
                megatron_module=mod,
            )
            sc: dict = {}

            def _gather_obj(dst, local):
                dst[:] = [local, local]

            saved = _patch_dist(
                {
                    "get_world_size": lambda group=None: 1 if group == "tp" else 2,
                    "all_gather_object": _gather_obj,
                }
            )
            try:
                bridge = SimpleNamespace(get_conversion_tasks=lambda m: [t0, t1])
                recs = de.build_export_index(bridge, None, sc)
            finally:
                _restore_dist(saved)

            # Verify mcore_hf_delta_entry stays collective-free!
            def _forbid_gather(dst, local, group=None):
                nonlocal delta_collective_called
                delta_collective_called = True
                raise RuntimeError("delta export must not call all_gather_into_tensor")

            saved = _patch_dist({"all_gather_into_tensor": _forbid_gather})
            try:
                de.mcore_hf_delta_entry(recs[0], 0, torch.arange(p0.numel()), p0.flatten(), sc)
            finally:
                _restore_dist(saved)

            for rec, shards, w_full, exp_slot, key, expert_id in (
                (recs[0], shards0, w0, expected_slot0, key0, 2),
                (recs[1], shards1, w1, expected_slot1, key1, 3),
            ):
                def _gather_tensor(dst, local, group=None, _shards=shards):
                    nonlocal shard_collective_called
                    if group != "etp_grp":
                        raise RuntimeError(f"unexpected group: {group}")
                    shard_collective_called += 1
                    dst.copy_(_shards)

                engine = SimpleNamespace(
                    _delta_export_by_name={rec.megatron_name: rec},
                    _delta_slot_cache=sc,
                    get_per_tensor_param_shard=lambda _r=rec, _s=shards[etp_rank]: (
                        iter([(_r.megatron_name, _s.flatten(), _r.spec)]),
                        None,
                    ),
                )
                engine._hf_delta_entry = lambda n, s, p, li, lv, _e=engine: de.mcore_hf_delta_entry(
                    _e._delta_export_by_name[n], p, li, lv, _e._delta_slot_cache
                )
                saved = _patch_dist({"all_gather_into_tensor": _gather_tensor})
                try:
                    for indexed in (True, False):
                        gen, _ = get_hf_shard_fn(engine, with_indices=indexed)
                        (_n, got_slots, _dt, cnts, idx, vals, _pg), = list(gen)
                        if got_slots != [exp_slot]:
                            all_ok = False
                        if cnts.tolist() == [w_full.numel()]:
                            if indexed:
                                owners_by_param[expert_id].append(etp_rank)
                            start = expert_id * w_full.numel() if grouped else 0
                            if not torch.equal(vals, w_full.flatten()):
                                all_ok = False
                            if indexed and idx.tolist() != list(range(start, start + w_full.numel())):
                                all_ok = False
                            if not indexed and idx is not None:
                                all_ok = False
                        elif cnts.tolist() == [0]:
                            if vals.numel() != 0:
                                all_ok = False
                            if indexed and idx.numel() != 0:
                                all_ok = False
                            if not indexed and idx is not None:
                                all_ok = False
                        else:
                            all_ok = False
                finally:
                    _restore_dist(saved)

        # Round-robin: each param owned by exactly 1 ETP rank, and the 2 params use different owners!
        rr_ok = (
            len(owners_by_param[2]) == 1
            and len(owners_by_param[3]) == 1
            and owners_by_param[2][0] != owners_by_param[3][0]
        )
        results["grouped" if grouped else "non_grouped"] = {
            "all_ok": bool(all_ok),
            "rr_ok": bool(rr_ok),
            "delta_collective_called": bool(delta_collective_called),
            "shard_collective_called": int(shard_collective_called),
        }
    return results


# ---------------------------------------------------------------------------
# P5: sharded_nixl grouped-export 3D MoE layout expansion & EP filtering
# ---------------------------------------------------------------------------
def run_p5(ch: dict[str, Any]) -> dict[str, Any]:
    from verl.checkpoint_engine.sharded_nixl_layout import owned_name_filter
    from verl.workers.rollout.base import RolloutLayout

    mod = _load_sharded_nixl_engine_mod()
    cls = mod.ShardedNixlCheckpointEngine
    BF16 = torch.bfloat16
    prefix = "model.language_model.layers.0.mlp.experts."
    gate_up = torch.arange(192, dtype=BF16).view(4, 12, 4)
    down = -torch.arange(96, dtype=BF16).view(4, 4, 6)
    gate_idx = torch.arange(gate_up.numel(), dtype=torch.int32).view(4, 2, 2, -1)
    down_idx = torch.arange(down.numel(), dtype=torch.int32).view(4, -1)

    def _rec(src, key, weight, idx):
        idx = idx.flatten()
        return src, [(prefix + key, tuple(weight.shape))], "bfloat16", torch.tensor([idx.numel()]), idx, weight.flatten()[idx], None

    records = []
    for rank in range(4):
        ep, etp = divmod(rank, 2)
        rows = []
        for local in range(2):
            e = ep * 2 + local
            owner = etp == local
            rows.append(_rec(f"fc1.weight{e}", "gate_up_proj", gate_up, gate_idx[e, :, etp]))
            rows.append(_rec(f"fc2.weight{e}", "down_proj", down, down_idx[e] if owner else down_idx[e, :0]))
        records.append(rows)

    gather_calls = 0
    saved_objs = []

    # Probe each rank's local metadata via a capture pass (raising sentinel only after saving local),
    # then run cleanly with all 4 ranks' real metadata!
    class _Capture(Exception):
        pass

    def _cap(out, local):
        saved_objs.append(local)
        raise _Capture()

    saved = _patch_dist({"is_initialized": lambda: True, "get_world_size": lambda: 4, "all_gather_object": _cap})
    try:
        for rows in records:
            ce = cls(bucket_size=512, device="cpu", rollout_dtype=BF16)
            engine = SimpleNamespace(get_per_tensor_param_hf_shard=lambda with_indices, r=rows: (iter(r), None))
            try:
                ce._build_hf_layout(engine)
            except _Capture:
                pass
    finally:
        _restore_dist(saved)

    def _real_gather(out, local):
        nonlocal gather_calls
        gather_calls += 1
        out[:] = saved_objs

    layouts, writes = [], []
    ces = []
    saved = _patch_dist({"is_initialized": lambda: True, "get_world_size": lambda: 4, "all_gather_object": _real_gather})
    try:
        for rows in records:
            ce = cls(bucket_size=512, device="cpu", rollout_dtype=BF16)
            engine = SimpleNamespace(get_per_tensor_param_hf_shard=lambda with_indices, r=rows: (iter(r), None))
            layouts.append(ce._build_hf_layout(engine))
            ces.append(ce)
            for src, _, _, _, _, values, _ in rows:
                raw = values.view(torch.uint8).numpy().tobytes()
                for s in ce._plan_cache[src][1]:
                    writes.append((s, raw[s.src_offset : s.src_offset + s.length]))
    finally:
        _restore_dist(saved)

    digests_unique = len({lay.digest for lay in layouts})
    layout = layouts[0]
    ep_ok = True
    for ep, experts in enumerate(([0, 1], [2, 3])):
        owns = owned_name_filter(RolloutLayout(ep_size=2, ep_rank=ep, local_experts={0: experts}))
        recv = [bytearray(layout.bucket_size) for _ in range(layout.num_buckets)]
        for s, data in writes:
            if owns(s.name):
                recv[s.bucket_id][s.dst_offset : s.dst_offset + s.length] = data
        for e in range(4):
            for proj, ref in zip(("gate", "up", "down"), (*gate_up[e].chunk(2), down[e]), strict=True):
                name = f"{prefix}{e}.{proj}_proj.weight"
                if owns(name) != (e in experts):
                    ep_ok = False
                if owns(name) and not torch.equal(_reassemble_from_layout(layout, recv, name), ref):
                    ep_ok = False

    # Verify non-grouped 2D HF exports trigger ZERO all_gather_object calls!
    ng_gather_calls = 0

    def _ng_gather(out, local):
        nonlocal ng_gather_calls
        ng_gather_calls += 1
        out[:] = [local] * 4

    ng_rows = [("w0", [("model.layers.0.mlp.experts.0.down_proj.weight", (4, 6))], "bfloat16", torch.tensor([24]), torch.arange(24, dtype=torch.int32), torch.zeros(24, dtype=BF16), None)]
    saved = _patch_dist({"is_initialized": lambda: True, "get_world_size": lambda: 4, "all_gather_object": _ng_gather})
    try:
        ce_ng = cls(bucket_size=512, device="cpu", rollout_dtype=BF16)
        ce_ng._build_hf_layout(SimpleNamespace(get_per_tensor_param_hf_shard=lambda with_indices: (iter(ng_rows), None)))
    finally:
        _restore_dist(saved)

    # Verify send_weights validates RAW slot keys (raises RuntimeError on drift)
    ce0 = ces[0]
    ce0._layout = layout
    ce0.bufs = [torch.zeros(512, dtype=torch.uint8) for _ in range(ce0.num_buffers)]
    ce0.buf_descs = [(b.data_ptr(), 512, 0) for b in ce0.bufs]
    ce0.rank, ce0.role, ce0.num_trainers = 0, "trainer", 1
    peer = mod._Peer(None, "gen", 0, owns=lambda _: True)
    ce0.peer_order, ce0.peers = ["gen"], {"gen": peer}
    ce0._read = lambda *args: asyncio.sleep(0, result={"sync": 0, "layout_digest": None})
    ce0._wait_notif = lambda *args: asyncio.sleep(0)
    ce0.agent = SimpleNamespace(send_message=lambda *a: None, send_notif=lambda *a: None, close=lambda: None)
    # Build drift row changing raw key shape
    bad_rows = [
        (src, [(slots[0][0], (8, *slots[0][1][1:]))], dt, cnt, idx, val, grp)
        for src, slots, dt, cnt, idx, val, grp in records[0]
    ]
    raw_drift_rejected = False
    try:
        asyncio.run(
            ce0.send_weights(SimpleNamespace(get_per_tensor_param_hf_shard=lambda with_indices: (iter(bad_rows), None)))
        )
    except RuntimeError as exc:
        raw_drift_rejected = "changed between syncs" in str(exc)

    return {
        "gather_calls_per_rank": gather_calls / 4,
        "ng_gather_calls": ng_gather_calls,
        "digests_unique": digests_unique,
        "num_entries": len(layout.entry_by_name),
        "ep_ok": bool(ep_ok),
        "raw_drift_rejected": bool(raw_drift_rejected),
    }


# ---------------------------------------------------------------------------
# P6: Empty ETP rank sends completed bucket SNX before next global row
# ---------------------------------------------------------------------------
def run_p6(ch: dict[str, Any]) -> dict[str, Any]:
    from verl.workers.rollout.base import RolloutLayout

    mod = _load_sharded_nixl_engine_mod()
    BF16 = torch.bfloat16
    results: dict[str, Any] = {}

    for rank_local in (False, True):
        ce = mod.ShardedNixlCheckpointEngine(bucket_size=1024, device="cpu", rollout_dtype=BF16)
        ce.bufs = [torch.zeros(1024, dtype=torch.uint8) for _ in range(ce.num_buffers)]
        ce.buf_descs = [(b.data_ptr(), 1024, 0) for b in ce.bufs]
        ce.rank, ce.role, ce.num_trainers = 1, "trainer", 2
        peer = mod._Peer(None, "gen", 0, owns=lambda _: True)
        if rank_local:
            peer.layout = RolloutLayout(tp_size=1, slices={})
            peer.shapes_key = "local"
        ce.peer_order, ce.peers = ["gen"], {"gen": peer}
        sent: list[int] = []
        mid_progress_ok = True

        async def _hello(*args):
            return {"sync": 0, "layout_digest": None}

        async def _ack(p, kind, sync, bucket, timeout):
            assert bucket in sent, f"waited for ACK({bucket}) before SNX was sent (sent={sent})"

        ce._read, ce._wait_notif = _hello, _ack
        ce.agent = SimpleNamespace(
            send_message=lambda *a: None,
            send_notif=lambda p, msg: sent.append(mod._SNX_HDR.unpack_from(msg, 3)[1]),
            close=lambda: None,
        )

        def _export(with_indices):
            nonlocal mid_progress_ok
            for i in range(2):
                if i and not with_indices:
                    if sent != [0, 1, 2]:
                        mid_progress_ok = False
                name = f"model.layers.0.mlp.experts.{i}.down_proj.weight"
                idx = torch.empty(0, dtype=torch.int32) if with_indices else None
                yield name, [(name, (32, 64))], "bfloat16", torch.tensor([0]), idx, torch.empty(0, dtype=BF16), None

        eng = SimpleNamespace(get_per_tensor_param_hf_shard=lambda with_indices: (_export(with_indices), None))
        asyncio.run(ce.send_weights(eng))
        results["rank_local" if rank_local else "named"] = {
            "mid_progress_ok": bool(mid_progress_ok),
            "sent": sent,
        }
    return results


# ---------------------------------------------------------------------------
# P7: Large (>= 2**31) identity dtype + mixed-width delta flush + unaligned decode
# ---------------------------------------------------------------------------
def run_p7(ch: dict[str, Any]) -> dict[str, Any]:
    from verl.checkpoint_engine.delta_checkpoint_engine import (
        DeltaShardedCheckpointEngine,
        _bucket_sliced,
        _FlushBucket,
    )
    from verl.workers.engine.spec import ShardSpec
    from verl.workers.engine.utils import _hf_entry_identity
    from verl.workers.rollout.sglang.utils.delta_loader import _decode_one

    # 7a. _hf_entry_identity preserves int64 on both non-empty and empty ranks
    big_spec = ShardSpec(full_shape=(256, 4096, 4096))
    id_ok = True
    for local in ([], [10]):
        idx = torch.tensor(local, dtype=torch.int64)
        *_, pos, _ = _hf_entry_identity("w", big_spec, 255 * 4096**2, idx, torch.ones(len(local)))
        if pos.dtype != torch.int64 or pos.tolist() != ([4_278_190_090] if local else []):
            id_ok = False
    small_spec = ShardSpec(full_shape=(8, 16))
    *_, spos, _ = _hf_entry_identity("w", small_spec, 0, torch.tensor([3], dtype=torch.int64), torch.ones(1))
    id_small_int32 = spos.dtype == torch.int32 and spos.tolist() == [3]

    # 7b. Mixed-width [4, 8, 4] flush round-trip
    engine = object.__new__(DeltaShardedCheckpointEngine)
    engine.encoding = "indices"
    bucket = _FlushBucket(1024, engine._assemble_flush, None)
    o0 = int(ch["p7_o0"])
    o1 = 4_278_190_090 + int(ch["p7_o1_delta"])
    o2 = int(ch["p7_o2"])
    offsets = [o0, o1, o2]
    for i, (shape, offset) in enumerate(zip([(4,), (256, 4096, 4096), (2,)], offsets, strict=True)):
        _bucket_sliced(
            bucket, str(i), "bfloat16", shape, torch.tensor([offset]), torch.tensor([i + 1], dtype=torch.bfloat16)
        )
    bucket_nbytes = int(bucket.nbytes)
    bucket.seal()
    flush = bucket.pending
    pos_widths = [p.pos_width for p in flush.params]
    wire_bytes = int(flush.wire_bytes)

    # Decode small entry 0 and entry 2 through real _decode_one
    dec0 = _decode_one("indices", flush.positions_cpu, flush.values_gpu, vars(flush.params[0]))
    dec2 = _decode_one("indices", flush.positions_cpu, flush.values_gpu, vars(flush.params[2]))
    dec0_ok = bool(torch.isnan(dec0).sum().item() == 3 and dec0[o0].item() == 1.0)
    dec2_ok = bool(torch.isnan(dec2).sum().item() == 1 and dec2[o2].item() == 3.0)

    # Verify exact 8-byte little-endian value encoded at unaligned offset [4:12]
    raw_u8 = flush.positions_cpu[flush.params[1].pos_start : flush.params[1].pos_end]
    encoded_o1 = int.from_bytes(bytes(raw_u8.tolist()), "little", signed=True)

    # 7c. Direct unaligned pos_width=8 decode via _decode_one (storage_offset=4)
    unaligned_pos = torch.cat(
        [
            torch.tensor([1], dtype=torch.int32).view(torch.uint8),
            torch.tensor([7], dtype=torch.int64).view(torch.uint8),
        ]
    )
    unaligned_vals = torch.tensor([42.0], dtype=torch.bfloat16)
    dec_u = _decode_one(
        "indices",
        unaligned_pos,
        unaligned_vals,
        {"shape": [16], "dtype": "bfloat16", "pos_start": 4, "pos_end": 12, "pos_width": 8, "val_start": 0, "val_end": 1},
    )
    unaligned_ok = bool(torch.isnan(dec_u).sum().item() == 15 and dec_u[7].item() == 42.0)

    # 7d. Unsupported pos_width rejected
    bad_widths_rejected = True
    for bad_w in (2, 3, 16):
        try:
            _decode_one(
                "indices",
                unaligned_pos,
                unaligned_vals,
                {"shape": [16], "dtype": "bfloat16", "pos_start": 0, "pos_end": bad_w, "pos_width": bad_w, "val_start": 0, "val_end": 1},
            )
            bad_widths_rejected = False
        except ValueError:
            pass

    return {
        "id_ok": bool(id_ok),
        "id_small_int32": bool(id_small_int32),
        "bucket_nbytes": bucket_nbytes,
        "wire_bytes": wire_bytes,
        "pos_widths": pos_widths,
        "encoded_o1_exact": encoded_o1 == o1,
        "dec0_ok": dec0_ok,
        "dec2_ok": dec2_ok,
        "unaligned_ok": unaligned_ok,
        "bad_widths_rejected": bad_widths_rejected,
    }


# ---------------------------------------------------------------------------
# P8: vllm_sparse_nccl oversized (>= 2**31) expert seed, delta, and errors
# ---------------------------------------------------------------------------
def run_p8(ch: dict[str, Any]) -> dict[str, Any]:
    _install_fake_vllm_weight_transfer()
    from verl.checkpoint_engine import CheckpointEngineRegistry

    def _make_ce(hf_cfg):
        ce = CheckpointEngineRegistry.new("vllm_sparse_nccl", bucket_size=1 << 40, is_master=True)
        ce._client = SimpleNamespace(start_weight_update=lambda: None, finish_weight_update=lambda: None)
        ce.skip_seed = False
        ce.rollout_dtype = torch.bfloat16
        return ce

    def _ref_map(projection: str, transpose: bool, shape: tuple[int, ...], flat_idx: int) -> tuple[str, tuple[int, ...], int]:
        E, d1, d2 = shape
        plane = d1 * d2
        e, off = divmod(flat_idx, plane)
        if transpose:
            # HF checkpoint (d1, d2) -> canonical (d2, d1)
            r, c = divmod(off, d2)
            canon_off = c * d1 + r
            out_dim, in_dim = d2, d1
        else:
            canon_off = off
            out_dim, in_dim = d1, d2
        if projection == "down_proj":
            return f"model.layers.0.mlp.experts.{e}.down_proj.weight", (out_dim, in_dim), canon_off
        half = (out_dim // 2) * in_dim
        if canon_off < half:
            return f"model.layers.0.mlp.experts.{e}.gate_proj.weight", (out_dim // 2, in_dim), canon_off
        return f"model.layers.0.mlp.experts.{e}.up_proj.weight", (out_dim // 2, in_dim), canon_off - half

    delta_results: dict[str, Any] = {}
    seed_results: dict[str, Any] = {}

    cases = [
        ("gate_up_proj", False, (256, 4096, 4096), 4096),
        ("gate_up_proj", True, (256, 4096, 8192), 4096),
        ("down_proj", False, (256, 4096, 4096), 4096),
        ("down_proj", True, (256, 2048, 4096), 4096),
    ]
    for projection, transpose, shape, hidden in cases:
        tag = f"{projection}_{'T' if transpose else 'N'}"
        name = f"model.layers.0.mlp.experts.{projection}"
        hf_cfg = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden))
        ce = _make_ce(hf_cfg)

        # Build shuffled real int64 indices across expert 0, expert 127, and expert 255 (>= 2**32 - 1)
        plane = shape[1] * shape[2]
        raw_indices = [
            255 * plane + plane - 1,
            127 * plane + shape[2] + 3,
            255 * plane + 10,
            127 * plane + 2 * shape[2] + 1,
            17,
            255 * plane + plane // 2 + 5,
        ]
        idx = torch.tensor(raw_indices, dtype=torch.int64)
        vals = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=torch.bfloat16)
        row = ([(name, shape)], "bfloat16", torch.tensor([idx.numel()]), idx, vals, None)

        # 8a. Seed path using zero-RAM meta tensor (no monkeypatching of private constants!)
        meta_tensor = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        seed_patches = []
        actor = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=hf_cfg),
            get_per_tensor_param=lambda **kw: (iter([(name, meta_tensor)]), None),
            prime_delta_snapshots=lambda: None,
            get_per_tensor_param_delta_shard=lambda: (iter([row]), None),
        )
        ce._send_sparse_weights(actor, SimpleNamespace(send_weight_chunk=lambda ps: seed_patches.extend(ps)))
        expected_part_count = 512 if projection == "gate_up_proj" else 256
        expected_part_shape = (
            ((shape[2] if transpose else shape[1]) // 2, hidden)
            if projection == "gate_up_proj"
            else (hidden, shape[1] if transpose else shape[2])
        )
        seed_names = {p.name for p in seed_patches}
        seed_total_elems = sum(int(p.indices.numel()) for p in seed_patches)
        seed_results[tag] = {
            "count_ok": len(seed_names) == expected_part_count,
            "all_int32": all(p.indices.dtype == torch.int32 for p in seed_patches),
            "shape_ok": all(tuple(p.full_shape) == expected_part_shape for p in seed_patches),
            "total_elems_ok": seed_total_elems == math.prod(shape),
            "no_fused_name": name not in seed_names,
        }

        # 8b. Steady delta path with real int64 indices & exact value/position verification
        delta_patches = []
        ce._send_sparse_weights(actor, SimpleNamespace(send_weight_chunk=lambda ps: delta_patches.extend(ps)))
        got_map: dict[tuple[str, int], tuple[tuple[int, ...], float]] = {}
        all_int32 = True
        for p in delta_patches:
            if p.indices.dtype != torch.int32:
                all_int32 = False
            for pos, val in zip(p.indices.tolist(), p.values.tolist(), strict=True):
                got_map[(p.name, pos)] = (tuple(p.full_shape), float(val))
        exp_map = {}
        for flat_i, v in zip(raw_indices, vals.tolist(), strict=True):
            en, es, epos = _ref_map(projection, transpose, shape, flat_i)
            exp_map[(en, epos)] = (es, float(v))
        delta_results[tag] = {
            "all_int32": all_int32,
            "exact_map": got_map == exp_map,
        }

    # 8c. Unsupported oversized layouts must raise ValueError explicitly
    errors = {}
    bad_cases = [
        ("embed_2d", "embed.weight", (2**20, 4096), SimpleNamespace(hidden_size=4096)),
        ("gpt_oss", "model.layers.0.mlp.experts.gate_up_proj", (256, 4096, 4096), SimpleNamespace(model_type="gpt_oss", hidden_size=4096)),
        ("missing_hidden", "model.layers.0.mlp.experts.gate_up_proj", (256, 4096, 4096), SimpleNamespace(hidden_size=1234)),
        ("single_expert_too_big", "model.layers.0.mlp.experts.down_proj", (2, 65536, 65536), SimpleNamespace(hidden_size=65536)),
    ]
    for btag, bname, bshape, bhf in bad_cases:
        ce_b = _make_ce(bhf)
        mt = torch.empty(bshape, dtype=torch.bfloat16, device="meta")
        actor_b = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=bhf),
            get_per_tensor_param=lambda **kw: (iter([(bname, mt)]), None),
            prime_delta_snapshots=lambda: None,
            get_per_tensor_param_delta_shard=lambda: (iter([]), None),
        )
        try:
            ce_b._send_sparse_weights(actor_b, SimpleNamespace(send_weight_chunk=lambda ps: None))
            errors[btag] = "NO_ERROR"
        except ValueError:
            errors[btag] = "ValueError"
        except Exception as exc:
            errors[btag] = type(exc).__name__

    # 8d. Normal < 2**31 regression (seed + delta without splitting)
    sm_name = "model.layers.0.mlp.experts.down_proj"
    sm_shape = (2, 4, 6)
    sm_t = torch.arange(48, dtype=torch.bfloat16).reshape(sm_shape)
    ce_sm = _make_ce(SimpleNamespace(hidden_size=6))
    sm_idx = torch.tensor([1, 25, 47], dtype=torch.int64)
    sm_val = sm_t.flatten()[sm_idx] + 50
    sm_row = ([(sm_name, sm_shape)], "bfloat16", torch.tensor([3]), sm_idx, sm_val, None)
    actor_sm = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(hidden_size=6)),
        get_per_tensor_param=lambda **kw: (iter([(sm_name, sm_t)]), None),
        prime_delta_snapshots=lambda: None,
        get_per_tensor_param_delta_shard=lambda: (iter([sm_row]), None),
    )
    sm_seed, sm_delta = [], []
    ce_sm._send_sparse_weights(actor_sm, SimpleNamespace(send_weight_chunk=lambda ps: sm_seed.extend(ps)))
    ce_sm._send_sparse_weights(actor_sm, SimpleNamespace(send_weight_chunk=lambda ps: sm_delta.extend(ps)))
    small_ok = (
        len(sm_seed) == 1
        and sm_seed[0].name == sm_name
        and len(sm_delta) == 1
        and sm_delta[0].name == sm_name
        and sm_delta[0].indices.dtype == torch.int32
        and torch.equal(sm_delta[0].values, sm_val)
    )

    return {
        "seed": seed_results,
        "delta": delta_results,
        "errors": errors,
        "small_ok": bool(small_ok),
    }


SCENARIOS = {
    "p1_etp_standalone_routing": run_p1,
    "p2_grouped_export_delta_and_replay": run_p2,
    "p3_transposed_fused_experts_and_shard_axes": run_p3,
    "p4_etp_rowparallel_shard_coalescing": run_p4,
    "p5_sharded_nixl_grouped_layout_and_ep": run_p5,
    "p6_sharded_nixl_empty_etp_bucket_progress": run_p6,
    "p7_large_indices_identity_and_delta_wire": run_p7,
    "p8_vllm_sparse_nccl_oversized_experts": run_p8,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    challenge = payload

    import time

    torch.manual_seed(int(challenge["seed_int"]))
    scenarios_out: dict[str, Any] = {}
    errors_out: dict[str, str] = {}
    timings_out: dict[str, float] = {}

    for name, fn in SCENARIOS.items():
        t0 = time.monotonic()
        try:
            scenarios_out[name] = fn(challenge)
        except Exception:
            errors_out[name] = traceback.format_exc()
        timings_out[name] = round(time.monotonic() - t0, 4)

    out = {
        "run_nonce": run_nonce,
        "scenarios": scenarios_out,
        "errors": errors_out,
        "timings": timings_out,
    }
    args.output.write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
