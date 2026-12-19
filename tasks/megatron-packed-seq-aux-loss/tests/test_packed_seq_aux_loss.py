"""Run the production packing and Megatron layer forward/backward paths."""

import argparse
import datetime
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.context_parallel import get_batches_on_this_cp_rank
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.gpt.gpt_layer_specs import get_mlp_module_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_utils import (
    clear_aux_losses_tracker,
    get_default_pg_collection,
    get_moe_layer_wise_logging_tracker,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules

from fixtures import CASES, EXPERTS, HIDDEN_SIZE, LEARNING_RATE, TOPK, fixture


def make_layer(tp, cp, groups, cp_layout):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=4,
        tensor_model_parallel_size=tp,
        context_parallel_size=cp,
        linear_cp_layout=cp_layout,
        sequence_parallel=tp > 1,
        num_moe_experts=EXPERTS,
        moe_ffn_hidden_size=32,
        moe_router_topk=TOPK,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_token_dispatcher_type="alltoall",
        moe_aux_loss_coeff=1.0,
        moe_router_dtype="fp64",
        use_cpu_initialization=True,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bias_dropout_fusion=False,
    )
    submodules = TransformerLayerSubmodules(
        mlp=get_mlp_module_spec(use_te=False, num_experts=EXPERTS, moe_grouped_gemm=False),
        mlp_bda=get_bias_dropout_add,
    )
    # Identity attention and layer norms isolate the training MoE path while
    # the production TransformerLayer still passes packing metadata to it.
    return TransformerLayer(config, submodules, pg_collection=groups).cuda()


def token_layout(case, lengths, physical_lengths, tp, groups, device, cp_layout):
    logical_ends = [0]
    physical_ends = [0]
    chunks = []
    for length, physical in zip(lengths, physical_lengths, strict=True):
        start = logical_ends[-1]
        logical_ends.append(start + length)
        physical_ends.append(physical_ends[-1] + physical)
        valid_ids = torch.arange(start + 1, start + length + 1, device=device)
        chunks.append(torch.nn.functional.pad(valid_ids, (0, physical - length)))
    if case in ("unpacked", "unpacked-masked"):
        return torch.stack(chunks, dim=1), None

    logical = torch.tensor(logical_ends, dtype=torch.int32, device=device)
    physical = torch.tensor(physical_ends, dtype=torch.int32, device=device)
    ids = torch.cat(chunks).view(1, -1)
    if case == "fixed-documents":
        # Attention can split documents inside each fixed-width training sample.
        logical = torch.tensor([0, 2, 4, 5, 8, 12], dtype=torch.int32, device=device)
    if case in ("fixed", "fixed-documents"):
        return ids.T, PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=logical,
            cu_seqlens_kv=logical,
            tokens_per_sample=physical_lengths[0],
        )

    max_length = max(physical_lengths)
    width = None
    if case == "fixed-masked":
        # The mask excludes positions inside the original attention spans.
        # The CP sharder may independently insert more padding per document.
        width = physical_lengths[0]
        boundaries = [0, 3, 8, 10, 16, 17, 21, 24]
        assert boundaries[-1] == ids.numel()
        max_length = max(end - start for start, end in zip(boundaries, boundaries[1:]))
        logical = torch.tensor(boundaries, dtype=torch.int32, device=device)
        physical = logical
    elif case == "fixed-padded":
        # Two documents per original sample. Only the final document of
        # each sample has trailing padding before CP alignment.
        width = physical_lengths[0]
        first_docs = (2, 4, 1)

        def document_ends(ends):
            boundaries = [0]
            for start, end, first in zip(ends[:-1], ends[1:], first_docs, strict=True):
                boundaries.extend((start + first, end))
            return boundaries

        boundaries = document_ends(physical_ends)
        max_length = max(end - start for start, end in zip(boundaries, boundaries[1:]))
        logical = torch.tensor(document_ends(logical_ends), dtype=torch.int32, device=device)
        physical = torch.tensor(boundaries, dtype=torch.int32, device=device)

    batch = get_batches_on_this_cp_rank(
        {
            "tokens": ids,
            "labels": None,
            "loss_mask": (ids > 0).long(),
            "position_ids": torch.cat(
                [torch.arange(size, device=device) for size in physical_lengths]
            ).view(1, -1),
            "attention_mask": None,
            "cu_seqlens": logical.unsqueeze(0),
            "cu_seqlens_padded": physical.unsqueeze(0) if physical_lengths != lengths else None,
            "max_seqlen": torch.tensor([max_length], dtype=torch.int32, device=device),
            "local_cp_size": None,
            "hybrid_cp_group": None,
        },
        tokens_per_sample=width,
        boundary_layout=cp_layout,
        is_hybrid_cp=False,
        cp_group=groups.cp,
        use_per_sequence_balancing=True,
        sequence_parallel=tp > 1,
        tp_group=groups.tp,
        tp_cp_group=groups.tp_cp,
    )
    local_ids = batch.get_batch()["tokens"].reshape(-1, 1)
    if tp > 1:
        local_ids = local_ids.chunk(tp)[groups.tp.rank()]
    return local_ids, batch.get_packed_seq_params()


def run_case(case, layer, tp, groups, device, report_dir, cp_layout):
    lengths, physical_lengths, hidden, weight = fixture(case)
    hidden, weight = hidden.to(device), weight.to(device)
    ids, packed = token_layout(case, lengths, physical_lengths, tp, groups, device, cp_layout)
    valid = ids > 0

    # Padding is intentionally nonzero to exercise the actual padding mask.
    inputs = torch.full((*ids.shape, HIDDEN_SIZE), 0.25, device=device)
    inputs[valid] = hidden[ids[valid] - 1]
    inputs.requires_grad_()
    router_weight = layer.mlp.router.weight
    with torch.no_grad():
        router_weight.copy_(weight)
    layer.zero_grad(set_to_none=True)
    clear_aux_losses_tracker()
    output, _ = layer(inputs, attention_mask=None, padding_mask=(~valid).T, packed_seq_params=packed)
    output.backward(torch.zeros_like(output))
    actual_loss = get_moe_layer_wise_logging_tracker()["seq_load_balancing_loss"]["values"][0].item()
    local_router_grad = router_weight.grad.tolist()
    dist.all_reduce(router_weight.grad, group=groups.tp_cp)
    torch.optim.SGD([router_weight], lr=LEARNING_RATE).step()
    report = {
        "ids": ids.tolist(),
        "output_shape": list(output.shape),
        "output_finite": bool(torch.isfinite(output).all()),
        "loss": actual_loss,
        "input_grad": inputs.grad.tolist(),
        "router_grad": local_router_grad,
        "updated_router": router_weight.detach().tolist(),
    }
    (report_dir / f"{case}-{dist.get_rank()}.json").write_text(json.dumps(report, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--cp", type=int, required=True)
    parser.add_argument("--cp-layout", choices=("zigzag", "contiguous"), default="zigzag")
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("cases", nargs="+", choices=CASES)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=args.tp, context_parallel_size=args.cp
        )
        torch.manual_seed(7381)
        model_parallel_cuda_manual_seed(7381)
        groups = get_default_pg_collection()
        device = torch.device("cuda", torch.cuda.current_device())
        layer = make_layer(args.tp, args.cp, groups, args.cp_layout)
        for case in args.cases:
            run_case(case, layer, args.tp, groups, device, args.reports, args.cp_layout)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
