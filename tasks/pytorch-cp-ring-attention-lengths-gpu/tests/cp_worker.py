"""Context-parallel SDPA worker, launched by torchrun as an unprivileged user.

It reads a plan and input tensors written by the trusted verifier, runs every case
of one group through the candidate ``torch.distributed.tensor.experimental`` package,
and writes raw observations (rank-local shards, settings, unsharded outputs and
gradients, error strings) for the verifier to grade. It never decides pass/fail.

Usage: cp_worker.py <input-dir> <output-dir> <group-name> <device>
"""

import contextlib
import datetime
import json
import os
import sys
import traceback

import torch
import torch.distributed as dist
import torch.nn.functional as F


# A rank that fails a case can leave the others waiting in a collective; they give up
# after this long, and every rank stops after its first failed case.
TIMEOUT = datetime.timedelta(seconds=90)


class PlannedFailure(RuntimeError):
    pass


def save(observations, output_dir, rank):
    path = os.path.join(output_dir, f"rank{rank}.pt")
    torch.save(observations, path + ".tmp")
    os.replace(path + ".tmp", path)


def main() -> None:
    input_dir, output_dir, group_name, device_kind = sys.argv[1:5]
    with open(os.path.join(input_dir, "plan.json"), encoding="utf-8") as handle:
        plan = json.load(handle)
    tensors = torch.load(os.path.join(input_dir, "inputs.pt"), weights_only=True)
    group = plan["groups"][group_name]

    if device_kind == "cuda":
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group("nccl", device_id=device, timeout=TIMEOUT)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo", timeout=TIMEOUT)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import cp_cpu_ring

        cp_cpu_ring.enable()

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor.experimental import context_parallel
    from torch.distributed.tensor.experimental._attention import (
        _cp_options,
        context_parallel_unshard,
    )

    rank = dist.get_rank()
    world = dist.get_world_size()
    mesh = init_device_mesh(device.type, (world,))
    observations = {}

    def backend_ctx(case):
        if device.type != "cuda":
            return contextlib.nullcontext()
        from torch.nn.attention import SDPBackend, sdpa_kernel

        backend = {
            "flash": SDPBackend.FLASH_ATTENTION,
            "efficient": SDPBackend.EFFICIENT_ATTENTION,
        }[case["backend"]]
        return sdpa_kernel([backend])

    for case in group["cases"]:
        cid = case["id"]
        obs = {"errors": []}
        observations[cid] = obs
        dtype = getattr(torch, case["dtype"])
        q, k, v, g = (
            tensors[f"{cid}.{name}"].to(device=device, dtype=dtype) for name in "qkvg"
        )
        try:
            if case.get("set_load_balance") is not None:
                _cp_options.enable_load_balance = bool(case["set_load_balance"])
            obs["load_balance_before"] = bool(_cp_options.enable_load_balance)
            cq, ck, cv, cg = (t.detach().clone() for t in (q, k, v, g))
            out = grads = None
            raised = None
            try:
                with backend_ctx(case):
                    with context_parallel(
                        mesh, buffers=[cq, ck, cv, cg], buffer_seq_dims=[2, 2, 2, 2]
                    ):
                        obs["local_q"] = cq.detach().to("cpu", torch.float64).clone()
                        lq, lk, lv = (
                            t.detach().clone().requires_grad_(True) for t in (cq, ck, cv)
                        )
                        out = F.scaled_dot_product_attention(lq, lk, lv, is_causal=True)
                        out.backward(cg)
                        grads = [t.grad for t in (lq, lk, lv)]
                        if case.get("raise_inside"):
                            raise PlannedFailure(f"planned failure in {cid}")
            except PlannedFailure as exc:
                raised = str(exc)
            obs["planned_failure_propagated"] = raised is not None
            obs["load_balance_after"] = bool(_cp_options.enable_load_balance)
            obs["buffers_restored"] = all(
                a.shape == b.shape and torch.equal(a, b)
                for a, b in zip((cq, ck, cv, cg), (q, k, v, g))
            )
            if case.get("raise_inside"):
                # Plain single-device attention after the block must be untouched.
                with backend_ctx(case):
                    plain = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                obs["plain_after"] = plain.detach().to("cpu", torch.float64)
            else:
                full = context_parallel_unshard(
                    mesh, [out.detach(), *grads], [2, 2, 2, 2]
                )
                for name, tensor in zip(("out", "dq", "dk", "dv"), full):
                    obs[name] = tensor.detach().to("cpu", torch.float64)
        except Exception as exc:  # recorded, graded by the verifier
            obs["errors"].append(
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"
            )
            save(observations, output_dir, rank)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(3)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dist.barrier()

    save(observations, output_dir, rank)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
