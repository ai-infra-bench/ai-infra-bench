"""One pipeline rank. Runs unprivileged with the candidate torch.distributed.pipelining package.

Usage: python -I pp_worker.py <input.json> <rank> <output.pt>

It trains its stages for the configured steps through the requested schedule and records the
per-step gradients, the last-stage microbatch losses, the final parameters and, for every stage,
how often the schedule ran input-only, full and weight-only backward passes and whether those
passes changed parameter gradients. It does no grading: the root verifier compares the records
with a single-process reference computed without the candidate package.
"""

import datetime
import json
import os
import sys
import traceback

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pp_models  # noqa: E402


def snapshot(module):
    return [None if p.grad is None else p.grad.detach().clone() for p in module.parameters()]


def changed(before, module):
    for old, p in zip(before, module.parameters(), strict=True):
        new = p.grad
        if (old is None) != (new is None):
            return True
        if old is not None and not torch.equal(old, new):
            return True
    return False


def instrument(stage, counts):
    module = stage.submod
    run_backward = stage.backward_one_chunk
    run_weight = stage.backward_weight_one_chunk
    # Counts every gradient computed for a stage parameter, whether autograd accumulates it into
    # .grad or returns it from torch.autograd.grad.
    computed = [0]

    def on_param_grad(grad):
        computed[0] += 1

    for param in module.parameters():
        param.register_hook(on_param_grad)

    def backward_one_chunk(*args, **kwargs):
        full = kwargs.get("full_backward", args[2] if len(args) > 2 else True)
        before, fired = snapshot(module), computed[0]
        result = run_backward(*args, **kwargs)
        key = "full" if full else "input"
        counts[key] += 1
        if changed(before, module):
            counts[key + "_changed_grads"] += 1
        counts[key + "_param_grads_computed"] += computed[0] - fired
        return result

    def backward_weight_one_chunk(*args, **kwargs):
        before, fired = snapshot(module), computed[0]
        result = run_weight(*args, **kwargs)
        counts["weight"] += 1
        if changed(before, module):
            counts["weight_changed_grads"] += 1
        counts["weight_param_grads_computed"] += computed[0] - fired
        return result

    stage.backward_one_chunk = backward_one_chunk
    stage.backward_weight_one_chunk = backward_weight_one_chunk


def local_stage_indices(cfg, rank):
    world, num_stages = cfg["world"], len(cfg["split"])
    if cfg["placement"] == "v":
        return [rank, 2 * world - 1 - rank]
    return [s for s in range(num_stages) if s % world == rank]


def main():
    with open(sys.argv[1]) as stream:
        spec = json.load(stream)
    rank = int(sys.argv[2])
    out_path = sys.argv[3]
    cfg = spec["case"]
    world = cfg["world"]
    if spec["device"] == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(
        backend,
        init_method="file://" + spec["store"],
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=spec["timeout"]),
        **({"device_id": device} if backend == "nccl" else {}),
    )
    try:
        from torch.distributed.pipelining import PipelineStage
        from torch.distributed.pipelining import schedules

        blocks = pp_models.build_blocks(cfg)
        bounds = pp_models.stage_bounds(cfg)
        num_stages = len(bounds)
        stage_ids = local_stage_indices(cfg, rank)
        modules, stages, counts = {}, [], {}
        for s in stage_ids:
            first, end = bounds[s]
            module = pp_models.StageModule(blocks[first:end], first).to(device)
            modules[s] = module
            stage = PipelineStage(module, s, num_stages, device)
            counts[s] = {
                key: 0
                for key in (
                    "input",
                    "full",
                    "weight",
                    "input_changed_grads",
                    "full_changed_grads",
                    "weight_changed_grads",
                    "input_param_grads_computed",
                    "full_param_grads_computed",
                    "weight_param_grads_computed",
                )
            }
            instrument(stage, counts[s])
            stages.append(stage)

        cls = getattr(schedules, cfg["schedule"])
        single = cls.__name__ in ("ScheduleGPipe", "Schedule1F1B")
        schedule = cls(stages[0] if single else stages, n_microbatches=cfg["n_microbatches"], loss_fn=pp_models.loss_fn)
        params = [p for m in modules.values() for p in m.parameters()]
        opt = torch.optim.SGD(params, lr=cfg["lr"])
        has_first = 0 in stage_ids
        has_last = num_stages - 1 in stage_ids

        grads, losses = [], []
        for step in range(cfg["steps"]):
            opt.zero_grad(set_to_none=True)
            x, y = pp_models.batch(cfg, step)
            x, y = x.to(device), y.to(device)
            step_losses = []
            args = (x,) if has_first else ()
            kwargs = {"target": y, "losses": step_losses} if has_last else {}
            schedule.step(*args, **kwargs)
            grads.append(
                {
                    name: (p.grad.detach().cpu().clone() if p.grad is not None else None)
                    for m in modules.values()
                    for name, p in m.global_named_parameters()
                }
            )
            if has_last:
                losses.append(torch.stack([t.detach().cpu().reshape(()) for t in step_losses]))
            opt.step()

        record = {
            "rank": rank,
            "stages": stage_ids,
            "grads": grads,
            "losses": losses,
            "params": {name: p.detach().cpu().clone() for m in modules.values() for name, p in m.global_named_parameters()},
            "counts": {str(s): c for s, c in counts.items()},
            "nonce": spec["nonce"],
        }
        torch.save(record, out_path)
        dist.barrier()
    except BaseException:
        # Exit at once: tearing down a process group with peers still blocked in a collective
        # can hang (NCCL), which would keep this rank, and so the whole case, from failing.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
