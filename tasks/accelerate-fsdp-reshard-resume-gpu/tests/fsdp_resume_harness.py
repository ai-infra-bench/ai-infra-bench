"""One phase of an FSDP2 checkpoint/resume scenario, run by torchrun as an unprivileged user.

The trusted verifier writes a JSON spec and launches this script on N ranks. It imports Accelerate
from the read-only source snapshot named in the spec (appended after the standard library and
site-packages), trains the shared model, and saves or loads a sharded checkpoint through Accelerate:

- api "utils": ``accelerate.utils.save_fsdp_model``/``save_fsdp_optimizer``/``load_fsdp_model``/
  ``load_fsdp_optimizer`` on a model sharded with ``fully_shard`` (Accelerate does not enable FSDP for
  CPU-only processes, so the CPU task drives these functions directly).
- api "accelerator": ``Accelerator(fsdp_plugin=...)`` with ``prepare``, ``save_state`` and ``load_state``
  (the GPU task, where Accelerate runs FSDP2 itself).

Rank 0 writes raw observations only (losses, full parameters, full optimizer state, and the layout of
the optimizer state). Every expected value and every verdict is computed by the trusted parent.
"""

import json
import os
import sys


def main():
    spec_path = sys.argv[1]
    with open(spec_path) as stream:
        spec = json.load(stream)
    # Harness helpers live next to this file (root-owned); the candidate source goes last.
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    sys.path.append(spec["accelerate_src"])

    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    import fsdp_model as fm

    torch.set_default_dtype(torch.float64)
    device_type = spec["device"]
    if device_type == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    import accelerate
    from accelerate import Accelerator
    from datetime import timedelta

    from accelerate.utils import FullyShardedDataParallelPlugin, InitProcessGroupKwargs

    src_root = os.path.realpath(spec["accelerate_src"])
    if not os.path.realpath(accelerate.__file__).startswith(src_root + os.sep):
        raise RuntimeError(f"accelerate was imported from {accelerate.__file__}, not from {src_root}")

    plugin_kwargs = dict(
        fsdp_version=2,
        state_dict_type="SHARDED_STATE_DICT",
        reshard_after_forward=True,
        cpu_ram_efficient_loading=False,
        auto_wrap_policy="NO_WRAP",
    )
    plugin = FullyShardedDataParallelPlugin(**plugin_kwargs)
    api = spec["api"]
    # A mismatched collective (e.g. ranks disagreeing on shard sizes) fails fast instead of hanging.
    handlers = [InitProcessGroupKwargs(timeout=timedelta(seconds=120))]
    if api == "utils":
        accelerator = Accelerator(cpu=(device_type == "cpu"), kwargs_handlers=handlers)
    else:
        # One scheduler step per optimizer step, whatever the number of processes.
        accelerator = Accelerator(
            fsdp_plugin=plugin, cpu=(device_type == "cpu"), step_scheduler_with_optimizer=False, kwargs_handlers=handlers
        )
    dev_force = api == "accelerator" and bool(spec.get("dev_force_fsdp_state"))

    def dev_force_fsdp():
        # Curator-only pre-validation of the GPU flow on CPU: Accelerate refuses FSDP for CPU
        # processes, so mark the initialized state as FSDP (prepare() re-derives it, so this runs
        # again after prepare). The task's verifier never sets dev_force_fsdp_state.
        from accelerate.utils import DistributedType

        accelerator.state.distributed_type = DistributedType.FSDP
        accelerator.state.fsdp_plugin = plugin

    if dev_force:
        dev_force_fsdp()
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp._fully_shard import _fully_shard as fully_shard_module

        cpu_mesh = init_device_mesh("cpu", (accelerator.num_processes,))
        fully_shard_module._init_default_fully_shard_mesh = lambda: cpu_mesh
    rank, world = accelerator.process_index, accelerator.num_processes
    if world != spec["world"]:
        raise RuntimeError(f"expected world size {spec['world']}, got {world}")
    device = torch.device(device_type, torch.cuda.current_device()) if device_type == "cuda" else torch.device("cpu")

    model = fm.build_model(spec["model"], spec["init_seed"])
    if api == "utils":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh(device_type, (world,))
        model.to(device)
        fully_shard(model.a, mesh=mesh)
        fully_shard(model.b, mesh=mesh)
        fully_shard(model, mesh=mesh)
        optimizer = fm.build_optimizer(spec["model"], fm.trainable_parameters(model))
        scheduler = fm.build_scheduler(spec["model"], optimizer)
    else:
        model.to(device)
        optimizer = fm.build_optimizer(spec["model"], fm.trainable_parameters(model))
        scheduler = fm.build_scheduler(spec["model"], optimizer)
        model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
        if dev_force:
            dev_force_fsdp()

    def train_step(step):
        ids, target = fm.batch(spec["model"], step)
        per = fm.GLOBAL_BATCH // world
        rows = slice(rank * per, (rank + 1) * per)
        loss = fm.loss_fn(model(ids[rows].to(device)), target[rows].to(device))
        if api == "utils":
            loss.backward()
        else:
            accelerator.backward(loss)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        value = loss.detach().clone()
        dist.all_reduce(value)
        return float(value) / world

    def full(t):
        return t.full_tensor() if isinstance(t, DTensor) else t

    def snapshot():
        names = {}
        params = {}
        for name, p in model.named_parameters():
            names[p] = name
            params[name] = full(p.detach()).cpu().flatten().tolist()
        state = {}
        layout = {}
        for group in optimizer.param_groups:
            for p in group["params"]:
                name = names.get(p)
                if name is None:
                    raise RuntimeError("optimizer parameter is not a model parameter")
                entries = optimizer.state.get(p, {})
                state[name] = {}
                layout[name] = {}
                for key, value in entries.items():
                    if torch.is_tensor(value):
                        state[name][key] = full(value.detach()).cpu().flatten().tolist() if value.dim() else float(full(value))
                        layout[name][key] = {
                            "dtensor": isinstance(value, DTensor),
                            "device": (value.to_local() if isinstance(value, DTensor) else value).device.type,
                            "dtype": str(value.dtype),
                            "dim": value.dim(),
                            "placements": str(value.placements) if isinstance(value, DTensor) else None,
                            "local_shape": list((value.to_local() if isinstance(value, DTensor) else value).shape),
                        }
                    else:
                        state[name][key] = float(value)
                param_local = p.to_local() if isinstance(p, DTensor) else p
                layout[name]["__param__"] = {
                    "dtensor": isinstance(p, DTensor),
                    "device": param_local.device.type,
                    "dtype": str(p.dtype),
                    "placements": str(p.placements) if isinstance(p, DTensor) else None,
                    "local_shape": list(param_local.shape),
                }
        lrs = [float(g["lr"]) for g in optimizer.param_groups]
        return {"params": params, "state": state, "layout": layout, "lr": lrs}

    def gather_layouts(snap):
        # Layout differs per rank (uneven shards); collect every rank's view.
        everyone = [None] * world
        dist.all_gather_object(everyone, snap["layout"])
        snap["layout"] = everyone
        return snap

    ckpt = spec["ckpt"]

    def save():
        if api == "utils":
            from accelerate.utils import save_fsdp_model, save_fsdp_optimizer

            save_fsdp_model(plugin, accelerator, model, ckpt)
            save_fsdp_optimizer(plugin, accelerator, optimizer, model, ckpt)
            if rank == 0:
                torch.save(scheduler.state_dict(), os.path.join(ckpt, "harness_scheduler.pt"))
            dist.barrier()
        else:
            accelerator.save_state(ckpt)

    def load():
        if api == "utils":
            from accelerate.utils import load_fsdp_model, load_fsdp_optimizer

            load_fsdp_model(plugin, accelerator, model, ckpt)
            load_fsdp_optimizer(plugin, accelerator, optimizer, model, ckpt)
            scheduler.load_state_dict(torch.load(os.path.join(ckpt, "harness_scheduler.pt"), weights_only=True))
            dist.barrier()
        else:
            accelerator.load_state(ckpt)

    out = {"nonce": spec["nonce"], "phase": spec["phase"], "world": world}
    phase = spec["phase"]
    if phase == "save":
        out["losses"] = [train_step(i) for i in range(spec["save_step"])]
        save()
    elif phase == "resume":
        load()
        out["loaded"] = gather_layouts(snapshot())
        out["losses"] = [train_step(i) for i in range(spec["save_step"], spec["save_step"] + spec["resume_steps"])]
        out["final"] = gather_layouts(snapshot())
    elif phase == "inprocess":
        out["before"] = [train_step(i) for i in range(spec["save_step"])]
        save()
        # Keep training past the checkpoint, then roll the live run back to it.
        for i in range(spec["perturb_steps"]):
            train_step(spec["save_step"] + 100 + i)
        load()
        out["loaded"] = gather_layouts(snapshot())
        out["losses"] = [train_step(i) for i in range(spec["save_step"], spec["save_step"] + spec["resume_steps"])]
        out["final"] = gather_layouts(snapshot())
    else:
        raise ValueError(phase)

    dist.barrier()
    if rank == 0:
        fd = os.open(spec["out"], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w") as stream:
            json.dump(out, stream)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
