"""Runs one training scenario with the Transformers Trainer and records what it observed.

The trusted verifier writes the scenario: a tiny checkpoint, token ids, training arguments, the
parallel layout and the calls to make on the Trainer (``evaluate``, ``predict``, a forward pass of
our own, ``train``). The reference role runs it on one process with the whole global batch; the
candidate role runs it under ``torchrun`` with the model sharded at load time by
``DistributedConfig``. Rank 0 writes the per-step losses and gradient norms, the evaluation
losses, how each parameter is laid out, and the final full parameters. All comparisons happen in
the verifier.

Every process (the reference, the checkpoint writer, the ``torchrun`` launcher and each rank) runs
as ``nobody`` under ``python -I -S``: no ``site`` start-up, so no ``sitecustomize`` or ``.pth``
code from the candidate's checkout runs. ``_isolate`` then adds only the root-owned site-packages
and drops every path inside the live checkout (the editable install points there), and the harness
imports Transformers from the root-owned read-only copy named in the spec.
"""

import json
import os
import sys

REPO = "/workspace/transformers"


def _isolate():
    """Root-owned site-packages only; nothing from the candidate's live checkout."""
    import site
    import sysconfig

    for key in ("purelib", "platlib"):
        site.addsitedir(sysconfig.get_paths()[key])

    def foreign(entry):
        path = os.path.realpath(entry) if entry else ""
        return not entry or path == REPO or path.startswith(REPO + os.sep)

    def editable(hook):
        module = hook.__module__ if isinstance(hook, type) else getattr(hook, "__module__", None) or type(hook).__module__
        return str(module).startswith("__editable__")

    sys.path[:] = [entry for entry in sys.path if not foreign(entry)]
    sys.meta_path[:] = [finder for finder in sys.meta_path if not editable(finder)]
    sys.path_hooks[:] = [hook for hook in sys.path_hooks if not editable(hook)]
    sys.path_importer_cache.clear()


def _batches(rows, size):
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def main():
    spec_path, out_dir = sys.argv[1:3]
    with open(spec_path) as stream:
        spec = json.load(stream)
    role = spec["role"]
    device = spec.get("device", "cpu")
    # The reference imports the verified Base copy of Transformers, the candidate the root-owned
    # snapshot of its src/transformers; neither ever imports the live checkout.
    src = spec["candidate_src"] if role == "candidate" else spec["reference_src"]
    sys.path.insert(0, src)

    import torch
    import torch.distributed as dist

    distributed = role == "candidate"
    if role == "checkpoint":
        rank, world = 0, 1
    if role == "checkpoint":
        pass
    elif distributed:
        if device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != spec["world"]:
            raise RuntimeError(f"expected {spec['world']} ranks, got {world}")
    else:
        rank, world = 0, 1
        if device == "cuda":
            torch.cuda.set_device(0)

    import transformers
    from datasets import Dataset
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    if not os.path.realpath(transformers.__file__).startswith(os.path.realpath(src) + os.sep):
        raise RuntimeError(f"{role} imported transformers from {transformers.__file__}, expected {src}")

    if role == "checkpoint":
        from transformers import AutoConfig

        torch.manual_seed(spec["seed"])
        config = AutoConfig.for_model(**spec["model_config"])
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
        model.save_pretrained(os.path.join(out_dir, "checkpoint"))
        fd = os.open(os.path.join(out_dir, "result.json"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w") as stream:
            json.dump({"nonce": spec["nonce"]}, stream)
        return

    torch.manual_seed(spec["seed"])
    kwargs = {}
    parallel = spec["parallel"]
    if distributed:
        from transformers.distributed import DistributedConfig

        config_kwargs = {"fsdp_size": parallel["fsdp_size"]}
        if parallel.get("dp_replicate_size", 1) > 1:
            config_kwargs["dp_replicate_size"] = parallel["dp_replicate_size"]
        if parallel.get("fsdp_plan"):
            config_kwargs["fsdp_plan"] = parallel["fsdp_plan"]
        if parallel.get("mixed_precision"):
            config_kwargs["fsdp_mixed_precision"] = True
        kwargs["distributed_config"] = DistributedConfig(**config_kwargs)
    model = AutoModelForCausalLM.from_pretrained(spec["checkpoint"], dtype=torch.float32, **kwargs)
    if not distributed and device == "cuda":
        model = model.to("cuda")
    frozen = set(spec.get("freeze", []))
    for name, param in model.named_parameters():
        if name in frozen:
            param.requires_grad_(False)

    train = Dataset.from_dict(spec["train"])
    evaluation = Dataset.from_dict(spec["eval"])
    scale = 1 if distributed else spec["dp_size"]
    args = TrainingArguments(
        output_dir=os.path.join(out_dir, "trainer"),
        per_device_train_batch_size=spec["per_rank_train_batch"] * scale,
        per_device_eval_batch_size=spec["per_rank_eval_batch"] * scale,
        save_strategy="no",
        report_to=[],
        logging_steps=1,
        disable_tqdm=True,
        use_cpu=device == "cpu",
        dataloader_num_workers=0,
        **spec["training_args"],
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=evaluation)
    # One device per process: a single-process run that sees several GPUs would use DataParallel.
    if device == "cuda" and args.n_gpu != 1:
        raise RuntimeError(f"{role} run sees n_gpu={args.n_gpu}, expected 1")

    record = {"nonce": spec["nonce"], "train": [], "eval": [], "predict": []}
    probe = torch.tensor(spec["probe_input_ids"])
    if distributed:
        per_rank = probe.shape[0] // spec["dp_size"]
        dp_rank = rank  # every rank of the data-parallel group sees its own slice
        probe_local = probe[dp_rank * per_rank : (dp_rank + 1) * per_rank]
    else:
        probe_local = probe
    target = torch.device("cuda", torch.cuda.current_device()) if device == "cuda" else torch.device("cpu")
    for action in spec["actions"]:
        if action == "evaluate":
            metrics = trainer.evaluate()
            record["eval"].append(metrics["eval_loss"])
        elif action == "predict":
            output = trainer.predict(evaluation)
            record["predict"].append(output.metrics["test_loss"])
        elif action == "forward":
            with torch.no_grad():
                trainer.model(input_ids=probe_local.to(target))
        elif action == "train":
            before = trainer.state
            start = len(before.log_history)
            trainer.train()
            if trainer.state is not before:
                start = 0
            steps = [
                [entry["loss"], entry["grad_norm"]]
                for entry in trainer.state.log_history[start:]
                if "loss" in entry and "grad_norm" in entry
            ]
            record["train"].append(steps)
        else:
            raise ValueError(action)

    from torch.distributed.tensor import DTensor

    layout = {}
    full = {}
    for name, param in trainer.model.named_parameters():
        if isinstance(param, DTensor):
            layout[name] = {
                "dtensor": True,
                "mesh": list(param.device_mesh.shape),
                "placements": [repr(p) for p in param.placements],
                "local_shape": list(param.to_local().shape),
            }
            value = param.full_tensor()
        else:
            layout[name] = {"dtensor": False}
            value = param.detach()
        full[name] = value.detach().to("cpu", torch.float32).contiguous().clone()
    record["layout"] = layout

    # Which modules hold full (unsharded) weights between a training forward and its backward.
    trainer.model.train()
    out = trainer.model(input_ids=probe_local.to(target), labels=probe_local.to(target))
    held_full = sorted(
        name
        for name, module in trainer.model.named_modules()
        if any(True for _ in module.parameters(recurse=False))
        and all(not isinstance(p, DTensor) for p in module.parameters(recurse=False))
    )
    out.loss.backward()
    record["held_full_in_backward"] = held_full

    if distributed:
        dist.barrier()
    if rank == 0:
        save_file(full, os.path.join(out_dir, "params.safetensors"))
        fd = os.open(os.path.join(out_dir, "result.json"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w") as stream:
            json.dump(record, stream)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    _isolate()
    if sys.argv[1:2] == ["--launch"]:
        # The torchrun launcher, isolated the same way; it starts every rank as `python -I -S` this file.
        import runpy

        sys.argv = ["torchrun", *sys.argv[2:]]
        runpy.run_module("torch.distributed.run", run_name="__main__", alter_sys=True)
    else:
        main()
