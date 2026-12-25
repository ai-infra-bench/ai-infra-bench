"""One FSDP2 trainer rank of the weight-sync check. Runs under torchrun as the unprivileged agent user.

The trusted verifier writes a spec (checkpoint, LoRA settings, and a list of operations). Every rank builds
the candidate's real ``verl`` ``FSDPEngine`` and runs the operations; rank 0 also streams each export through
verl's ``BucketedWeightSender`` to a rollout receiver process (``rollout_receiver.py``). Rank 0 writes the
observations (trainer state around every sync, the trainer loss, peak memory) for the verifier, which computes
every expected value itself.

The harness is device-agnostic: ``device = "cpu"`` uses gloo and registers a small CPU platform with
``verl.plugin.platform`` (verl detects no accelerator otherwise); ``device = "cuda"`` uses NCCL and verl's own
CUDA platform. The receiver is chosen by the spec (``standin`` or ``vllm``).
"""

import asyncio
import gc
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
import types
import uuid

import torch
import torch.distributed as dist


def load_transfer_module(src_path):
    """verl's bucketed weight transfer, loaded from its file: the ``vllm_rollout`` package ``__init__``
    imports vLLM, which this environment does not have."""
    import importlib.util

    name = "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer"
    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(src_path, "verl", "workers", "rollout", "vllm_rollout", "bucketed_weight_transfer.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install_cpu_platform():
    from verl.plugin.platform.platform_base import PlatformBase
    from verl.plugin.platform.platform_manager import set_platform

    module = types.SimpleNamespace(
        synchronize=lambda *a, **k: None,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
        current_device=lambda: "cpu",
        device_count=lambda: 1,
        is_available=lambda: True,
        set_device=lambda *a: None,
        manual_seed=torch.manual_seed,
        manual_seed_all=torch.manual_seed,
        memory_allocated=lambda *a: 0,
        memory_reserved=lambda *a: 0,
        max_memory_allocated=lambda *a: 0,
        mem_get_info=lambda *a: (0, 0),
        Stream=torch.cpu.Stream,
        stream=torch.cpu.stream,
        current_stream=torch.cpu.current_stream,
    )

    class CPUPlatform(PlatformBase):
        device_name = "cpu"
        vendor_name = "cpu"
        device_module = module

        def is_available(self):
            return True

        def current_device(self):
            return "cpu"

        def device_count(self):
            return 1

        def set_device(self, device_index):
            pass

        def synchronize(self, device_index=None):
            pass

        def manual_seed(self, seed):
            torch.manual_seed(seed)

        def manual_seed_all(self, seed):
            torch.manual_seed(seed)

        def set_allocator_settings(self, settings):
            pass

        def empty_cache(self):
            pass

        def get_device_capability(self, device_index=0):
            return (None, None)

        def communication_backend_name(self):
            return "gloo"

        def visible_devices_envvar(self):
            return "CUDA_VISIBLE_DEVICES"

        def nvtx_range(self, msg):
            import contextlib

            return contextlib.nullcontext()

        def profiler_start(self):
            pass

        def profiler_stop(self):
            pass

        def ray_resource_name(self):
            return "CPU"

        def ray_noset_envvars(self):
            return []

        def is_ipc_supported(self):
            return False

        def cudart(self):
            return None

    set_platform(CPUPlatform())


class Receiver:
    """The rollout engine process, driven over its stdin/stdout."""

    # Fail fast if the engine never comes up (a hang would otherwise cost the whole scenario timeout).
    READY_TIMEOUT_S = 300

    def __init__(self, spec, zmq_handle, env):
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rollout_receiver.py")
        self.proc = subprocess.Popen(
            [sys.executable, "-I", script, spec["spec_path"], zmq_handle],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self._expect("ready", timeout=self.READY_TIMEOUT_S)

    def _read(self):
        for line in self.proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _expect(self, word, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                line = self._lines.get(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                self.proc.kill()
                raise RuntimeError(f"the rollout receiver did not report '{word}' within {timeout} s") from None
            if line is None:
                raise RuntimeError(f"the rollout receiver exited (code {self.proc.wait()}) before '{word}'")
            if line.strip() == word:
                return

    def start(self, tag):
        self.proc.stdin.write(f"receive {tag}\n")
        self.proc.stdin.flush()

    def wait(self, tag):
        self._expect(f"done {tag}")

    def close(self):
        try:
            self.proc.stdin.write("exit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=120)
        except Exception:
            self.proc.kill()


class Harness:
    def __init__(self, spec):
        self.spec = spec
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.out = spec["out_dir"]
        self.device = torch.device("cpu") if spec["device"] == "cpu" else torch.device("cuda", torch.cuda.current_device())
        self.report = {"world_size": self.world, "syncs": {}, "adapter_exports": {}, "losses": {}}
        self.receiver = None
        self.zmq_handle = None

    # ------------------------------------------------------------------ engine
    def build(self):
        from verl.trainer.config import CheckpointConfig
        from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

        spec = self.spec
        lora = spec.get("lora")
        model_kwargs = dict(
            path=spec["ckpt"],
            load_tokenizer=False,
            override_config={"attn_implementation": "eager"},
            enable_gradient_checkpointing=False,
            use_remove_padding=False,
        )
        if lora:
            model_kwargs.update(
                lora_rank=lora["rank"],
                lora_alpha=lora["alpha"],
                target_modules=lora["target_modules"],
                lora={"merge": lora["merge"]},
            )
        engine_config = FSDPEngineConfig(
            strategy="fsdp2",
            use_torch_compile=False,
            model_dtype=spec["model_dtype"],
            param_offload=spec.get("param_offload", False),
            optimizer_offload=False,
        )
        optim_config = FSDPOptimizerConfig(lr=spec["lr"], clip_grad=1.0)
        self.engine = FSDPEngine(HFModelConfig(**model_kwargs), engine_config, optim_config, CheckpointConfig())
        self.engine.initialize()
        if spec.get("param_offload", False):
            self.report["offload_params_device_after_init"] = sorted(self._param_devices())

    def _param_devices(self):
        from torch.distributed.tensor import DTensor

        return {
            (p.to_local() if isinstance(p, DTensor) else p).device.type for p in self.engine.module.parameters()
        }

    # ------------------------------------------------------------------ trainer state
    def gather_state(self):
        """Full tensors of every trainer parameter, under the training module's own names."""
        from torch.distributed.tensor import DTensor

        state = {}
        for name, param in self.engine.module.named_parameters():
            value = param.detach()
            if isinstance(value, DTensor):
                value = value.to(self.device).full_tensor()
            state[name] = value.to("cpu").clone()
        return state

    def lora_flags(self):
        from peft.tuners.lora import LoraLayer

        flags = {}
        for name, module in self.engine.module.named_modules():
            if isinstance(module, LoraLayer):
                flags[name] = {"merged": bool(module.merged), "merged_adapters": list(module.merged_adapters)}
        return flags

    def save_state(self, state, filename):
        if self.rank == 0:
            from safetensors.torch import save_file

            save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(self.out, filename))

    def set_adapters(self, filename):
        """Overwrites the LoRA adapter weights with full tensors from the verifier (a stand-in optimizer step)."""
        from safetensors.torch import load_file
        from torch.distributed.tensor import DTensor, distribute_tensor

        values = load_file(os.path.join(self.spec["work_dir"], filename))
        params = dict(self.engine.module.named_parameters())
        missing = sorted(set(values) - set(params))
        if missing:
            raise KeyError(f"adapter parameters not in the training module: {missing[:4]}")
        with torch.no_grad():
            for name, full in values.items():
                param = params[name]
                full = full.to(self.device, param.dtype)
                if isinstance(param, DTensor):
                    shard = distribute_tensor(full, param.device_mesh, param.placements)
                    param.to_local().copy_(shard.to_local())
                else:
                    param.copy_(full)

    # ------------------------------------------------------------------ training
    def batch(self):
        ids = torch.tensor(self.spec["batch"], dtype=torch.long, device=self.device)
        return ids[self.rank :: self.world]

    def loss(self, ids):
        out = self.engine.module(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        logits = out.logits.float()
        return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))

    def train(self, steps):
        # verl's train mode loads offloaded parameters/gradients to the device and offloads them on exit.
        with self.engine.train_mode():
            for _ in range(steps):
                self.engine.optimizer_zero_grad()
                loss = self.loss(self.batch())
                loss.backward()
                self.engine.optimizer_step()
            self.engine.optimizer_zero_grad()

    def probe_loss(self):
        self.engine.module.eval()
        with torch.no_grad():
            value = self.loss(torch.tensor(self.spec["batch"], dtype=torch.long, device=self.device))
        self.engine.module.train()
        return float(value).hex()

    # ------------------------------------------------------------------ memory
    def memory_begin(self):
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            return torch.cuda.memory_allocated()
        # On the CPU the measure is the memory held by tensors (by storage, so views count once), sampled
        # while the consumer holds each streamed tensor. Resident memory is not used: freed heap pages are
        # reused without changing it.
        self._baseline_storages = set(self._live_storages())
        self._sampled_peak = 0
        return 0

    def _live_storages(self):
        from torch.distributed.tensor import DTensor

        storages = {}
        for obj in gc.get_objects():
            if not isinstance(obj, torch.Tensor) or isinstance(obj, DTensor):
                continue
            try:
                if obj.device.type != self.device.type:
                    continue
                storage = obj.untyped_storage()
                pointer = storage.data_ptr()
                if pointer:
                    storages[pointer] = storage.nbytes()
            except Exception:  # meta, sparse or other storage-less tensors
                continue
        return storages

    def memory_sample(self):
        if self.device.type == "cuda":
            return
        extra = sum(n for p, n in self._live_storages().items() if p not in self._baseline_storages)
        if extra > self._sampled_peak:
            self._sampled_peak = extra

    def memory_end(self, baseline):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() - baseline
        return self._sampled_peak

    # ------------------------------------------------------------------ sync
    def ensure_receiver(self):
        if self.rank != 0 or self.receiver is not None:
            return
        self.zmq_handle = self.spec.get("zmq_handle") or f"ipc://{self.spec['out_dir']}/zmq-{uuid.uuid4().hex[:12]}.sock"
        # The receiver is a separate single-process engine: drop every variable torchrun set for this rank.
        # (TORCHELASTIC_USE_AGENT_STORE in particular makes a single-rank init_process_group wait forever
        # for an agent-hosted TCPStore.)
        launcher_vars = {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"}
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in launcher_vars and not key.startswith(("TORCHELASTIC_", "GROUP_", "ROLE_"))
        }
        if self.device.type == "cuda":
            # Colocated with rank 0: the rollout engine runs on rank 0's GPU, as verl's colocated rollout does.
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            devices = visible.split(",") if visible else [str(i) for i in range(torch.cuda.device_count())]
            env["CUDA_VISIBLE_DEVICES"] = devices[self.device.index]
        self.receiver = Receiver(self.spec, self.zmq_handle, env)

    def sync(self, op):
        tag = op["tag"]
        abandon = op.get("abandon")
        self.ensure_receiver()
        record = {}
        record["loss_before"] = self.probe_loss()
        self.save_state(self.gather_state(), f"pre-{tag}.safetensors")
        dist.barrier()
        baseline = self.memory_begin()
        per_tensor, peft_config = self.engine.get_per_tensor_param()
        record["peft_config_is_none"] = peft_config is None
        consumed = 0
        if abandon is None:
            if self.rank == 0:
                BucketedWeightSender = load_transfer_module(self.spec["src_path"]).BucketedWeightSender
                sender = BucketedWeightSender(
                    zmq_handle=self.zmq_handle,
                    bucket_size_mb=self.spec["bucket_mb"],
                    use_shm=self.device.type == "cpu",
                )
                self.receiver.start(tag)

                sent = record["sent"] = []

                def counted():
                    nonlocal consumed
                    for item in per_tensor:
                        consumed += 1
                        name, tensor = item
                        sent.append([name, str(tensor.dtype).removeprefix("torch."), list(tensor.shape)])
                        self.memory_sample()
                        yield item

                # The sender blocks on its socket if the receiver is gone, so it runs in a thread that is
                # abandoned (and the run failed) when the receiver process exits early.
                failure = []

                def send():
                    try:
                        asyncio.run(sender.async_send_weights(counted()))
                    except BaseException as exc:  # reported below
                        failure.append(exc)

                thread = threading.Thread(target=send, daemon=True)
                thread.start()
                while thread.is_alive():
                    thread.join(timeout=0.5)
                    if thread.is_alive() and self.receiver.proc.poll() is not None:
                        raise RuntimeError(f"the rollout receiver exited (code {self.receiver.proc.poll()}) during sync {tag}")
                if failure:
                    raise failure[0]
                self.receiver.wait(tag)
            else:
                for _name, _tensor in per_tensor:
                    consumed += 1
                    self.memory_sample()
        else:
            # The consumer stops early: either it closes the stream or it fails while handling a tensor.
            iterator = iter(per_tensor)
            try:
                for _name, _tensor in iterator:
                    consumed += 1
                    self.memory_sample()
                    if consumed == abandon["after"]:
                        if abandon["how"] == "raise":
                            raise _ConsumerFailure()
                        break
            except _ConsumerFailure:
                pass
            if abandon["how"] == "close" and hasattr(iterator, "close"):
                iterator.close()
            del iterator
        del per_tensor
        gc.collect()
        record["peak_extra_bytes"] = self.memory_end(baseline)
        record["consumed"] = consumed
        dist.barrier()
        record["lora_flags"] = self.lora_flags()
        self.save_state(self.gather_state(), f"post-{tag}.safetensors")
        record["loss_after"] = self.probe_loss()
        if self.spec.get("param_offload", False):
            record["param_devices_after"] = sorted(self._param_devices())
        peaks = [None] * self.world
        dist.all_gather_object(peaks, record["peak_extra_bytes"])
        record["peak_extra_bytes_per_rank"] = peaks
        self.report["syncs"][tag] = record

    def export_adapter(self, op):
        """The merge=False path: adapter tensors for the rollout's LoRA runtime."""
        tag = op["tag"]
        per_tensor, peft_config = self.engine.get_per_tensor_param(base_sync_done=op.get("base_sync_done", True))
        tensors = {}
        for name, tensor in per_tensor:
            from torch.distributed.tensor import DTensor

            if isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            tensors[name] = tensor.detach().to("cpu").clone()
        self.save_state(tensors, f"adapter-{tag}.safetensors")
        self.report["adapter_exports"][tag] = {
            "peft_config": None if peft_config is None else {"r": peft_config.get("r"), "lora_alpha": peft_config.get("lora_alpha")},
        }

    def run(self):
        self.build()
        for op in self.spec["ops"]:
            kind = op["op"]
            if kind == "set_adapters":
                self.set_adapters(op["file"])
            elif kind == "train":
                self.train(op["steps"])
            elif kind == "sync":
                self.sync(op)
            elif kind == "export_adapter":
                self.export_adapter(op)
            elif kind == "probe_loss":
                self.report["losses"][op["tag"]] = self.probe_loss()
            else:
                raise ValueError(kind)
            dist.barrier()
        if self.receiver is not None:
            self.receiver.close()


class _ConsumerFailure(Exception):
    pass


def main():
    spec_path = sys.argv[1]
    with open(spec_path) as stream:
        spec = json.load(stream)
    spec["spec_path"] = spec_path
    # Runs under ``python -I``: the candidate's package comes after the standard library and site-packages.
    sys.path.append(spec["src_path"])
    if spec["device"] == "cpu":
        install_cpu_platform()
        backend = "gloo"
    else:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        backend = "nccl"
    dist.init_process_group(backend)
    torch.manual_seed(1234 + dist.get_rank())
    rank = dist.get_rank()
    harness = Harness(spec)
    error = None
    try:
        harness.run()
    except Exception:
        error = traceback.format_exc()[-4000:]
        print(error, file=sys.stderr, flush=True)
    name = "report.json" if rank == 0 else f"rank{rank}.json"
    payload = harness.report if error is None else {"error": error}
    fd = os.open(os.path.join(spec["out_dir"], name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as stream:
        json.dump(payload, stream)
    if error is not None:
        # Other ranks may be blocked in a collective: leave at once and let torchrun stop the group.
        if harness.receiver is not None:
            harness.receiver.proc.kill()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0)


if __name__ == "__main__":
    main()
