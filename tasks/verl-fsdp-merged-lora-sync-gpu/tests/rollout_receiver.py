"""The rollout engine that the trainer syncs to. Started by rank 0 of ``sync_harness.py``; runs as the agent user.

Each ``receive <tag>`` command receives one weight update through verl's ``BucketedWeightReceiver`` and then
writes what the rollout engine now holds (its weights and the logits it produces for the probe prompts), so
the verifier can compare them with the trainer.

``receiver = "standin"`` (CPU): a Hugging Face model in bfloat16 whose ``load_weights`` follows vLLM's
contract: every received name must be a weight of the model (tied ``lm_head.weight`` is skipped, as vLLM does
when the embeddings are tied), the shape must match, and the value is copied into the existing parameter.

``receiver = "vllm"`` (GPU): a real vLLM engine with verl's ``vLLMColocateWorkerExtension``, updated through
``update_weights_from_ipc`` exactly as verl's colocated rollout does.
"""

import json
import os
import sys

import torch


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


def standin_main(spec, zmq_handle):
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    # verl's device helpers point at the CPU here too, through the same platform as the trainer ranks.
    import importlib.util

    harness_spec = importlib.util.spec_from_file_location(
        "sync_harness", os.path.join(os.path.dirname(os.path.abspath(__file__)), "sync_harness.py")
    )
    harness = importlib.util.module_from_spec(harness_spec)
    harness_spec.loader.exec_module(harness)
    harness.install_cpu_platform()
    BucketedWeightReceiver = load_transfer_module(spec["src_path"]).BucketedWeightReceiver

    config = AutoConfig.from_pretrained(spec["ckpt"])
    model = AutoModelForCausalLM.from_pretrained(spec["ckpt"], torch_dtype=torch.bfloat16, attn_implementation="eager")
    model.eval()
    tied = bool(getattr(config, "tie_word_embeddings", False))
    params = dict(model.named_parameters())
    probe = torch.tensor(spec["probe"], dtype=torch.long)

    print("ready", flush=True)
    for line in sys.stdin:
        command = line.split()
        if not command or command[0] == "exit":
            break
        tag = command[1]
        received = []

        def load_weights(weights):
            with torch.no_grad():
                for name, tensor in weights:
                    received.append([name, str(tensor.dtype).removeprefix("torch."), list(tensor.shape)])
                    if tied and name == "lm_head.weight":
                        continue
                    if name not in params:
                        raise KeyError(f"rollout model has no weight named {name!r}")
                    target = params[name]
                    if tuple(target.shape) != tuple(tensor.shape):
                        raise ValueError(f"shape mismatch for {name}: {tuple(tensor.shape)} vs {tuple(target.shape)}")
                    target.copy_(tensor)

        receiver = BucketedWeightReceiver(zmq_handle=zmq_handle, device=torch.device("cpu"), use_shm=True)
        receiver.receive_weights(on_bucket_received=load_weights)
        with torch.no_grad():
            logits = model(input_ids=probe, use_cache=False).logits.float()
        out = spec["out_dir"]
        save_file({k: v.detach().contiguous() for k, v in params.items()}, os.path.join(out, f"rollout-{tag}.safetensors"))
        save_file({"logits": logits.contiguous()}, os.path.join(out, f"rollout-logits-{tag}.safetensors"))
        with open(os.path.join(out, f"rollout-{tag}.json"), "w") as stream:
            json.dump({"received": received}, stream)
        print(f"done {tag}", flush=True)


def vllm_main(spec, zmq_handle):
    # verl's extension derives the socket path from these variables (see vLLMColocateWorkerExtension._get_zmq_handle);
    # the harness binds the sender to the same path.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from safetensors.torch import save_file
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=spec["ckpt"],
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=spec.get("vllm_gpu_memory_utilization", 0.25),
        max_model_len=spec.get("vllm_max_model_len", 256),
        tensor_parallel_size=1,
        seed=0,
        worker_extension_cls="verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension",
        skip_tokenizer_init=True,
    )
    probe = spec["probe"]
    print("ready", flush=True)

    def dump_weights(worker):
        model = worker.model_runner.model
        return {name: p.detach().to("cpu").clone() for name, p in model.named_parameters()}

    for line in sys.stdin:
        command = line.split()
        if not command or command[0] == "exit":
            break
        tag = command[1]
        llm.collective_rpc("update_weights_from_ipc", kwargs={"peft_config": None, "base_sync_done": False, "use_shm": False})
        weights = llm.collective_rpc(dump_weights)[0]
        params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
        outputs = llm.generate([TokensPrompt(prompt_token_ids=list(row)) for row in probe], params, use_tqdm=False)
        # Log-probability of every actual next prompt token, which the verifier recomputes from the trainer.
        logprobs = []
        for row, output in zip(probe, outputs):
            values = []
            for position, entry in enumerate(output.prompt_logprobs[1:], start=1):
                values.append(entry[row[position]].logprob)
            logprobs.append(values)
        out = spec["out_dir"]
        save_file({k: v.contiguous() for k, v in weights.items()}, os.path.join(out, f"rollout-{tag}.safetensors"))
        save_file({"prompt_logprobs": torch.tensor(logprobs, dtype=torch.float32)}, os.path.join(out, f"rollout-logits-{tag}.safetensors"))
        with open(os.path.join(out, f"rollout-{tag}.json"), "w") as stream:
            json.dump({"received": None}, stream)
        print(f"done {tag}", flush=True)


def main():
    spec_path, zmq_handle = sys.argv[1:3]
    with open(spec_path) as stream:
        spec = json.load(stream)
    sys.path.append(spec["src_path"])
    if spec["receiver"] == "vllm":
        vllm_main(spec, zmq_handle)
    else:
        standin_main(spec, zmq_handle)


if __name__ == "__main__":
    main()
