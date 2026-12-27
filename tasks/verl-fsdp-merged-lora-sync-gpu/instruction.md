We run GRPO with LoRA on verl's FSDP2 engine (`FSDPEngine`) with colocated vLLM rollouts and `actor_rollout_ref.model.lora.merge=True`. Before each rollout phase, every trainer rank iterates the `(name, tensor)` stream from `FSDPEngine.get_per_tensor_param()`. Rank 0 sends it through `BucketedWeightSender` to vLLM.

Rollouts never follow training. After each update, vLLM generates as if the adapters didn't exist, the rollout/actor log-prob mismatch grows, and rewards stay flat. Runs without LoRA, or with `merge=False`, are fine.

Please fix the merged sync. After any number of steps, vLLM should hold every base-model weight once, under its Hugging Face name and in bfloat16, with the current adapters merged in as PEFT merges them. Its log-probs should match the trainer's, up to bfloat16 and sharded-merge rounding.

A sync must not perturb training. Afterwards, every trainer parameter is bit-for-bit unchanged and no LoRA layer is left merged. That also holds when the consumer stops partway, by closing the stream or failing on a tensor, and then releases it. With `param_offload=True`, parameters are back in host memory afterwards.

The export must stay a tensor-by-tensor stream that the sender can bucket. Until the stream is released, a rank's peak GPU allocation may grow by at most its own shard of the trained parameters, plus one eighth of a full bfloat16 model copy, plus the transfer bucket. All ranks iterate in the same order. It must work on any world size, including uneven first dimensions, with float32 or bfloat16 weights and with tied embeddings.

Keep `get_per_tensor_param(layered_summon=False, base_sync_done=False, **kwargs)` returning the stream plus the PEFT config (`None` in merged mode). The `merge=False` and non-LoRA exports must keep working.

The repository is at `/workspace/verl` with PyTorch 2.11 (CUDA 13.0) and vLLM 0.23.0, on four A100s with no network. Checks run real FSDP2 training under `torchrun` with NCCL on 2 to 4 ranks. Rank 0 feeds a colocated vLLM engine on its GPU through CUDA IPC (`update_weights_from_ipc`), as verl's colocated rollout does.
