We train with FSDP2 through Accelerate and checkpoint with sharded state dicts (`state_dict_type="SHARDED_STATE_DICT"`). We prepare the model, optimizer and LR scheduler with `Accelerator(fsdp_plugin=FullyShardedDataParallelPlugin(fsdp_version=2, ...))` and checkpoint with `Accelerator.save_state`/`load_state`, which use `save_fsdp_model`, `save_fsdp_optimizer`, `load_fsdp_model` and `load_fsdp_optimizer` in `accelerate.utils`.

Resuming does not work. After we restart a job from one of these checkpoints, often on a different number of GPUs than the one that saved it because nodes come and go, the loss does not continue where it left off: it jumps, as if part of the training state had been reset. And when a running job reloads a checkpoint it has just written, the load fails.

Please fix Accelerate so that a resumed run continues exactly like a run that was never interrupted. This applies whether the checkpoint is loaded in a new process or into a live training job whose model and optimizer have moved on since the save. After loading, before any further step, everything that determines the next update must match the run at the save: every parameter, including frozen ones, the optimizer's per-parameter state (for Adam/AdamW: `step`, `exp_avg`, `exp_avg_sq` and, with `amsgrad`, `max_exp_avg_sq`), and the optimizer's param-group hyperparameters, such as a learning rate that a scheduler has changed. Losses, parameters and optimizer state of later steps must then match the uninterrupted run up to floating-point reordering; with float64 models we expect agreement to a relative error of 1e-6 plus an absolute 1e-9.

This must hold:

- for a checkpoint saved on N GPUs (one rank per GPU) and loaded on M GPUs, where M is smaller than, equal to, or larger than N, including M = 1;
- for parameters whose sizes do not divide evenly by the number of ranks;
- for models with tied (shared) parameters, and with frozen parameters that the optimizer does not own;
- for checkpoints already on disk that the current, unmodified `save_fsdp_model`/`save_fsdp_optimizer` wrote.

After loading, each optimizer state tensor must be sharded and placed like its parameter: a DTensor with the same device mesh placements, the same local shard shape, the same dtype, and on the same GPU as the parameter shard (not left on the CPU).

Keep the public functions' signatures and the sharded on-disk format readable by `torch.distributed.checkpoint`. The repository is at `/workspace/accelerate` (sources under `src/`), with PyTorch (CUDA 12.8) installed. The machine has 4 NVIDIA GPUs and no network access; multi-rank jobs run with `torchrun`, one process per GPU, using the NCCL backend.
