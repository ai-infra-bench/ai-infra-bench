# NVSHMEM Resharding Workload Packing and Communication Scheduling in Megatron-LM

## Problem

In `/workspace/Megatron-LM`, the NVSHMEM resharding planner under `megatron/core/resharding/nvshmem_copy_service/planning/` packs per-destination send requests into fixed-capacity batches (workload_packer.py: WorkloadPacker.pack_workloads and _pack_single_destination) and builds conflict-free synchronization schedules across all processing elements (communication_scheduler.py: CommunicationScheduler.build_schedule, _collect_all_batches, _assign_iterations, and _exchange_workload_summaries).

Under skewed and heterogeneous traffic, the unmodified planner creates excess batches and poorly balanced iterations. Closing a batch permanently on the first item that does not fit inflates batch counts on mixed-size destinations, and scheduling without batch byte sizes lets tiny transfers stall behind full 256 MiB transfers while inflating total synchronization rounds.

## Objective

Edit regular .py or .md files only under `megatron/core/resharding/nvshmem_copy_service/planning/` (no new symlinks and no edits outside that directory) to jointly improve WorkloadPacker and CommunicationScheduler. For each rank, the verifier runs WorkloadPacker().pack_workloads(...) and then invokes CommunicationScheduler().build_schedule(workloads_pe, my_pe=pe, n_pes=n_pes, group=group) across all n_pes ranks concurrently using a deterministic torch.distributed.all_gather_object shim that pickles payloads.

## Scoring and Hard Gates

Five hidden deterministic multi-PE workloads span skewed MoE expert resharding, asymmetric TP/PP fanout, bimodal small-and-elephant bipartite transfers, ring traffic with hotspots, and a 32-PE irregular hybrid pattern. Each non-empty iteration t costs barrier_bytes + max(b.total_size for b in iter t), summed across iterations. Each workload scores `clip((cost_base - cost_cand) / max(cost_base - cost_opt, 1e-9), 0.0, 1.0)` (deadzone <= 0.01 mapped to 0.0) against the unmodified baseline and a provable lower bound from per-PE and global half-duplex degree and byte floors; the final reward is the unweighted mean across all five workloads.

Any violation scores 0.0 with no rubric: unauthorized edits or symlinks, dropped or duplicated or modified SendRequest fields, invalid batch caps or totals (0 < len(tasks) <= MAX_TASKS_PER_BATCH, 0 < total_size <= MAX_SEGMENT_SIZE, exact size sum), mismatched scheduled batches, half-duplex PE conflicts, cross-rank disagreement on iterations or global_summaries, failed API probes, or median planning latency exceeding max(500.0 ms, 20x baseline).
