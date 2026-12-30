# Bounded-VRAM Pipelined GPU Fetch in TorchTitan's ModelStateDictTransport

## Context

In `torchtitan/rl/transport/model_state_dict.py`, `ModelStateDictTransport` transfers model weights from trainer ranks into generator ranks over `torch.distributed._transport`. Under `gpu_fetch` (`connect_generator_gpu` and `read_into`), the generator currently allocates two GPU staging buffers each sized to the entire largest load group.

For models with large parameter tables, embeddings, or wide layer groups, per-group staging causes unbounded GPU VRAM spikes (2x the largest load group per rank) during weight sync, threatening generator KV cache headroom. Whole-group transfers also prevent pipelining chunks within large groups or coalescing small groups into bounded buffers.

## Requirements

Refactor TorchTitan's gpu_fetch path so generator weight synchronization stays within a configurable per-buffer staging cap while overlapping asynchronous transport reads with GPU shard copies:

- Add `gpu_staging_nbytes: int = 1 * 1024 * 1024 * 1024` to `ModelStateDictTransport.Config` (raising ValueError if <= 0). Bound each registered staging buffer during a gpu_fetch load to at most gpu_staging_nbytes (and no larger than the largest packed chunk), using a small fixed number of buffers independent of group or chunk count (a single-chunk load allocates one buffer; an empty zero-byte load registers none). Keep cumulative GPU staging VRAM (including import or warmup allocations) and host staging memory bounded by O(gpu_staging_nbytes), rejecting even a single full-group staging buffer on oversized groups.
- Pack planned remote reads across load_groups in load order into 16-byte-aligned chunks within gpu_staging_nbytes, allowing chunks to span group boundaries. Split oversized reads without breaking atomic units: contiguous unpacked pieces split between elements, while packed/strided pieces split along dim-0 row boundaries (raising ValueError in connect_generator_gpu if an indivisible row exceeds gpu_staging_nbytes). Reconstruct every shard bit-identically (rtol=0, atol=0) across arbitrary dtypes, multi-trainer shardings, and DTensor or local destinations.
- Overlap asynchronous `read_batch(..., async_op=True, timeout=...)` transfers into one staging buffer with non-blocking GPU copies out of landed buffers and downstream work on the current stream, keeping upcoming chunks in flight across read_into calls within a pass without prefetching across pass boundaries. Preserve CUDA synchronization before first writes into new buffers, before reusing a staging buffer, and before unregistering buffers, using timeouts `_READ_TIMEOUT_BASE_S + chunk_nbytes / min_read_bytes_per_s`.
- Allocate and register staging buffers on demand at pass start and unregister/release them after the final load group completes. Validate load-group key order in read_into before mutating state (AssertionError on mismatch), leave in-flight buffers registered and poison the reader on transport failure (RuntimeError on subsequent read_into), and preserve close(), `cpu_prefetch`, and `ModelStateDictDeltaTransport` behavior without regression.

Once functional correctness, stream-race safety, and parent-monitored cumulative VRAM and host memory bounds pass under oversized groups, end-to-end pipelined GPU fetch throughput is scored continuously against the hardware roofline.
