# Accelerate DeepSpeed FastFileWriter ZIP Checkpointing on Stock PyTorch

## Problem Statement

`FastCheckpointEngine.save` in `deepspeed/runtime/checkpoint_engine/fast_checkpoint_engine.py` currently delegates to `torch.save` through `FastFileWriter` (`deepspeed/io/fast_file_writer.py`). On stock PyTorch, writing ZIP checkpoints through the byte-stream `write` path is bottlenecked by serial host-side CRC32 computation, repeated Python stream buffering, and temporary full-tensor host copies. In addition, `FastFileWriter` currently calls the legacy `UtilsBuilder().load()` op (unavailable on CPU-only hosts) and opens target files without truncating stale trailing bytes when overwriting an existing longer checkpoint.

## Objective

Implement a high-throughput, bounded-memory `save(obj, use_zipfile=True)` fast path on DeepSpeed's checkpoint writers that runs on stock PyTorch with `FastFileWriter`'s configured DeepNVMe handle (`dnvme_handle`) and host staging buffer (`pinned_tensor`) without requiring a patched PyTorch build.

## Requirements

- **Public API compatibility:** Expose `BaseFileWriter.save(self, obj, use_zipfile=True)` defaulting to `torch.save`, implement `FastFileWriter.save(self, obj, use_zipfile=True)` while keeping the constructor backward-compatible and CPU-initializable without `UtilsBuilder`, and update `FastCheckpointEngine.save` to call `writer.save(state_dict, use_zipfile=self.serialization_enabled)`.
- **ZIP archive and tensor fidelity:** Written ZIP checkpoints must pass Python zipfile integrity verification (`testzip() is None`) with valid local headers, data descriptors, central directory entries, and exact CRC32 checksums, and round-trip through `torch.load(..., map_location="cpu", weights_only=True)` with exact bitwise tensor equality, dtypes, shapes, strides, zero-element tensors, shared-storage aliasing, nested reduced saves, and non-tensor metadata.
- **Fallback, truncation, and error handling:** Fall back cleanly to the base stream path when zipfile serialization is disabled, when the staging buffer is not on CPU, or when an object cannot use the fast path; truncate existing longer files on overwrite; raise RuntimeError if save is called after bytes were already written via write; support both double-buffered and single-buffered modes; preserve existing torch.save stream usage and writer statistics; handle unaligned trailing bytes; complete all writes before save returns; avoid file-descriptor leaks on close; and propagate async I/O handle errors without calling wait when idle.
- **Bounded memory and throughput:** Stream checkpoint payloads through the configured staging buffer and async I/O handle (`async_pwrite` and `wait`) without materializing a full-checkpoint host copy. Evaluation measures parent-timed wall-clock speedup over the unmodified baseline stream path across multi-hundred-MB randomized checkpoints under strict ZIP/CRC32, tensor-parity, and peak-RSS checks.
