In LMCache MP, give trailing partial chunks (tails) saved by `lmcache.mp.save_unfull_chunk` their own local DRAM budget so they don’t displace full chunks and remain reusable under `skip_l1`.

Support `--unfull-chunk-l1-size-gb` (finite nonnegative fractional GiB) and `StorageManagerConfig.unfull_chunk_l1_size_in_bytes` (nonnegative integer). Zero or omission disables tail stores and probes only. For legacy and tagged DRAM, preserve `l1_manager_configs` order and append one `_unfull_chunks` pool when enabled. Reject that user tag at parse time even when disabled. Preserve unchanged `dataclasses.replace`.

Report the pool in status and aggregate usage. Match the first pool’s allocation mode, alignment and lock lifetimes. At 95% occupancy evict 5% of entries per pass (round down, minimum one), oldest unlocked first regardless of access, past locks or main eviction policy.

Ordinary writes use the first pool, tails only the extra pool. Mixed reservations must succeed independently without spill. Preserve duplicate handling, msgpack key identity, ownership and `is_l1_only`, independent commit/abort, deletion and space reuse. Keep tails local and full-chunk L2 offload, retention and reload working under default and `skip_l1` store and prefetch policies.

MP lookup must lock only the contiguous prefix plus its exact or longest eligible grid tail, including sub-chunk prompts. Preserve each reader’s data through pressure and reload; later lookups must reflect eviction. `free_lookup_locks` must respect retained ranges and other readers, including `extra_ranges` ending at earlier hits after a same-request retry. Last release makes objects deletable and removes temporary ones automatically.

Scope: Python MP server and distributed storage using existing LMCache-driven transfer conventions and CPU primitives. No connector, accelerator, P2P, shared-memory, non-DRAM or external service changes required.
