# Client-Computed Chunk-Hash Wire Protocol for LMCache Multiprocess

## Problem

In LMCache's multiprocess control plane (`/workspace/LMCache`, base commit `5531040e89cae6e7d887aaa5e2220e250fbd843c`), every lookup, lock release, and worker transfer packs and transmits the full prompt prefix in `IPCCacheServerKey.token_bytes`, and the server decodes and re-hashes complete chunks with BLAKE3. On long-context multi-turn conversations and tensor-parallel deployments, repeatedly packing, serializing, and hashing unchanged prefixes dominates control-plane latency and IPC bandwidth.

## Public Contract

Add opt-in client-computed rolling BLAKE3 chunk-hash support without regressing the legacy token-prefix path.

In `lmcache.v1.common.custom_types`, export `CHUNK_HASH_BYTES` (32) and add a defaulted `chunk_hashes` bytes field to `IPCCacheServerKey` (wire-compatible when omitted), plus `from_chunk_hashes()`, `check_chunk_hash_count(chunk_size)`, and `split_chunk_hashes()`. Have `num_tokens` return `end` for chunk-hash keys, keep `chunk_hashes` in `no_worker_id_version()`, and return False from `has_unfull_chunk(chunk_size)` when chunk hashes are populated.

In `lmcache.v1.client.chunk_hashes`, implement `lmcache_chunk_hashes(token_ids, chunk_size, prev=None)` for concatenated rolling BLAKE3 chunk hashes (re-exported from `lmcache.integration.atom`), and a thread-safe LRU-bounded `ChunkHashCache(chunk_size, max_requests=1024)` with hashes(request_id, token_ids, end) and drop(request_id).

On the server, add `TokenHasher.client_chunk_hashes(key)`, `Session.update_from_key(key)` (hash-only and mixed token/hash sessions without rehashing prior chunks), and `check_chunk_hash_key(ctx, key)` in `lmcache.v1.multiprocess.engine_context`. Wire chunk-hash keys through MPCacheServerContext.resolve_obj_keys, LookupModule lookup/lock-release/unfull-chunk paths, resolve_prefetched_obj_keys, and blend prefix lookup.

In `lmcache.integration.atom.multi_process_adapter`, add optional chunk_hashes to `AtomMPTransferSpec`, set ACCEPTS_CALLER_CHUNK_HASHES = True on `AtomMPSchedulerAdapter` and `AtomMPWorkerAdapter`, and add client_chunk_hashes=False to both constructors so adapters emit chunk-hash keys via incremental caching or validated caller hashes and drop state on end_session.

## Invariants and Evaluation

Hashes and resolved ObjectKey sets must match the BLAKE3 server hasher bit-for-bit across multi-turn growth, prefix divergence, multi-rank resolution, and partial tails (floored to complete chunks). Raise ValueError on keys with both token bytes and chunk hashes, non-32-byte hash lengths, hash counts disagreeing with end // chunk_size for registered models, non-blake3 server hashers, active EventType.MP_TOKENS subscribers, or caller hashes supplied when client_chunk_hashes is disabled. Client caching must stay memory-bounded under high-cardinality churn.

Verification runs real LMCache adapters, msgspec over ZMQ, and server resolution on randomized multi-rank multi-turn and shared-prefix workloads. Any correctness, invariant, anti-tampering, or memory-bound failure scores 0.0; passing solutions earn a continuous [0.0, 1.0] score multiplicatively coupling wall-clock speedup over the token baseline with wire-payload reduction.
