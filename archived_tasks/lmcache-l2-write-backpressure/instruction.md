# Production Incident: L1 Eviction Starvation and OOM Under Slow L2 Writes

In LMCache's multiprocess distributed storage manager, we are hitting `OUT_OF_MEMORY` failures on `reserve_write` and prefetch allocations whenever L2 store backends fall behind L1 ingestion.

Profiling shows that asynchronous L2 store tasks acquire L1 read locks (`reserve_read`) on nearly every newly written chunk while waiting for slow or stalled L2 writes to complete. Because L1 eviction cannot reclaim read-locked entries, `L1EvictionController` fails to free its configured eviction target once L1 crosses `trigger_watermark`. As a result, L1 fills up with read-locked chunks and rejects new allocations even though eviction is enabled.

## Goal

Introduce in-flight L2 store backpressure so slow or stalled L2 writes cannot starve L1 eviction or trigger `OUT_OF_MEMORY`, while preserving normal L2 persistence, multi-adapter storage, prefetching, L1 deletions/rewrites, and clean shutdown:

- Bound in-flight L2 store read locks according to each L1 manager's effective eviction configuration so the configured eviction headroom remains reclaimable at the watermark (leaving stores unlimited when eviction is disabled or `"noop"`, and ensuring forward progress is never permanently wedged even under tight eviction ratios or stalled/failing L2 backends). Because L1 read locks expire after the manager's configured read TTL, in-flight backpressure accounting must stay consistent with lapsed read locks without double-releasing budget if a stalled L2 adapter completes late.
- Keep deferred writes unlocked and evictable in L1 until they are actually submitted to L2, without leaking read locks or silently dropping existing L1-to-L2 failure observability.
- Preserve existing external APIs, non-blocking `L1Manager` listener callback semantics, and KV data integrity.
