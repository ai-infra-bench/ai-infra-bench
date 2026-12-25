# A retry that never ran cost us the next cache hit

Two agents pick up the same conversation. One is still processing a long tool result in chunks when the other retries an earlier turn. The retry doesn't fit in the batch, so we try again with a smaller one. Why are we suddenly recomputing history that was warm a moment ago?

We also see this on quiet workers. By the end of a long session, even a one-line tool response is expensive. Replaying a fully cached prompt takes longer both on lookup and at write-back. And if we append a big log after the point where a request stops matching, temporary memory goes up even though we reuse exactly the same slots.

Please fix this in `/workspace/sglang`. You can reproduce it offline on CPU with SGLang's Python radix cache, the standard KV pool, default LRU and KV events off.

When the scheduler tries a batch that can't fit even after eviction, it should leave the cache alone. Otherwise make room for the shortfall, rounded up to whole pages. Whether the retry finishes or gets cancelled, the original request should resume on its own slots. Once both finish, we should be able to drain the worker and get every slot back exactly once.

We also need to trim idle history on demand. For `cache.evict(params, exact=True)`, free as much of the page-rounded request as is evictable and return the usual result. Keep the old behavior for direct calls without the flag. In both paths, respect locks and LRU order. Trim from the tail and keep the remaining prefix at its original recency.

Keep the full history and existing cache semantics, including EAGLE, page boundaries, token limits and tenant isolation. Callers reuse their buffers immediately. A hit must still return the longest valid prefix and its exact KV slots, even after slots change hands.

## Performance budget

Compare median CPU and elapsed time separately on one Torch thread, excluding setup and checks. For full hits across 128 extensions at page sizes 1 and 16, lookup and write-back at 128K must each take at most 3× their 8K time and 70% of the original 128K time. Keep 8K within 125% of baseline without padding. Interleaved retries branching from a 32K history should also take at most 70% of baseline.

At page sizes 16 and 64, extending an unused tail to a 128K prompt should add at most 64 KiB of peak Python allocation, whether the hit is empty or 8K. With a full, fixed-size pool serving 32 sessions over 2,048 requests, live Python allocations after GC should stay within 1 MiB of the warmed-up level.
