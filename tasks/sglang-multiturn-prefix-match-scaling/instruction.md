# Why does a cache hit get slower as the conversation grows?

Our agents send the whole conversation back to SGLang after every tool call. Late in a session, even a one-line tool result can be expensive. We can reproduce the CPU slowdown by replaying a prompt the Python radix cache already has in full. We still pay for it when the turn finishes.

There's another odd case. Take a request that stops matching after a few pages and append a long tool log. We reuse exactly the same KV slots, yet the lookup needs more temporary memory.

Please track this down and fix it in `/workspace/sglang`. You can reproduce both cases offline with the CPU cache simulator.

One thing to watch out for when reproducing this is that we often retry from an earlier turn while the original run is still in flight. The retry can get evicted before the original finishes. At that point the original should still see all its slots and be able to release its lock with the handle it got at the start.

The caller reuses token buffers immediately, so the cache can't hold on to them. We need the same longest reusable prefix, exact KV slots and write-back prefix length as before, even after the tree changes. Keep the existing behavior for EAGLE, paging, token limits, adapters, cache salts, recency, reset and disabled caching. The full history and generated-token behavior should stay intact.

The harder case is a worker that stays up all day. Dozens of sessions share a system prompt, but only a handful of their tool results fit in the KV pool. A busy session can still be using its history when another session comes back after a long pause. Once a slot has gone to someone else, the old request must never hit it. Keep the existing LRU behavior, and make sure draining the worker returns every slot exactly once.

There's one more problem when the pool fills up. We sometimes need just one page for the next tool result and lose an entire cached conversation to make room. Give the scheduler a way to ask for just enough space without changing what existing callers get.

For the Python radix cache's default LRU policy, support `cache.evict(params, exact=True)` with the usual eviction result. Round a positive token request up to a page, capped at what's actually evictable. A zero request or disabled cache should free nothing. Follow the usual victim order, including parents that become eligible along the way. If only part of the last victim is needed, give back its trailing pages and leave the rest reusable at its old recency. Reclaiming space doesn't count as a read. This applies to ordinary and EAGLE keys with KV events off. Calls without the flag must keep their current whole-segment behavior.

## How we'll check performance

For the long run we'll interleave 2,048 requests from 32 sessions without resetting the cache. At page size 1 the CPU pool has room for an 8,192-token shared prompt and eight 64-token continuations. We'll revisit recent entries, rotate which continuation is locked every 64 requests and evict as needed. With the pool full, live Python allocations measured by `tracemalloc` after garbage collection every 256 requests must stay within 1 MiB above the first checkpoint. This checks retained memory separately from the lookup peaks below.

Use one Torch thread. Compare median thread CPU time and wall time separately against an unmodified checkout in a separate process on the same machine. Leave setup, request preparation and result checks out of the timings.

- **Replay.** Build each history in 128 equal extensions. Measure full-hit lookup and write-back separately at page sizes 1 and 16. Warm up with 32 calls per case, then alternate short and long order over nine rounds of 100 calls. At 131,072 tokens each operation should take at most 3× its time at 8,192 tokens and 70% of its original long time. The short case must stay within 125% of its original time. Don't pad it.
- **Retries.** At page size 16, build a 32,768-token history in 64 equal extensions. Start four branches at different points inside segments in the second half of that history, all in the same namespace. Give each branch 16 turns in rotation. Each turn adds 512 tokens, looks up the extended prompt, writes it back and looks it up again. After one warmup run, time all 64 turns together on each of five fresh trees. The median must be at most 70% of the original.
- **Unused input.** At page sizes 16 and 64, grow a first-page miss from 8,192 to 131,072 tokens. Repeat from 16,384 to 131,072 tokens with a fixed 8,192-token hit ending at an existing segment boundary. In each case the increase in peak Python allocation traced during lookup must stay within 64 KiB.
