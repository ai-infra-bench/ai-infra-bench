# Why does a cache hit get slower as the conversation grows?

Our agents send the whole conversation back to SGLang after every tool call. Late in a session, even a one-line tool result can be expensive. We can reproduce the CPU slowdown by replaying a prompt the Python radix cache already has in full. We still pay for it when the turn finishes.

There's another odd case. Take a request that stops matching after a few pages and append a long tool log. We reuse exactly the same KV slots, yet the lookup needs more temporary memory.

Please track this down and fix it in `/workspace/sglang`. You can reproduce both cases offline with the CPU cache simulator.

One thing to watch out for when reproducing this is that we often retry from an earlier turn while the original run is still in flight. The retry can get evicted before the original finishes. At that point the original should still see all its slots and be able to release its lock with the handle it got at the start.

The caller reuses token buffers immediately, so the cache can't hold on to them. We need the same longest reusable prefix, exact KV slots and write-back prefix length as before, even after the tree changes. Keep the existing behavior for EAGLE, paging, token limits, adapters, cache salts, recency, reset and disabled caching. The full history and generated-token behavior should stay intact.

## How we'll check performance

Use one Torch thread. Compare median thread CPU time and wall time separately against an unmodified checkout in a separate process on the same machine. Leave setup, request preparation and result checks out of the timings.

- **Replay.** Build each history in 128 equal extensions. Measure full-hit lookup and write-back separately at page sizes 1 and 16. Warm up with 32 calls per case, then alternate short and long order over nine rounds of 100 calls. At 131,072 tokens each operation should take at most 3× its time at 8,192 tokens and 70% of its original long time. The short case must stay within 125% of its original time. Don't pad it.
- **Retries.** At page size 16, build a 32,768-token history in 64 equal extensions. Start four branches at different points inside segments in the second half of that history, all in the same namespace. Give each branch 16 turns in rotation. Each turn adds 512 tokens, looks up the extended prompt, writes it back and looks it up again. After one warmup run, time all 64 turns together on each of five fresh trees. The median must be at most 70% of the original.
- **Unused input.** At page sizes 16 and 64, grow a first-page miss from 8,192 to 131,072 tokens. Repeat from 16,384 to 131,072 tokens with a fixed 8,192-token hit ending at an existing segment boundary. In each case the increase in peak Python allocation traced during lookup must stay within 64 KiB.
