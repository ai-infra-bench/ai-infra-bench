# Permanent Scheduler Stalls and Wasted Prefills in V1 KV Admission and Async-Load Reservations

In vLLM's V1 scheduler and KV-cache manager (`/workspace/vllm`), production deployments using async KV loading (disaggregated P/D decode, KV offloading, and HiSparse host imports) hit silent permanent stalls (`Running: 0, Waiting: N`, with no errors raised), while deployments without async loading suffer repeated wasted prefills followed by immediate preemption.

When speculative decoding is enabled and the KV pool (either the GPU block pool or a HiSparse host pool) is sized for roughly one `max_model_len` sequence, async KV loads that can fit and finish are never admitted and permanently block every queued request behind them.

On models with sliding-window or chunked-local attention and long async KV loads—including workloads where concurrent requests share cached prefixes—the scheduler over-admits concurrent async loads, exhausting available blocks and wedging all requests in a permanent stall instead of holding later loads until earlier ones drain.

Without async KV loading, under tight KV memory with speculative decoding enabled, a prompt that barely fits in the pool is admitted, prefilled, and then immediately preempted when its first decode step runs.

Fix the V1 admission and reservation accounting so all of these workloads admit requests whenever they fit and drain cleanly to completion without stalls or unnecessary preemptions. Async KV loads must always ensure their full sequence fits beside existing in-flight reservations (even when `scheduler_reserve_full_isl` is disabled), while local non-async admissions and already-running requests must remain ungated by parked async-load reservations so they can run and yield via preemption rather than stranding imports.
