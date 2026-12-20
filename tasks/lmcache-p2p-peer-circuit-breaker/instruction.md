# Skip Unresponsive P2P Cache Peers Between Non-Blocking Liveness Probes

## Problem

In LMCache's distributed P2P L2 tier (`lmcache/v1/distributed/p2p.py` and `lmcache/v1/distributed/l2_adapters/p2p_l2_adapter.py`), each remote peer cache server is accessed through a per-peer adapter (`PeerL2AdapterBase` and its subclasses such as `P2PL2Adapter` and `BorrowingPeerL2AdapterBase`) backed by `P2PClient` over gRPC.

When a peer becomes unreachable or stops answering lookup requests—either because the peer process is down (connection unavailable) or frozen (accepting connections without acknowledging lookups)—every L1 cache miss stalls waiting on that peer:

1. `P2PClient.p2p_lookup_and_lock` sends its gRPC call with `wait_for_ready=True` and no gRPC deadline. Against a down peer, lookups queue waiting for the connection and stall until the ~3 s acknowledgement timeout; once the peer later restarts or reconnects, all those queued lookups are delivered and acquire abandoned read locks on the peer's L1 until its read-lock TTL expires. Against a frozen peer, the gRPC call itself has no deadline and every lookup stalls for ~3 s.
2. `PeerL2AdapterBase` continues sending lookup RPCs to an unresponsive peer on every `submit_lookup_and_lock_task` call and unconditionally reports `"is_healthy": True` in `report_status()`.

## Requirements

Implement per-peer health tracking, fail-fast lookup RPC semantics, and non-blocking background liveness probing so unresponsive peers are skipped immediately until they recover:

### 1. Lookup vs. Result-Query RPC Semantics (`P2PClient`)
- `p2p_lookup_and_lock` must fail fast when the peer is not connected (do not wait for connection readiness) and must apply the ~3 s lookup RPC deadline on the gRPC call itself, so lookups do not queue behind a down peer or remain open indefinitely against a frozen peer.
- `p2p_query_lookup_results` must continue waiting for connection readiness (`wait_for_ready=True`) without a short RPC deadline. Queries are only sent after a peer has already acknowledged a lookup (and the peer hands out a lookup result once), so a brief disconnect should delay the query rather than dropping it and leaking peer read locks.

### 2. Per-Peer Unhealthy Marking and Immediate Skip (`PeerL2AdapterBase` and Subclasses)
- When a `p2p_lookup_and_lock` acknowledgement fails because the peer is down/disconnected (`MPServerUnavailableError`) or timed out at the lookup RPC deadline (`MPRequestError` with code `"DEADLINE_EXCEEDED"`), mark that peer unhealthy so `report_status()["is_healthy"]` reports `False`.
- Other acknowledgement errors returned by a reachable peer (such as `MPRequestError` with `"INTERNAL"`, `"INVALID_ARGUMENT"`, or `"UNAUTHENTICATED"`) must only fail that single lookup as a miss without marking the peer unhealthy or skipping subsequent lookups.
- Closing an adapter (`close()`) cancels in-flight RPCs; a cancelled acknowledgement resulting from adapter shutdown must neither mark the peer unhealthy nor treat shutdown as an outage.
- While a peer is marked unhealthy, `submit_lookup_and_lock_task` must:
  - Send no key-lookup RPC to that peer.
  - Immediately complete the task as a miss (so `query_lookup_and_lock_result` returns an all-zero `Bitmap` for the requested keys) and signal the lookup event fd (`get_lookup_and_lock_event_fd()`) right away without waiting for a peer reply or periodic timer pulse.
- Health state must be isolated per peer adapter: an unhealthy peer must never block, skip, or lose hits from healthy peers sharing the same `PrefetchController`.

### 3. Single-Flight Non-Blocking Liveness Probing and Recovery
- While a peer is marked unhealthy, incoming lookups trigger background liveness probing that no lookup request waits on (the triggering lookup itself still returns an immediate miss).
- At most one probe may be in flight at a time per peer: concurrent or subsequent lookups arriving while a probe is already pending must be skipped immediately without sending additional probes.
- The probe must interoperate with existing `P2PController` peers without requiring new server RPC methods (for example, an empty `P2PLookupAndLock` request with no keys) and must not acquire any read locks on the peer's L1.
- The probe must wait for connection readiness up to the ~3 s lookup RPC deadline so a down peer is probed at most roughly once per deadline and a restarted or thawed peer can answer promptly without waiting for a separate retry loop.
- If a probe fails, keep the peer marked unhealthy (`is_healthy` remains `False`) and allow a subsequent lookup to initiate a new probe (do not permanently disable the peer).
- Once a probe is acknowledged, clear the unhealthy mark (`report_status()["is_healthy"]` becomes `True`) so subsequent lookups resume normal key lookup, locking, and KV retrieval against the recovered peer.

### 4. Preserved Behavior
- Preserve normal lookup-and-lock, query-result polling and single-retry handling, `lookup_timeout_s` enforcement, load, unlock, store, and clean `close()` behavior for healthy peers across `PeerL2AdapterBase`, `P2PL2Adapter`, and `BorrowingPeerL2AdapterBase`.
- Avoid spamming repeated outage error logs for every subsequent failure or failed probe during a single continuous outage.
