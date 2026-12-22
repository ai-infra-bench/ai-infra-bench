# Drop Late Disaggregation `TransferInfo` for Cleared Rooms

In SGLang prefill-decode (PD) disaggregation, a decode `TransferInfo` message can arrive on the prefill bootstrap thread after `CommonKVSender.clear()` has already retired the corresponding `bootstrap_room` (e.g., after a bootstrap timeout, request abort, or completed transfer). Currently, this late arrival resurrects the cleared room in `request_status` (including `PPConsensusStore` under pipeline parallelism), `transfer_infos`, and `req_to_decode_prefix_len`.

This causes three production failures:

1. **Permanent orphan state leak**: the retired sender has exited and never cleans up the resurrected entries.
2. **Stale metadata on room reuse**: a room resurrected as `KVPoll.WaitingForInput` before reuse retains `WaitingForInput` under monotonic `max()` status updates when reopened with `KVPoll.Bootstrapping`, exposing stale decode metadata and `decode_prefix_len`.
3. **Ghost PP stage state**: the resurrected status replicates back to PP rank 0 through `PPConsensusStore`.

## Requirements

Fix the disaggregation room lifecycle across `common`, `mooncake`, `mori`, and `nixl` (`python/sglang/srt/disaggregation/`) with these guarantees:

- Keep the wire protocol unchanged.
- Drop late single-peer and multi-peer (`required_dst_info_num > 1`) `TransferInfo` for cleared rooms without leaving partial entries in `transfer_infos`, `req_to_decode_prefix_len`, or `request_status` (including `PPConsensusStore`).
- Preserve legitimate pre-sender metadata arrival (`None -> KVPoll.WaitingForInput` before `CommonKVSender.__init__`).
- Allow explicit room reuse via `update_status(room, KVPoll.Bootstrapping)` to reopen a cleared room and accept fresh `TransferInfo`.
- Preserve Mooncake's `pp_local_result_last_stage_layers` ordering (`pp_local_result_key(room)` before `KVPoll.WaitingForInput`).
- Keep cleared-room tracking memory bounded and ensure concurrent `clear()`, `_on_transfer()`, and status updates are race-free and deadlock-free.
