# Cross-Slot Shared-Prefix Prompt Donation and Position-Ordered KV Cell Reads

## Symptom

In `llama-server`, concurrent requests sharing a long prompt prefix redundantly prefill the same tokens in separate slots. In addition, reusing KV cells freed by another slot breaks monotonic cell-index-to-position ordering; reading a single sequence's KV rows in physical cell order changes attention reduction order and perturbs greedy logits relative to an uncached run.

## Requirements

1. **Position-ordered single-sequence KV cell reads (`src/llama-kv-cells.h`)**:
   - Update `llama_kv_cells::get_seq_cells` so single-sequence slices return cell indices in ascending token-position order (skipping positions below `p_min` and padding with `-1`), handling dense out-of-order cells, gaps, duplicate positions, `p_min` filtering, and empty sequences.
   - Keep ascending physical cell order for multi-sequence union slices.

2. **Cross-slot shared-prefix prompt donation (`src/`, `tools/server/`)**:
   - Let a newly assigned slot wait for a busy donor slot running a compatible cached completion/infill task (matching LoRA adapters, non-stateless, non-parent/child) and share its KV prefix without duplicating cells.
   - Enable sharing only when safe: multi-slot (`n_parallel >= 2`), `--kv-unified`, active Flash Attention KV rows (target and draft), no `--context-shift`, no `--cache-reuse`, no sliding-window partial eviction, and compatible memory removal support.
   - Require at least 256 additional tokens over what the receiving slot already caches, preferring the longest prefix and breaking ties by donor progress.
   - For exact-copy / hybrid memories, split the donor's prompt batch at the shared boundary, fall back to a compatible donor checkpoint when past divergence, preserve one own token for prompt logits on exact-match prompts, and never split inside a media chunk.
   - Prevent KV-shift cache reuse on shared cells and wake waiting slots cleanly on donor completion, cancellation, or failure without leaks or deadlocks.
