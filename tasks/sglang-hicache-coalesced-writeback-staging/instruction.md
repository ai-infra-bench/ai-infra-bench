# Accelerate SGLang HiCache Staged KV Write-Back over PCIe

## Problem

In SGLang's HiCache staged KV write-back path (`page_first` host layout with the `kernel` I/O backend), KV cache offloading gathers scattered GPU KV pages into contiguous GPU staging buffers and copies them from device to pinned host memory. On the current codebase under `/workspace/sglang`, write-back throughput is severely bottlenecked over PCIe, especially at small page sizes such as `page_size=1` and `page_size=16`:

1. After GPU relayout into the staging buffers, the host copy routines in `python/sglang/kernels/jit/csrc/kvcacheio/staged_write_back.cuh` issue one D2H copy per individual page even when consecutive staged pages map to contiguous host slots. For small page sizes, this produces thousands of tiny transfers whose launch overhead prevents saturating PCIe D2H bandwidth.
2. In `python/sglang/srt/mem_cache/pool_host/mha.py` and `python/sglang/srt/mem_cache/kv_cache_builder.py`, MHA `page_first` write-back staging is fixed to 64 pages per round regardless of page size. At `page_size=1`, each staging round handles only 64 tokens, fragmenting large prefix write-backs into hundreds of small rounds.

## Requirements

Optimize SGLang's HiCache staged KV write-back path while strictly preserving KV data integrity and bounded GPU scratch memory:

- **Coalesce contiguous host-page D2H transfers**: Merge consecutive staged pages whose destination host slots are contiguous into larger D2H transfers across the staged write-back copy paths. Never merge across non-contiguous, gapped, out-of-order, or descending host slot boundaries: every written K and V host page across all layers must remain bit-identical to its corresponding GPU device KV page, and every untouched or gap host page must remain completely unmodified.
- **Scale bounded MHA small-page staging**: Allow MHA `page_first` write-back staging rounds to scale up to 4096 tokens for small pages within a strict 64 MiB total K+V GPU scratch budget, while maintaining a minimum floor of 64 pages when host capacity permits so larger page sizes retain their chunking and wide models cannot over-allocate GPU scratch. Cap prepared staging (including pre-capture/post-capture KV sizing in `prepare_hicache_staging` and host pool construction in `MHATokenToKVPoolHost`) to the host pool's actual page capacity, including when fixed `--hicache-size` limits host pool pages below one staging round. Do not allocate or reserve staged write-back GPU scratch when device KV buffers have non-contiguous (strided) rows that bypass the staged write-back kernel.
- **Preserve HiCache correctness and stream ordering**: Maintain exact bit-for-bit write-back and `load_to_device_per_layer` round-trip accuracy across small and multi-token page sizes (`page_size=1`, `page_size=16`, and larger), contiguous ascending, gapped multi-run, descending, and permuted host orders, partial tail chunks spanning multiple staging rounds, `int32` and `int64` device indices, and existing `page_unified` and MLA staged write-back paths. All transfers must complete in standard CUDA stream order on the active stream before subsequent stream work or synchronization.

## Starting Points

Inspect `python/sglang/kernels/jit/csrc/kvcacheio/staged_write_back.cuh`, `python/sglang/kernels/ops/kvcache/hicache.py`, `python/sglang/srt/mem_cache/pool_host/mha.py`, `python/sglang/srt/mem_cache/pool_host/base.py`, and `python/sglang/srt/mem_cache/kv_cache_builder.py`.
