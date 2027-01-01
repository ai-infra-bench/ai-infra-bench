# Zero-Copy Indexed Transfer Preparation for the UCX Scatter-Gather Path

## Problem

When `nixlAgent::makeXferReq` prepares an indexed transfer for the UCX backend with scatter-gather list (SGL) offload enabled, the current implementation populates two intermediate descriptor lists on the request handle and then copies those lists again into UCX SGL arrays. At large descriptor counts (such as 1,024–4,096 non-merged blocks), this double materialization dominates `makeXferReq` CPU latency. In addition, the UCX thread-pool engine builds its SGL lazily during transfer posting rather than at preparation time, and `nixlMetaStrideDescList::find` probes from scratch at stride-run boundaries even when request indices advance sequentially.

## Objective

Eliminate intermediate descriptor-list materialization on the `makeXferReq` hot path for the UCX SGL backend, reducing request-preparation latency and end-to-end transfer time across single-worker and multi-worker UCX thread-pool configurations.

## Requirements

- **Direct zero-copy SGL preparation**: Stream resolved and merged index pairs from `nixlAgent::makeXferReq` directly into UCX SGL storage instead of materializing intermediate descriptor lists and copying them into SGL arrays.
- **UCX thread-pool preparation**: Build the SGL during transfer preparation rather than lazily inside transfer posting, bind per-worker remote keys cleanly across split worker chunks, and avoid creating composite multi-worker handles when the merged descriptor count is below `split_batch_size`.
- **Sequential stride-run lookup**: Accelerate `nixlMetaStrideDescList::find` when request indices advance sequentially across runs while preserving exact lookup for arbitrary scattered or reverse-ordered indices.
- **Compatibility and edge cases**:
  - Preserve public C++ ABI and behavior for `prepXferDlist`, `makeXferReq`, `createXferReq`, `postXferReq`, `getXferStatus`, `estimateXferCost`, `getXferTelemetry`, `getNotifs`, and `releaseXferReq` across both write and read operations.
  - Keep cost estimation and transfer telemetry (`totalBytes`, `descCount`) accurate on SGL-backed requests that bypass intermediate descriptor lists.
  - Preserve `NIXL_ERR_INVALID_PARAM` validation for empty, mismatched, negative, out-of-range, or length-mismatched index inputs, and keep gap bytes untouched on non-dense strided runs or when `skipDescMerge` is set.
  - Keep the standard list-based fallback path working for backends without raw-descriptor support and when UCX SGL offload is disabled (`NIXL_PLUGIN_UCX_SGL_ENABLE=0`).

## Build Environment

The repository at `/workspace/nixl` builds offline with Meson and Ninja (`-Ducx_path=/usr/local -Denable_plugins=UCX -Dbuild_tests=false -Dbuild_examples=false --buildtype=release --wrap-mode=nodownload`), with UCX SGL support enabled (`HAVE_UCX_SGL_API`) and CPU loopback transports available with no GPU or RDMA hardware. Place out-of-tree Meson build directories in `/tmp` so `/workspace/nixl` remains free of build artifacts.
