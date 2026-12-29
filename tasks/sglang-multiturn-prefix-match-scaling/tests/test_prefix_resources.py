"""Resource-contract draft; Linux calibration is still required before release.

These checks observe allocations and retained objects, not calls to particular
private helpers. They do not claim HTTP or model-generation speedups.
"""
from array import array
import gc
import tracemalloc

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey


@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize('shared', [0, 8192])
def test_miss_does_not_allocate_for_unused_tail(page, shared):
    cache = RadixCache.create_simulated(page_size=page)
    for end in [*range(512, shared + 1, 512), shared + page]:
        cache.insert(InsertParams(key=RadixKey(array('q', range(end))),
                                  value=torch.arange(end, dtype=torch.int64)))
    peaks = []
    for length in (shared + 8192, 131072):
        query = array("q", range(length))
        query[shared] = -17
        params = MatchPrefixParams(key=RadixKey(query))
        call = lambda: cache.match_prefix(params)
        for _ in range(8):
            call()
        gc.collect()
        tracemalloc.start()
        initial, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        call()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak - initial)
        assert torch.equal(cache.match_prefix(params).device_indices, torch.arange(shared))
    # Growing the unused tail cannot induce corresponding query-tail storage.
    # The allowance is for fixed allocator noise, not a specific implementation.
    assert peaks[1] <= peaks[0] + 65536, peaks
