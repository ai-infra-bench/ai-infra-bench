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


@pytest.mark.parametrize("operation", ["match", "touch"])
@pytest.mark.parametrize("page", [16, 64])
def test_first_page_miss_does_not_allocate_for_unused_tail(operation, page):
    cache = RadixCache.create_simulated(page_size=page)
    cache.insert(InsertParams(key=RadixKey(array("q", range(page))),
                              value=torch.arange(page, dtype=torch.int64)))
    peaks = []
    for length in (8192, 131072):
        query = array("q", range(length))
        query[0] = -17
        params = MatchPrefixParams(key=RadixKey(query, limit=length - 1))
        call = (lambda: cache.match_prefix(params)) if operation == "match" else (
            lambda: cache.touch_prefix(params.key)
        )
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
        assert cache.match_prefix(params).device_prefix_len == 0
    # 983,040 extra input bytes cannot induce corresponding query-tail storage.
    # The allowance is for fixed allocator noise, not a specific implementation.
    assert peaks[1] <= peaks[0] + 65536, peaks
