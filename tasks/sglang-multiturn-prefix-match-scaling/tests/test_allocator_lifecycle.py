"""Use the genuine CPU slot allocator across cache lifecycle transitions."""
from array import array

import torch

from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey


def test_real_allocator_reclaims_slots_after_lookup_and_eviction():
    allocator = TokenToKVPoolAllocator(
        size=16, dtype=torch.int64, device="cpu", kvcache=None, need_sort=False,
    )
    cache = RadixCache(CacheInitParams(
        disable=False, req_to_token_pool=None,
        token_to_kv_pool_allocator=allocator, page_size=1,
    ))
    keys = [RadixKey(array("q", values)) for values in ([1, 2, 3, 4], [9, 8, 7, 6])]
    slots = [allocator.alloc(4), allocator.alloc(4)]
    for key, indices in zip(keys, slots):
        cache.insert(InsertParams(key=key, value=indices))
    assert allocator.available_size() == 8
    cache.match_prefix(MatchPrefixParams(key=keys[0]))
    assert cache.evict(EvictParams(num_tokens=4)).num_tokens_evicted == 4
    assert len(cache.match_prefix(MatchPrefixParams(key=keys[1])).device_indices) == 0
    result = cache.match_prefix(MatchPrefixParams(key=keys[0]))
    assert torch.equal(result.device_indices, slots[0])
    assert allocator.available_size() == 12
    cache.evict(EvictParams(num_tokens=4))
    assert allocator.available_size() == 16
    assert cache.evictable_size() == 0
