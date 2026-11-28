"""Behavioral contract using the candidate's real cache, with no module stubs.

Performance is checked separately by the scaling/allocation workloads and the
isolated frozen-base comparison supervised by test.sh.
"""
from array import array
import random

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams, InsertParams, MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey


class SlotAllocator:
    """Only the backing KV memory is substituted, not cache policy or matching."""
    device = torch.device("cpu")

    def __init__(self, page_size):
        self.page_size = page_size
        self.freed = []

    def free_segment(self, indices, *, start_pos=0):
        self.freed.extend(indices.tolist())


def make_cache(page=1, eagle=False, disabled=False):
    allocator = SlotAllocator(page)
    cache = RadixCache(CacheInitParams(
        disable=disabled,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=allocator,
        page_size=page,
        is_eagle=eagle,
    ))
    return cache, allocator


def put(cache, tokens, slots, adapter=None, salt=None):
    return cache.insert(InsertParams(
        key=RadixKey(array("q", tokens), extra_key=adapter, cache_salt=salt),
        value=torch.tensor(slots, dtype=torch.int64),
    ))


def lookup(cache, tokens, *, limit=None, adapter=None, salt=None):
    result = cache.match_prefix(MatchPrefixParams(key=RadixKey(
        array("q", tokens), limit=limit, extra_key=adapter, cache_salt=salt,
    )))
    indices = cache.path_device_indices(result.last_device_node).tolist()
    assert result.device_prefix_len == len(indices)
    return result, indices


@pytest.mark.parametrize("page", [1, 4, 16, 64])
@pytest.mark.parametrize("eagle", [False, True])
def test_multiturn_prefixes_and_partial_pages(page, eagle):
    cache, _ = make_cache(page, eagle)
    rng = random.Random(702)
    tokens = [rng.randrange(10000) for _ in range(12 * page + int(eagle))]
    slots = list(range(11000, 11000 + 12 * page))
    for end in (2 * page, 5 * page, 12 * page):
        put(cache, tokens[:end + int(eagle)], slots[:end])
    for end in range(len(tokens) + 1):
        expected = max(0, end - int(eagle)) // page * page
        for capped in (False, True):
            _, actual = lookup(cache, tokens if capped else tokens[:end],
                               limit=end if capped else None)
            assert actual == slots[:expected]
    for offset in range(len(tokens)):
        changed = tokens.copy()
        changed[offset] = -9
        expected = max(0, offset - int(eagle)) // page * page
        _, actual = lookup(cache, changed)
        assert actual == slots[:expected]
    _, actual = lookup(cache, tokens)
    assert actual == slots


@pytest.mark.parametrize("eagle", [False, True])
def test_interleaved_namespaces_and_mutable_queries(eagle):
    cache, _ = make_cache(4, eagle)
    tokens = list(range(49))
    namespaces = [(None, None), ("adapter-a", None), (None, "salt-a"),
                  ("adapter-a", "salt-a"), ("adapter-a", "salt-b")]
    for i, (adapter, salt) in enumerate(namespaces):
        for n in (8, 24, 48):
            put(cache, tokens[:n + int(eagle)], list(range(i * 100, i * 100 + n)),
                adapter, salt)
    for i, (adapter, salt) in reversed(list(enumerate(namespaces))):
        _, actual = lookup(cache, tokens, adapter=adapter, salt=salt)
        assert actual == list(range(i * 100, i * 100 + 48))
    assert lookup(cache, tokens, adapter="unseen")[1] == []
    assert lookup(cache, tokens, salt="unseen")[1] == []
    query = array("q", tokens)
    params = MatchPrefixParams(key=RadixKey(query))
    assert cache.match_prefix(params).device_prefix_len == 48
    query[0] = -123
    assert cache.match_prefix(params).device_prefix_len == 0
    query[0] = 0
    assert cache.match_prefix(params).device_prefix_len == 48
    cache.reset()
    assert cache.match_prefix(params).device_prefix_len == 0
    put(cache, tokens, list(range(700, 749)))
    result = cache.match_prefix(params)
    assert cache.path_device_indices(result.last_device_node).tolist() == list(range(700, 748))


@pytest.mark.parametrize("operation", ["match", "touch"])
def test_recency_locking_and_eviction(operation):
    cache, allocator = make_cache(4)
    sequences = [list(range(start, start + 8)) for start in (100, 200, 300)]
    for tokens in sequences:
        put(cache, tokens, tokens)
    if operation == "match":
        lookup(cache, sequences[0])
    else:
        cache.touch_prefix(RadixKey(array("q", sequences[0])))
    cache.evict(EvictParams(num_tokens=4))
    assert set(allocator.freed) == set(sequences[1])
    assert lookup(cache, sequences[1])[1] == []
    result, actual = lookup(cache, sequences[0])
    assert actual == sequences[0]
    cache.inc_lock_ref(result.last_device_node)
    assert cache.protected_size() == 8
    cache.evict(EvictParams(num_tokens=100))
    assert lookup(cache, sequences[0])[1] == sequences[0]
    assert lookup(cache, sequences[2])[1] == []
    cache.dec_lock_ref(result.last_device_node)
    assert cache.protected_size() == 0
    cache.evict(EvictParams(num_tokens=100))
    assert lookup(cache, sequences[0])[1] == []
    assert len(allocator.freed) == len(set(allocator.freed)) == 24


@pytest.mark.parametrize("eagle", [False, True])
def test_short_touch_does_not_refresh_cached_prefix(eagle):
    cache, allocator = make_cache(4, eagle)
    a, b = list(range(9)), list(range(100, 109))
    put(cache, a, list(range(8)))
    put(cache, b, list(range(100, 108)))
    # Fewer than four logical units cannot match a reusable page.
    cache.touch_prefix(RadixKey(array("q", a[:3 + int(eagle)])))
    cache.evict(EvictParams(num_tokens=4))
    assert set(allocator.freed) == set(range(8))
    assert lookup(cache, a)[1] == []
    assert lookup(cache, b)[1] == list(range(100, 108))


@pytest.mark.parametrize("eagle", [False, True])
def test_disabled_and_reset(eagle):
    cache, _ = make_cache(4, eagle, disabled=True)
    put(cache, list(range(33)), list(range(33)))
    assert lookup(cache, list(range(33)))[1] == []
    cache.touch_prefix(RadixKey(array("q", range(33))))
    assert cache.total_size() == 0
    cache.reset()
    assert lookup(cache, [])[1] == []


def test_query_buffers_are_not_retained():
    import gc
    import weakref

    cache, _ = make_cache(16)
    tokens = array("q", range(1024))
    put(cache, tokens, list(range(1024)))
    references = []
    for n in range(80):
        query = array("q", tokens)
        references.append(weakref.ref(query))
        result = cache.match_prefix(MatchPrefixParams(key=RadixKey(query)))
        assert result.device_prefix_len == 1024
        cache.touch_prefix(RadixKey(query))
    del query
    gc.collect()
    assert all(ref() is None for ref in references)
