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
    indices = result.device_indices.tolist()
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
    assert len(cache.match_prefix(params).device_indices) == 48
    query[0] = -123
    assert len(cache.match_prefix(params).device_indices) == 0
    query[0] = 0
    assert len(cache.match_prefix(params).device_indices) == 48
    cache.reset()
    assert len(cache.match_prefix(params).device_indices) == 0
    put(cache, tokens, list(range(700, 749)))
    result = cache.match_prefix(params)
    assert result.device_indices.tolist() == list(range(700, 748))


@pytest.mark.parametrize('eagle', [False, True])
def test_locked_branch_survives_split_and_sibling_eviction(eagle):
    cache, allocator = make_cache(16, eagle)
    original = list(range(96 + int(eagle)))
    fork = original[:48 + int(eagle)] + list(range(300, 348))
    slots = list(range(96))
    sibling = list(range(128, 176))
    put(cache, original, slots)
    locked, _ = lookup(cache, original)
    cache.inc_lock_ref(locked.last_device_node)
    assert lookup(cache, fork)[1] == slots[:48]
    assert put(cache, fork, slots[:48] + sibling).prefix_len == 48
    assert cache.protected_size() == 96
    cache.evict(EvictParams(num_tokens=144))
    assert sorted(allocator.freed) == sibling
    assert lookup(cache, original)[1] == slots
    assert lookup(cache, fork)[1] == slots[:48]
    cache.dec_lock_ref(locked.last_device_node)
    cache.evict(EvictParams(num_tokens=144))
    assert sorted(allocator.freed) == slots + sibling
    assert cache.total_size() == 0


@pytest.mark.parametrize('page', [1, 4, 16])
@pytest.mark.parametrize('eagle', [False, True])
def test_exact_eviction(page, eagle):
    cache, allocator = make_cache(page, eagle)
    p = page
    shared = list(range(4 * p + int(eagle)))
    left = shared + [101] * (5 * p)
    right = shared + [102] * (3 * p)
    a = list(range(9 * p))
    b = a[:4 * p] + list(range(20 * p, 23 * p))

    def reclaim(request, released):
        before = cache.total_size()
        start = len(allocator.freed)
        result = cache.evict(EvictParams(num_tokens=request), exact=True)
        assert result.num_tokens_evicted == len(released)
        assert sorted(allocator.freed[start:]) == sorted(released)
        assert cache.total_size() == before - len(released)
        assert cache.evictable_size() + cache.protected_size() == cache.total_size()

    put(cache, left, a, 'adapter', 'tenant')
    put(cache, right, b, 'adapter', 'tenant')
    reclaim(0, [])
    reclaim(1, a[-p:])
    # No intervening read. The retained portion must still be oldest.
    reclaim(p + 1, a[-3 * p:-p])
    assert lookup(cache, left, adapter='adapter', salt='tenant')[1] == a[:-3 * p]
    assert lookup(cache, left, adapter='adapter', salt='other')[1] == []
    result, hit = lookup(cache, right, adapter='adapter', salt='tenant')
    assert hit == b
    cache.inc_lock_ref(result.last_device_node)
    assert cache.protected_size() == len(b)
    # Refill the missing suffix with different slots, then exhaust unlocked KV.
    fresh = a[:-3 * p] + list(range(30 * p, 33 * p))
    assert put(cache, left, fresh, 'adapter', 'tenant').prefix_len == 6 * p
    assert lookup(cache, left, adapter='adapter', salt='tenant')[1] == fresh
    reclaim(99 * p, fresh[4 * p:])
    reclaim(1, [])
    assert lookup(cache, right, adapter='adapter', salt='tenant')[1] == b
    cache.dec_lock_ref(result.last_device_node)
    # Exhaust the suffix and trim a newly exposed parent in the same call.
    reclaim(3 * p + 1, b[3 * p:])
    assert lookup(cache, right, adapter='adapter', salt='tenant')[1] == b[:3 * p]
    reclaim(99 * p, b[:3 * p])
    assert len(allocator.freed) == len(set(allocator.freed))
    assert cache.total_size() == 0
    disabled, pool = make_cache(page, eagle, disabled=True)
    assert disabled.evict(EvictParams(num_tokens=1), exact=True).num_tokens_evicted == 0
    assert not pool.freed


def test_allocation_shortfall_preserves_history():
    from sglang.srt.mem_cache.common import evict_from_tree_cache

    class Pool(SlotAllocator):
        def available_size(self):
            return 8 + len(self.freed)

    for eagle in (False, True):
        pool = Pool(4)
        cache = RadixCache(CacheInitParams(
            disable=False, req_to_token_pool=None, token_to_kv_pool_allocator=pool,
            page_size=4, is_eagle=eagle,
        ))
        tokens = list(range(24 + int(eagle)))
        slots = list(range(4, 28))
        put(cache, tokens, slots)
        evict_from_tree_cache(cache, 8)
        evict_from_tree_cache(cache, 33)
        assert not pool.freed
        evict_from_tree_cache(cache, 13)
        assert sorted(pool.freed) == slots[-8:]
        assert lookup(cache, tokens)[1] == slots[:-8]
        evict_from_tree_cache(cache, 16)
        assert len(pool.freed) == 8
        evict_from_tree_cache(cache, 32)
        assert sorted(pool.freed) == slots
        assert cache.total_size() == 0


def test_recency_locking_and_eviction():
    cache, allocator = make_cache(4)
    sequences = [list(range(start, start + 8)) for start in (100, 200, 300)]
    for tokens in sequences:
        put(cache, tokens, tokens)
    lookup(cache, sequences[0])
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
def test_short_lookup_does_not_refresh_cached_prefix(eagle):
    cache, allocator = make_cache(4, eagle)
    a, b = list(range(9)), list(range(100, 109))
    put(cache, a, list(range(8)))
    put(cache, b, list(range(100, 108)))
    # Fewer than four logical units cannot match a reusable page.
    lookup(cache, a[:3 + int(eagle)])
    cache.evict(EvictParams(num_tokens=4))
    assert set(allocator.freed) == set(range(8))
    assert lookup(cache, a)[1] == []
    assert lookup(cache, b)[1] == list(range(100, 108))


@pytest.mark.parametrize("eagle", [False, True])
def test_disabled_and_reset(eagle):
    cache, _ = make_cache(4, eagle, disabled=True)
    put(cache, list(range(33)), list(range(33)))
    assert lookup(cache, list(range(33)))[1] == []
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
        assert len(result.device_indices) == 1024
    del query
    gc.collect()
    assert all(ref() is None for ref in references)


@pytest.mark.parametrize("page", [1, 4, 16])
@pytest.mark.parametrize("eagle", [False, True])
def test_multiturn_insert_extends_and_splits(page, eagle):
    cache, allocator = make_cache(page, eagle)
    rng = random.Random(4417)
    extra = int(eagle)
    tokens = [rng.randrange(10000) for _ in range(40 * page + extra)]
    slots = list(range(20000, 20000 + 40 * page))
    previous = 0
    for end in (3 * page, 7 * page, 20 * page, 40 * page):
        result = put(cache, tokens[:end + extra], slots[:end])
        assert result.prefix_len == previous
        previous = end
    assert cache.total_size() == 40 * page
    # A finished turn re-inserts its whole prompt, here with an incomplete page.
    for end in (40 * page, 40 * page - 1):
        result = put(cache, tokens[:end + extra], slots[:end])
        assert result.prefix_len == end // page * page
        assert cache.total_size() == 40 * page

    # Diverge inside a stored segment, so insertion must split it.
    divergence = 12 * page + page // 2
    branch = tokens.copy()
    branch[divergence] = -5
    shared = max(0, divergence - extra) // page * page
    branch_slots = slots[:shared] + list(range(30000, 30000 + 40 * page - shared))
    result = put(cache, branch, branch_slots)
    assert result.prefix_len == shared
    assert cache.total_size() == 80 * page - shared
    assert lookup(cache, tokens)[1] == slots
    assert lookup(cache, branch)[1] == branch_slots
    assert lookup(cache, branch[:divergence])[1] == slots[:shared]

    cache.evict(EvictParams(num_tokens=10 ** 6))
    assert sorted(allocator.freed) == sorted(set(slots) | set(branch_slots))
    assert cache.total_size() == 0


@pytest.mark.parametrize("page", [1, 4])
@pytest.mark.parametrize("eagle", [False, True])
def test_inserted_keys_do_not_alias_caller_buffers(page, eagle):
    import gc
    import weakref

    cache, _ = make_cache(page, eagle)
    extra = int(eagle)
    tokens = list(range(1000, 1000 + 32 * page + extra))
    slots = list(range(32 * page))
    references = []
    for end in (8 * page, 20 * page, 32 * page):
        # The caller's buffer runs past the key's raw-token limit.
        buffer = array("q", tokens[:end + extra] + [-1] * (3 * page))
        references.append(weakref.ref(buffer))
        result = cache.insert(InsertParams(
            key=RadixKey(buffer, limit=end + extra),
            value=torch.tensor(slots[:end], dtype=torch.int64),
        ))
        assert result.prefix_len == (end - 12 * page if end > 8 * page else 0)
        # Callers may reuse a request buffer as soon as insertion returns.
        for index in range(len(buffer)):
            buffer[index] = -7
    del buffer
    gc.collect()
    assert all(ref() is None for ref in references)
    assert cache.total_size() == 32 * page
    assert lookup(cache, tokens)[1] == slots
    assert lookup(cache, tokens + [-1] * (3 * page))[1] == slots
    assert lookup(cache, [-7] * len(tokens))[1] == []
