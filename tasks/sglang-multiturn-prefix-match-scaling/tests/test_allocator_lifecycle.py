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

    # Recycle only the last three slots into a different session. The
    # original request must lose the suffix even after those slots are live.
    original = allocator.alloc(16)
    prompt = RadixKey(array('q', range(16)))
    cache.insert(InsertParams(key=prompt, value=original.clone()))
    assert cache.evict(EvictParams(num_tokens=3), exact=True).num_tokens_evicted == 3
    assert allocator.available_size() == 3
    reused = allocator.alloc(3)
    assert sorted(reused.tolist()) == sorted(original[-3:].tolist())
    other = RadixKey(array('q', [71, 72, 73]))
    cache.insert(InsertParams(key=other, value=reused.clone()))
    assert torch.equal(cache.match_prefix(MatchPrefixParams(key=prompt)).device_indices, original[:-3])
    assert torch.equal(cache.match_prefix(MatchPrefixParams(key=other)).device_indices, reused)
    assert cache.evict(EvictParams(num_tokens=16)).num_tokens_evicted == 16
    assert torch.equal(allocator.alloc(16).sort().values, original.sort().values)


def test_retry_under_pressure(monkeypatch):
    from types import SimpleNamespace
    from sglang.srt import runtime_context
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache import common
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.sampling.sampling_params import SamplingParams

    # Only supply the two serving settings normally published at server boot.
    monkeypatch.setattr(runtime_context.get_context(), '_config_bags', {
        'serving': SimpleNamespace(strip_thinking_cache=False),
        'spec': SimpleNamespace(speculative_algorithm=None),
    })
    for cancel in (False, True):
        rows = ReqToTokenPool(size=2, max_context_len=64, device='cpu', enable_memory_saver=False)
        pool = TokenToKVPoolAllocator(size=32, dtype=torch.int64, device='cpu',
                                      kvcache=None, need_sort=False)
        cache = RadixCache(CacheInitParams(disable=False, req_to_token_pool=rows,
                           token_to_kv_pool_allocator=pool, page_size=1))
        history = array('q', range(30))
        saved = pool.alloc(30)
        cache.insert(InsertParams(key=RadixKey(history[:]), value=saved.clone()))

        def lookup(ids):
            return cache.match_prefix(MatchPrefixParams(key=RadixKey(ids[:])))

        def admit(name, ids):
            req = Req(name, '', ids, SamplingParams())
            req.full_untruncated_fill_ids = ids[:]
            hit = lookup(ids)
            req.prefix_indices = hit.device_indices
            req.last_node = hit.last_device_node
            req.kv.cache_protected_len = len(req.prefix_indices)
            cache.inc_lock_ref(req.last_node)
            row, = rows.alloc([req])
            rows.write((row, slice(0, len(req.prefix_indices))), req.prefix_indices)
            return req

        def extend(req, end):
            start = len(req.prefix_indices)
            common.evict_from_tree_cache(cache, end - start)
            slots = pool.alloc(end - start)
            assert slots is not None
            rows.write((req.kv.req_pool_idx, slice(start, end)), slots)
            req.set_extend_range(start, end)
            req.kv.kv_committed_len = req.kv.kv_allocated_len = end
            return slots

        original = admit('original', history[:12] + array('q', [101] * 6))
        first = extend(original, 14)
        common.maybe_cache_unfinished_req(original, cache, chunked=True)
        protected = torch.cat((saved[:12], first))
        assert torch.equal(original.prefix_indices, protected)
        assert cache.protected_size() == 14
        retry = admit('retry', history[:12] + array('q', [102] * 7))
        # Only the 18-token cold suffix can move. A failed admission must
        # leave it available for the next attempt, without touching the locks.
        common.evict_from_tree_cache(cache, 19)
        assert pool.available_size() == 0
        assert torch.equal(lookup(history).device_indices, saved)
        branch = extend(retry, 19)
        assert pool.available_size() == 0
        assert sorted(branch.tolist()) == sorted(saved[23:].tolist())
        assert torch.equal(lookup(history).device_indices, saved[:23])
        assert torch.equal(rows.req_to_token[original.kv.req_pool_idx, :14], protected)
        common.release_kv_cache(retry, cache, is_insert=not cancel)
        assert not retry.kv.holds_kv and retry.kv.is_kv_released
        assert cache.protected_size() == 14
        expected = saved[:12] if cancel else torch.cat((saved[:12], branch))
        assert torch.equal(lookup(retry.origin_input_ids).device_indices, expected)
        assert pool.available_size() == (7 if cancel else 0)
        last = extend(original, 18)
        common.release_kv_cache(original, cache)
        assert torch.equal(lookup(original.origin_input_ids).device_indices,
                           torch.cat((protected, last)))
        assert not original.kv.holds_kv and original.kv.is_kv_released
        assert cache.protected_size() == 0 and rows.available_size() == 2
        cache.evict(EvictParams(num_tokens=32))
        assert pool.available_size() == 32
        assert torch.equal(pool.alloc(32).sort().values, torch.cat((saved, first)).sort().values)


def test_long_running_shared_pool():
    """Replay 32 sessions through eight resident tails without resetting the cache."""
    import gc
    import tracemalloc
    from collections import OrderedDict

    shared, width, capacity = 8192, 64, 8
    size = shared + capacity * width
    pool = TokenToKVPoolAllocator(
        size=size, dtype=torch.int64, device="cpu", kvcache=None, need_sort=False,
    )
    cache = RadixCache(CacheInitParams(
        disable=False, req_to_token_pool=None,
        token_to_kv_pool_allocator=pool, page_size=1,
    ))
    history = array("q", range(shared))
    prefix = pool.alloc(shared)
    for end in range(128, shared + 1, 128):
        cache.insert(InsertParams(key=RadixKey(history[:end]), value=prefix[:end]))

    def match(tokens, expected):
        result = cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens[:])))
        assert torch.equal(result.device_indices, expected)
        return result.last_device_node

    # Keep the common history live even when the oldest session finishes.
    root_handle = match(history, prefix)
    cache.inc_lock_ref(root_handle)
    resident = OrderedDict()
    versions = [0] * 32
    locked = handle = None

    def prompt(session):
        return history + array("q", [9000 + session, versions[session]] + [42] * (width - 2))

    def turn(step):
        nonlocal locked, handle
        if step and step % 64 == 0:
            cache.dec_lock_ref(handle)
            locked = None
        # Periodically revisit a live conversation to change the LRU victim.
        if step % 4 == 3:
            session = next(s for s in resident if s != locked)
            match(prompt(session), torch.cat((prefix, resident[session])))
            resident.move_to_end(session)
            return

        session = (step - step // 4) % len(versions)
        if session == locked:
            match(prompt(session), torch.cat((prefix, resident[session])))
            resident.move_to_end(session)
            return
        assert session not in resident
        if versions[session]:
            match(prompt(session), prefix)
        versions[session] += 1
        tokens = prompt(session)
        match(tokens, prefix)
        freed = None
        if len(resident) == capacity:
            victim = next(s for s in resident if s != locked)
            freed = resident.pop(victim)
            assert cache.evict(EvictParams(num_tokens=width)).num_tokens_evicted == width
            assert pool.available_size() == width
            match(prompt(victim), prefix)
        tail = pool.alloc(width)
        assert tail is not None
        if freed is not None:
            # The pool was full, so only this victim's slots can be available.
            assert sorted(tail.tolist()) == sorted(freed.tolist())
        expected = torch.cat((prefix, tail))
        write = InsertParams(key=RadixKey(tokens), value=expected.clone())
        assert cache.insert(write).prefix_len == shared
        tokens[-1] = 99
        node = match(prompt(session), expected)
        resident[session] = tail
        if locked is None:
            locked, handle = session, node
            cache.inc_lock_ref(handle)
        assert cache.protected_size() == shared + width
        assert pool.available_size() == (capacity - len(resident)) * width

    def block(start):
        for step in range(start, start + 256):
            turn(step)
        for session, tail in resident.items():
            match(prompt(session), torch.cat((prefix, tail)))
        assert cache.total_size() == size
        gc.collect()
        return tracemalloc.get_traced_memory()[0]

    tracemalloc.start()
    try:
        warm = block(0)
        for start in range(256, 2048, 256):
            live = block(start)
            assert live <= warm + 1024 * 1024, (start, warm, live)
    finally:
        tracemalloc.stop()
    cache.dec_lock_ref(handle)
    cache.dec_lock_ref(root_handle)
    assert cache.evict(EvictParams(num_tokens=size)).num_tokens_evicted == size
    assert pool.available_size() == size
    assert cache.total_size() == 0
    assert torch.equal(pool.alloc(size).sort().values, torch.cat((prefix, *resident.values())).sort().values)
