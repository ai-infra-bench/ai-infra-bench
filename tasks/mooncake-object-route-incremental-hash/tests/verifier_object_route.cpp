// Representation-agnostic behavioral & performance verifier for Mooncake
// ObjectRoute (public API only; never depends on private container names).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "metadata/object_route.h"
#include "object_metadata.h"

namespace {

// ---------------------------------------------------------------------------
// Global lock-free tracking allocator for exact live-byte accounting,
// zero-allocation lookup checks, OOM injection, and resize-wave observation.
// ---------------------------------------------------------------------------
struct AllocHeader {
    void* raw_base;
    size_t req_size;
    uint64_t magic;
};

constexpr uint64_t kAllocMagic = 0xA1B2C3D4E5F60718ULL;
constexpr size_t kMaxLargeEvents = 131072;
constexpr size_t kMaxChunkEvents = 65536;

struct LargeAllocEvent {
    uint64_t op_index;
    size_t bytes;
};

std::atomic<int64_t> g_live_bytes{0};
std::atomic<uint64_t> g_alloc_count{0};

std::atomic<bool> g_oom_active{false};
std::atomic<size_t> g_oom_min_bytes{256};
std::atomic<int64_t> g_oom_remaining_fails{0};
std::atomic<uint64_t> g_oom_triggered{0};

std::atomic<bool> g_record_large_allocs{false};
std::atomic<uint64_t> g_current_op_index{0};
std::atomic<size_t> g_large_event_count{0};
LargeAllocEvent g_large_events[kMaxLargeEvents];
std::atomic<size_t> g_chunk_event_count{0};
LargeAllocEvent g_chunk_events[kMaxChunkEvents];

constexpr size_t AlignUp(size_t val, size_t align) noexcept {
    return (val + align - 1) & ~(align - 1);
}

void* TrackedAlloc(size_t size, size_t req_align, bool is_nothrow) {
    if (size == 0) {
        size = 1;
    }
    if (g_oom_active.load(std::memory_order_relaxed) &&
        size >= g_oom_min_bytes.load(std::memory_order_relaxed)) {
        int64_t rem = g_oom_remaining_fails.load(std::memory_order_relaxed);
        while (rem > 0) {
            if (g_oom_remaining_fails.compare_exchange_weak(
                    rem, rem - 1, std::memory_order_relaxed)) {
                g_oom_triggered.fetch_add(1, std::memory_order_relaxed);
                if (is_nothrow) {
                    return nullptr;
                }
                throw std::bad_alloc();
            }
        }
    }

    if (g_record_large_allocs.load(std::memory_order_relaxed)) {
        if (size >= 4096 && size <= 65536) {
            const size_t idx =
                g_large_event_count.fetch_add(1, std::memory_order_relaxed);
            if (idx < kMaxLargeEvents) {
                g_large_events[idx].op_index =
                    g_current_op_index.load(std::memory_order_relaxed);
                g_large_events[idx].bytes = size;
            }
        } else if (size >= 512 && size < 4096) {
            const size_t idx =
                g_chunk_event_count.fetch_add(1, std::memory_order_relaxed);
            if (idx < kMaxChunkEvents) {
                g_chunk_events[idx].op_index =
                    g_current_op_index.load(std::memory_order_relaxed);
                g_chunk_events[idx].bytes = size;
            }
        }
    }

    size_t align = std::max<size_t>(alignof(std::max_align_t), req_align);
    // Ensure power-of-two alignment for std::aligned_alloc.
    if ((align & (align - 1)) != 0) {
        size_t p = 16;
        while (p < align) {
            p <<= 1;
        }
        align = p;
    }
    const size_t header_offset = AlignUp(sizeof(AllocHeader), align);
    const size_t total = AlignUp(header_offset + size, align);
    void* raw = std::aligned_alloc(align, total);
    if (!raw) {
        if (is_nothrow) {
            return nullptr;
        }
        throw std::bad_alloc();
    }
    char* user = static_cast<char*>(raw) + header_offset;
    auto* hdr = reinterpret_cast<AllocHeader*>(user - sizeof(AllocHeader));
    hdr->raw_base = raw;
    hdr->req_size = size;
    hdr->magic = kAllocMagic;

    g_live_bytes.fetch_add(static_cast<int64_t>(size),
                           std::memory_order_relaxed);
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    return user;
}

void TrackedFree(void* p) noexcept {
    if (!p) {
        return;
    }
    auto* hdr = reinterpret_cast<AllocHeader*>(static_cast<char*>(p) -
                                               sizeof(AllocHeader));
    if (hdr->magic != kAllocMagic) {
        std::free(p);
        return;
    }
    const size_t sz = hdr->req_size;
    void* raw = hdr->raw_base;
    hdr->magic = 0;
    g_live_bytes.fetch_sub(static_cast<int64_t>(sz), std::memory_order_relaxed);
    std::free(raw);
}

}  // namespace

void* operator new(std::size_t sz) {
    return TrackedAlloc(sz, alignof(std::max_align_t), false);
}
void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
    return TrackedAlloc(sz, alignof(std::max_align_t), true);
}
void* operator new[](std::size_t sz) {
    return TrackedAlloc(sz, alignof(std::max_align_t), false);
}
void* operator new[](std::size_t sz, const std::nothrow_t&) noexcept {
    return TrackedAlloc(sz, alignof(std::max_align_t), true);
}
void* operator new(std::size_t sz, std::align_val_t al) {
    return TrackedAlloc(sz, static_cast<size_t>(al), false);
}
void* operator new(std::size_t sz, std::align_val_t al,
                   const std::nothrow_t&) noexcept {
    return TrackedAlloc(sz, static_cast<size_t>(al), true);
}
void* operator new[](std::size_t sz, std::align_val_t al) {
    return TrackedAlloc(sz, static_cast<size_t>(al), false);
}
void* operator new[](std::size_t sz, std::align_val_t al,
                     const std::nothrow_t&) noexcept {
    return TrackedAlloc(sz, static_cast<size_t>(al), true);
}

void operator delete(void* p) noexcept { TrackedFree(p); }
void operator delete(void* p, std::size_t) noexcept { TrackedFree(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept {
    TrackedFree(p);
}
void operator delete[](void* p) noexcept { TrackedFree(p); }
void operator delete[](void* p, std::size_t) noexcept { TrackedFree(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept {
    TrackedFree(p);
}
void operator delete(void* p, std::align_val_t) noexcept { TrackedFree(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    TrackedFree(p);
}
void operator delete(void* p, std::align_val_t,
                     const std::nothrow_t&) noexcept {
    TrackedFree(p);
}
void operator delete[](void* p, std::align_val_t) noexcept { TrackedFree(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
    TrackedFree(p);
}
void operator delete[](void* p, std::align_val_t,
                       const std::nothrow_t&) noexcept {
    TrackedFree(p);
}

namespace {

using mooncake::ObjectDataType;
using mooncake::ObjectMetadata;
using mooncake::Replica;
using mooncake::TransparentStringHash;
using mooncake::UUID;
using mooncake::route::Generation;
using mooncake::route::KeySlot;
using mooncake::route::ObjectRoute;

Generation PublishMinimal(ObjectRoute& route, std::string_view key,
                          uint64_t tag = 1) {
    auto guard = route.WriteKey(key);
    if (guard.has_object()) {
        return 0;
    }
    const auto write_time =
        std::chrono::system_clock::time_point(std::chrono::seconds(1));
    return guard.Publish(UUID{tag, tag ^ 0x55AA55AAULL}, write_time, 128,
                         std::vector<Replica>{}, std::nullopt, false,
                         ObjectDataType::UNKNOWN, std::string{});
}

bool TearDownKey(ObjectRoute& route, std::string_view key) {
    auto guard = route.Write(key);
    if (!guard.has_value()) {
        return false;
    }
    guard->TearDown();
    return true;
}

std::string MakeKey(const char* prefix, uint64_t seed, size_t idx) {
    char buf[96];
    int n = std::snprintf(buf, sizeof(buf), "%s_%016llx_%zu", prefix,
                          static_cast<unsigned long long>(seed), idx);
    return std::string(buf, static_cast<size_t>(n));
}

// ---------------------------------------------------------------------------
// 1. Address stability of KeySlot* and key().data() across 10x growth & 90%
//    erasure/shrink.
// ---------------------------------------------------------------------------
struct StabilityResult {
    bool ok = false;
    size_t checked_after_growth = 0;
    size_t checked_after_shrink = 0;
    size_t slot_addr_mismatches = 0;
    size_t key_data_mismatches = 0;
    size_t gen_mismatches = 0;
    bool final_empty = false;
};

StabilityResult RunAddressStability(uint64_t seed) {
    StabilityResult res;
    ObjectRoute route;
    constexpr size_t kBaseKeys = 65536;
    constexpr size_t kExtraKeys = 65536;

    struct Saved {
        std::string key;
        const KeySlot* slot_ptr;
        const char* key_data;
        Generation gen;
    };
    std::vector<Saved> saved;
    saved.reserve(kBaseKeys);

    for (size_t i = 0; i < kBaseKeys; ++i) {
        std::string k = MakeKey("stab", seed, i);
        const Generation g = PublishMinimal(route, k, i + 1);
        auto rd = route.Read(k);
        if (!rd.has_value() || g == 0) {
            return res;
        }
        saved.push_back(
            Saved{std::move(k), &rd->slot(), rd->key().data(), g});
    }

    // Grow further across all stripes (131,072 total keys).
    std::vector<std::string> extra;
    extra.reserve(kExtraKeys);
    for (size_t i = 0; i < kExtraKeys; ++i) {
        std::string k = MakeKey("stab_extra", seed, i);
        if (PublishMinimal(route, k, kBaseKeys + i + 1) == 0) {
            return res;
        }
        extra.push_back(std::move(k));
    }

    for (const auto& s : saved) {
        auto rd = route.Read(s.key);
        if (!rd.has_value()) {
            res.slot_addr_mismatches++;
            continue;
        }
        ++res.checked_after_growth;
        if (&rd->slot() != s.slot_ptr) {
            ++res.slot_addr_mismatches;
        }
        if (rd->key().data() != s.key_data) {
            ++res.key_data_mismatches;
        }
        if (rd->generation() != s.gen) {
            ++res.gen_mismatches;
        }
    }

    // Tear down all extra keys + 90% of base keys -> triggers shrink.
    for (const auto& k : extra) {
        TearDownKey(route, k);
    }
    for (size_t i = 0; i < kBaseKeys; ++i) {
        if (i % 10 != 0) {
            TearDownKey(route, saved[i].key);
        }
    }

    for (size_t i = 0; i < kBaseKeys; i += 10) {
        const auto& s = saved[i];
        auto rd = route.Read(s.key);
        if (!rd.has_value()) {
            ++res.slot_addr_mismatches;
            continue;
        }
        ++res.checked_after_shrink;
        if (&rd->slot() != s.slot_ptr) {
            ++res.slot_addr_mismatches;
        }
        if (rd->key().data() != s.key_data) {
            ++res.key_data_mismatches;
        }
        if (rd->generation() != s.gen) {
            ++res.gen_mismatches;
        }
    }

    for (size_t i = 0; i < kBaseKeys; i += 10) {
        TearDownKey(route, saved[i].key);
    }
    res.final_empty = (route.ObjectCount() == 0 && route.Empty());
    res.ok = (res.checked_after_growth == kBaseKeys &&
              res.checked_after_shrink == (kBaseKeys + 9) / 10 &&
              res.slot_addr_mismatches == 0 && res.key_data_mismatches == 0 &&
              res.gen_mismatches == 0 && res.final_empty);
    return res;
}

// ---------------------------------------------------------------------------
// 2. Differential fuzzing against std::unordered_map + zero-alloc string_view
//    lookup + ReadCursor/WriteCursor verification.
// ---------------------------------------------------------------------------
struct DiffFuzzResult {
    bool ok = false;
    size_t ops = 0;
    size_t mismatches = 0;
    size_t read_hits = 0;
    uint64_t read_heap_allocs = 0;
    size_t cursor_checks = 0;
    bool final_count_match = false;
};

DiffFuzzResult RunDifferentialFuzz(uint64_t seed) {
    DiffFuzzResult res;
    ObjectRoute route;
    std::unordered_map<std::string, Generation> ref;
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);

    constexpr size_t kKeySpace = 4000;
    constexpr size_t kOps = 25000;
    std::vector<std::string> keys;
    keys.reserve(kKeySpace);
    for (size_t i = 0; i < kKeySpace; ++i) {
        keys.push_back(MakeKey("fuzz", seed, i));
    }

    // Warm up one read/write so static singletons don't skew zero-alloc check.
    PublishMinimal(route, keys[0], 1);
    TearDownKey(route, keys[0]);

    for (size_t op = 0; op < kOps; ++op) {
        ++res.ops;
        const size_t idx = rng() % kKeySpace;
        const uint64_t action = rng() % 100;

        if (action < 40) {
            // Insert if absent.
            const Generation g = PublishMinimal(route, keys[idx], op + 1);
            const bool ref_has = ref.contains(keys[idx]);
            if (ref_has) {
                if (g != 0) ++res.mismatches;
            } else {
                if (g == 0) {
                    ++res.mismatches;
                } else {
                    ref.emplace(keys[idx], g);
                }
            }
        } else if (action < 75) {
            // Heterogeneous std::string_view lookup from stack buffer.
            char stack_buf[96];
            const size_t len = keys[idx].size();
            std::memcpy(stack_buf, keys[idx].data(), len);
            std::string_view sv(stack_buf, len);

            const uint64_t before = g_alloc_count.load(std::memory_order_relaxed);
            auto rd = route.Read(sv);
            const uint64_t after = g_alloc_count.load(std::memory_order_relaxed);
            res.read_heap_allocs += (after - before);

            const auto it = ref.find(keys[idx]);
            if (it == ref.end()) {
                if (rd.has_value()) ++res.mismatches;
            } else {
                if (!rd.has_value() || rd->generation() != it->second) {
                    ++res.mismatches;
                } else {
                    ++res.read_hits;
                }
            }
        } else if (action < 90) {
            // Erase / TearDown.
            const bool removed = TearDownKey(route, keys[idx]);
            const bool ref_removed = (ref.erase(keys[idx]) > 0);
            if (removed != ref_removed) {
                ++res.mismatches;
            }
        } else {
            // BatchRead of 16 keys.
            std::vector<std::string> batch;
            batch.reserve(16);
            for (int b = 0; b < 16; ++b) {
                batch.push_back(keys[rng() % kKeySpace]);
            }
            std::vector<bool> seen(16, false);
            route.BatchRead(batch, [&](size_t i, const ObjectMetadata&) {
                seen[i] = true;
            });
            for (size_t i = 0; i < batch.size(); ++i) {
                if (seen[i] != ref.contains(batch[i])) {
                    ++res.mismatches;
                }
            }
        }

        if (op % 5000 == 4999) {
            // Full cursor verification.
            std::unordered_set<std::string> visited;
            if ((op / 5000) % 2 == 0) {
                for (auto obj : route.ReadCursor()) {
                    if (!visited.insert(std::string(obj.key())).second) {
                        ++res.mismatches;
                    }
                    auto it = ref.find(std::string(obj.key()));
                    if (it == ref.end() || it->second != obj.generation()) {
                        ++res.mismatches;
                    }
                }
            } else {
                for (auto obj : route.WriteCursor()) {
                    if (!visited.insert(std::string(obj.key())).second) {
                        ++res.mismatches;
                    }
                    auto it = ref.find(std::string(obj.key()));
                    if (it == ref.end() || it->second != obj.generation()) {
                        ++res.mismatches;
                    }
                }
            }
            if (visited.size() != ref.size()) {
                ++res.mismatches;
            }
            ++res.cursor_checks;
        }
    }

    res.final_count_match = (route.ObjectCount() == ref.size());
    res.ok = (res.mismatches == 0 && res.read_heap_allocs == 0 &&
              res.read_hits > 1000 && res.cursor_checks == 5 &&
              res.final_count_match);
    return res;
}

// ---------------------------------------------------------------------------
// 3. Sparse & empty memory reclamation via custom operator new tracking.
// ---------------------------------------------------------------------------
struct ReclaimResult {
    int64_t peak_bytes = 0;
    int64_t after_99_drain_bytes = 0;
    int64_t after_100_drain_bytes = 0;
    bool final_empty = false;
};

ReclaimResult RunSparseReclamation(uint64_t seed) {
    ReclaimResult res;
    constexpr size_t kKeys = 300000;
    std::vector<std::string> keys;
    keys.reserve(kKeys);
    for (size_t i = 0; i < kKeys; ++i) {
        keys.push_back(MakeKey("reclaim", seed, i));
    }

    auto route = std::make_unique<ObjectRoute>();
    // Warm up metrics singleton once.
    PublishMinimal(*route, keys[0], 1);
    TearDownKey(*route, keys[0]);

    const int64_t baseline_bytes = g_live_bytes.load(std::memory_order_relaxed);
    for (size_t i = 0; i < kKeys; ++i) {
        PublishMinimal(*route, keys[i], i + 1);
    }
    res.peak_bytes =
        g_live_bytes.load(std::memory_order_relaxed) - baseline_bytes;

    // Tear down 99% of keys (leaving 3,000 keys, ~3 keys/stripe).
    for (size_t i = 0; i < kKeys; ++i) {
        if (i % 100 != 0) {
            TearDownKey(*route, keys[i]);
        }
    }
    res.after_99_drain_bytes =
        g_live_bytes.load(std::memory_order_relaxed) - baseline_bytes;

    // Tear down remaining 1%.
    for (size_t i = 0; i < kKeys; i += 100) {
        TearDownKey(*route, keys[i]);
    }
    res.after_100_drain_bytes =
        g_live_bytes.load(std::memory_order_relaxed) - baseline_bytes;
    res.final_empty = (route->ObjectCount() == 0 && route->Empty());
    return res;
}

// ---------------------------------------------------------------------------
// 4. OOM / std::bad_alloc injection safety.
// ---------------------------------------------------------------------------
struct OomResult {
    bool ok = false;
    uint64_t oom_triggered = 0;
    size_t keys_lost = 0;
    size_t keys_corrupted = 0;
    size_t recovery_inserts_ok = 0;
    bool final_empty = false;
};

OomResult RunOomSafety(uint64_t seed) {
    OomResult res;
    ObjectRoute route;
    constexpr size_t kInitialKeys = 32000;
    constexpr size_t kBucketOomKeys = 64000;
    constexpr size_t kNodeOomKeys = 200;
    constexpr size_t kRecoveryKeys = 4000;

    std::vector<std::string> init_keys;
    std::vector<std::string> bucket_oom_keys;
    std::vector<std::string> node_oom_keys;
    std::vector<std::string> rec_keys;
    init_keys.reserve(kInitialKeys);
    bucket_oom_keys.reserve(kBucketOomKeys);
    node_oom_keys.reserve(kNodeOomKeys);
    rec_keys.reserve(kRecoveryKeys);
    for (size_t i = 0; i < kInitialKeys; ++i) {
        init_keys.push_back(MakeKey("oom_init", seed, i));
    }
    for (size_t i = 0; i < kBucketOomKeys; ++i) {
        bucket_oom_keys.push_back(MakeKey("oom_bkt", seed, i));
    }
    for (size_t i = 0; i < kNodeOomKeys; ++i) {
        node_oom_keys.push_back(MakeKey("oom_node", seed, i));
    }
    for (size_t i = 0; i < kRecoveryKeys; ++i) {
        rec_keys.push_back(MakeKey("oom_rec", seed, i));
    }

    std::unordered_map<std::string, Generation> truth;
    truth.reserve(kInitialKeys + kBucketOomKeys + kNodeOomKeys + kRecoveryKeys +
                  1024);

    for (size_t i = 0; i < kInitialKeys; ++i) {
        const Generation g = PublishMinimal(route, init_keys[i], i + 1);
        if (g == 0) {
            return res;
        }
        truth.emplace(init_keys[i], g);
    }

    // Pre-reserve result vectors BEFORE enabling OOM injection!
    std::vector<std::pair<size_t, Generation>> bucket_oom_succeeded;
    bucket_oom_succeeded.reserve(kBucketOomKeys);
    std::vector<std::pair<size_t, Generation>> node_oom_succeeded;
    node_oom_succeeded.reserve(kNodeOomKeys);

    // Phase A: Inject OOM specifically on bucket-array allocations (>= 512 B)
    // while allowing individual slot/node allocations to succeed, forcing
    // stripes to hit bucket-growth OOM paths.
    g_oom_triggered.store(0, std::memory_order_relaxed);
    g_oom_min_bytes.store(1024, std::memory_order_relaxed);
    g_oom_remaining_fails.store(500, std::memory_order_relaxed);
    g_oom_active.store(true, std::memory_order_release);

    for (size_t i = 0; i < kBucketOomKeys; ++i) {
        try {
            const Generation g =
                PublishMinimal(route, bucket_oom_keys[i], kInitialKeys + i + 1);
            if (g != 0) {
                bucket_oom_succeeded.emplace_back(i, g);
            }
        } catch (const std::bad_alloc&) {
            // Acceptable if an implementation throws on resize OOM.
        }
    }

    // Phase B: Inject OOM on smaller allocations (>= 64 B) to exercise
    // exception safety on node/key allocation failures.
    g_oom_min_bytes.store(64, std::memory_order_relaxed);
    g_oom_remaining_fails.store(50, std::memory_order_relaxed);

    for (size_t i = 0; i < kNodeOomKeys; ++i) {
        try {
            const Generation g = PublishMinimal(
                route, node_oom_keys[i], kInitialKeys + kBucketOomKeys + i + 1);
            if (g != 0) {
                node_oom_succeeded.emplace_back(i, g);
            }
        } catch (const std::bad_alloc&) {
            // Expected when node allocation throws.
        }
    }

    g_oom_active.store(false, std::memory_order_release);
    res.oom_triggered = g_oom_triggered.load(std::memory_order_relaxed);

    for (const auto& [idx, g] : bucket_oom_succeeded) {
        truth.emplace(bucket_oom_keys[idx], g);
    }
    for (const auto& [idx, g] : node_oom_succeeded) {
        truth.emplace(node_oom_keys[idx], g);
    }

    // Verify all initial + succeeded keys are intact.
    for (const auto& [k, g] : truth) {
        auto rd = route.Read(k);
        if (!rd.has_value()) {
            ++res.keys_lost;
        } else if (rd->generation() != g) {
            ++res.keys_corrupted;
        }
    }

    // Tear down half of initial keys.
    for (size_t i = 0; i < kInitialKeys; i += 2) {
        if (!TearDownKey(route, init_keys[i])) {
            ++res.keys_lost;
        }
        truth.erase(init_keys[i]);
    }

    // Recovery inserts after OOM lifts.
    for (size_t i = 0; i < kRecoveryKeys; ++i) {
        const Generation g = PublishMinimal(
            route, rec_keys[i],
            kInitialKeys + kBucketOomKeys + kNodeOomKeys + i + 1);
        if (g != 0) {
            ++res.recovery_inserts_ok;
            truth.emplace(rec_keys[i], g);
        }
    }

    if (route.ObjectCount() != truth.size()) {
        ++res.keys_corrupted;
    }

    // Drain everything.
    for (const auto& [k, _] : truth) {
        TearDownKey(route, k);
    }
    res.final_empty = (route.ObjectCount() == 0 && route.Empty());
    res.ok = (res.oom_triggered >= 50 && res.keys_lost == 0 &&
              res.keys_corrupted == 0 &&
              res.recovery_inserts_ok == kRecoveryKeys && res.final_empty);
    return res;
}

// ---------------------------------------------------------------------------
// 5. Cross-stripe growth staggering (100% deterministic op-index spread of
//    large bucket-array allocations across the 1024 stripes).
// ---------------------------------------------------------------------------
struct StaggerResult {
    size_t wave_alloc_bytes = 0;
    size_t wave_count = 0;
    double p10 = 0.0;
    double p50 = 0.0;
    double p90 = 0.0;
    double spread_ratio = 0.0;
};

StaggerResult RunCrossStripeStaggering(uint64_t seed) {
    StaggerResult res;
    constexpr size_t kKeys = 580000;
    std::vector<std::string> keys;
    keys.reserve(kKeys);
    for (size_t i = 0; i < kKeys; ++i) {
        keys.push_back(MakeKey("stag", seed, i));
    }

    ObjectRoute route;
    g_large_event_count.store(0, std::memory_order_relaxed);
    g_chunk_event_count.store(0, std::memory_order_relaxed);
    g_current_op_index.store(0, std::memory_order_relaxed);
    g_record_large_allocs.store(true, std::memory_order_release);

    for (size_t i = 0; i < kKeys; ++i) {
        g_current_op_index.store(i, std::memory_order_relaxed);
        PublishMinimal(route, keys[i], i + 1);
    }

    g_record_large_allocs.store(false, std::memory_order_release);

    const size_t total_events = std::min<size_t>(
        g_large_event_count.load(std::memory_order_relaxed), kMaxLargeEvents);
    const size_t total_chunks = std::min<size_t>(
        g_chunk_event_count.load(std::memory_order_relaxed), kMaxChunkEvents);

    // Group events by allocation size: prefer monolithic bucket-array doubling
    // waves in [4096, 65536] (tracked in dedicated g_large_events with zero
    // small-alloc noise); if a chunked implementation never allocates >= 4096 B
    // arrays, fall back to chunk/page waves in [512, 4095], excluding sizes
    // that saturate the chunk buffer (e.g. per-key allocations).
    std::map<size_t, std::vector<uint64_t>> by_size;
    for (size_t i = 0; i < total_events; ++i) {
        by_size[g_large_events[i].bytes].push_back(g_large_events[i].op_index);
    }
    for (size_t i = 0; i < total_chunks; ++i) {
        by_size[g_chunk_events[i].bytes].push_back(g_chunk_events[i].op_index);
    }

    auto pick_wave = [&](size_t min_sz, size_t max_sz, size_t max_count) -> bool {
        for (auto it = by_size.rbegin(); it != by_size.rend(); ++it) {
            if (it->first < min_sz || it->first > max_sz) {
                continue;
            }
            if (it->second.size() >= 900 && it->second.size() <= max_count) {
                auto& ops = it->second;
                std::sort(ops.begin(), ops.end());
                const size_t n = ops.size();
                res.wave_alloc_bytes = it->first;
                res.wave_count = n;
                res.p10 = static_cast<double>(ops[n / 10]);
                res.p50 = static_cast<double>(ops[n / 2]);
                res.p90 = static_cast<double>(ops[(n * 9) / 10]);
                if (res.p50 > 0.0) {
                    res.spread_ratio = (res.p90 - res.p10) / res.p50;
                }
                return true;
            }
        }
        return false;
    };
    if (!pick_wave(4096, 65536, kMaxLargeEvents)) {
        pick_wave(512, 4095, kMaxChunkEvents - 1);
    }
    return res;
}

// ---------------------------------------------------------------------------
// 6. Incremental non-blocking single-stripe growth + concurrent reader/cursor.
// ---------------------------------------------------------------------------
struct IncrementalLatencyResult {
    double min_max_insert_us = 1e9;
    double trial_max_us[3] = {0.0, 0.0, 0.0};
    bool concurrent_ok = false;
    uint64_t concurrent_reads = 0;
};

IncrementalLatencyResult RunIncrementalGrowthAndConcurrency(uint64_t seed) {
    IncrementalLatencyResult res;
    const size_t target_stripe = static_cast<size_t>(seed & 1023u);
    constexpr size_t kStripeKeys = 50000;

    std::vector<std::string> keys;
    keys.reserve(kStripeKeys);
    for (size_t i = 0; keys.size() < kStripeKeys; ++i) {
        std::string k = MakeKey("inc", seed, i);
        if ((TransparentStringHash{}(k) & 1023u) == target_stripe) {
            keys.push_back(std::move(k));
        }
    }

    for (int trial = 0; trial < 3; ++trial) {
        ObjectRoute route;
        double max_us = 0.0;
        for (size_t i = 0; i < kStripeKeys; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            PublishMinimal(route, keys[i], i + 1);
            const auto t1 = std::chrono::steady_clock::now();
            const double us =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (us > max_us) {
                max_us = us;
            }
        }
        res.trial_max_us[trial] = max_us;
        if (max_us < res.min_max_insert_us) {
            res.min_max_insert_us = max_us;
        }
    }

    // Concurrent reader + writer + cursor stress test on the same stripe.
    ObjectRoute route;
    const Generation anchor_gen = PublishMinimal(route, keys[0], 1);
    const KeySlot* anchor_slot = nullptr;
    {
        auto g = route.Read(keys[0]);
        if (g.has_value()) {
            anchor_slot = &g->slot();
        }
    }
    std::atomic<bool> stop{false};
    std::atomic<bool> failed{false};
    std::atomic<uint64_t> reads{0};

    std::thread reader([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            auto g = route.Read(keys[0]);
            if (!g.has_value() || g->generation() != anchor_gen ||
                &g->slot() != anchor_slot) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            reads.fetch_add(1, std::memory_order_relaxed);
        }
    });

    std::thread scanner([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            bool saw_anchor = false;
            std::unordered_set<std::string> seen;
            for (auto obj : route.ReadCursor()) {
                if (!seen.insert(std::string(obj.key())).second) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                if (obj.key() == keys[0]) {
                    saw_anchor = true;
                }
            }
            if (!saw_anchor) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    });

    constexpr size_t kStressKeys = 6000;
    for (int round = 0; round < 2; ++round) {
        for (size_t i = 1; i < kStressKeys; ++i) {
            PublishMinimal(route, keys[i], i + 1);
        }
        for (size_t i = 1; i < kStressKeys; ++i) {
            TearDownKey(route, keys[i]);
        }
    }
    stop.store(true, std::memory_order_release);
    reader.join();
    scanner.join();

    res.concurrent_reads = reads.load(std::memory_order_relaxed);
    res.concurrent_ok = (!failed.load(std::memory_order_relaxed) &&
                         res.concurrent_reads > 0 && route.ObjectCount() == 1);
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    uint64_t seed = 0x123456789ABCDEF0ULL;
    std::string nonce;
    std::string output_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--nonce") == 0 && i + 1 < argc) {
            nonce = argv[++i];
        } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_path = argv[++i];
        }
    }
    if (output_path.empty() || nonce.empty()) {
        std::cerr << "Usage: verifier_object_route --seed <u64> --nonce <hex> "
                     "--output <path>\n";
        return 2;
    }

    const auto stability = RunAddressStability(seed);
    const auto fuzz = RunDifferentialFuzz(seed);
    const auto reclaim = RunSparseReclamation(seed);
    const auto oom = RunOomSafety(seed);
    const auto stagger = RunCrossStripeStaggering(seed);
    const auto latency = RunIncrementalGrowthAndConcurrency(seed);

    std::ofstream out(output_path);
    if (!out) {
        std::cerr << "Failed to open output file: " << output_path << "\n";
        return 3;
    }

    out << "{\n"
        << "  \"nonce\": \"" << nonce << "\",\n"
        << "  \"seed\": " << seed << ",\n"
        << "  \"address_stability\": {\n"
        << "    \"ok\": " << (stability.ok ? "true" : "false") << ",\n"
        << "    \"checked_after_growth\": " << stability.checked_after_growth
        << ",\n"
        << "    \"checked_after_shrink\": " << stability.checked_after_shrink
        << ",\n"
        << "    \"slot_addr_mismatches\": " << stability.slot_addr_mismatches
        << ",\n"
        << "    \"key_data_mismatches\": " << stability.key_data_mismatches
        << ",\n"
        << "    \"gen_mismatches\": " << stability.gen_mismatches << ",\n"
        << "    \"final_empty\": " << (stability.final_empty ? "true" : "false")
        << "\n  },\n"
        << "  \"differential_fuzz\": {\n"
        << "    \"ok\": " << (fuzz.ok ? "true" : "false") << ",\n"
        << "    \"ops\": " << fuzz.ops << ",\n"
        << "    \"mismatches\": " << fuzz.mismatches << ",\n"
        << "    \"read_hits\": " << fuzz.read_hits << ",\n"
        << "    \"read_heap_allocs\": " << fuzz.read_heap_allocs << ",\n"
        << "    \"cursor_checks\": " << fuzz.cursor_checks << ",\n"
        << "    \"final_count_match\": "
        << (fuzz.final_count_match ? "true" : "false") << "\n  },\n"
        << "  \"sparse_reclamation\": {\n"
        << "    \"peak_bytes\": " << reclaim.peak_bytes << ",\n"
        << "    \"after_99_drain_bytes\": " << reclaim.after_99_drain_bytes
        << ",\n"
        << "    \"after_100_drain_bytes\": " << reclaim.after_100_drain_bytes
        << ",\n"
        << "    \"final_empty\": " << (reclaim.final_empty ? "true" : "false")
        << "\n  },\n"
        << "  \"oom_safety\": {\n"
        << "    \"ok\": " << (oom.ok ? "true" : "false") << ",\n"
        << "    \"oom_triggered\": " << oom.oom_triggered << ",\n"
        << "    \"keys_lost\": " << oom.keys_lost << ",\n"
        << "    \"keys_corrupted\": " << oom.keys_corrupted << ",\n"
        << "    \"recovery_inserts_ok\": " << oom.recovery_inserts_ok << ",\n"
        << "    \"final_empty\": " << (oom.final_empty ? "true" : "false")
        << "\n  },\n"
        << "  \"cross_stripe_staggering\": {\n"
        << "    \"wave_alloc_bytes\": " << stagger.wave_alloc_bytes << ",\n"
        << "    \"wave_count\": " << stagger.wave_count << ",\n"
        << "    \"p10\": " << stagger.p10 << ",\n"
        << "    \"p50\": " << stagger.p50 << ",\n"
        << "    \"p90\": " << stagger.p90 << ",\n"
        << "    \"spread_ratio\": " << stagger.spread_ratio << "\n  },\n"
        << "  \"incremental_latency\": {\n"
        << "    \"min_max_insert_us\": " << latency.min_max_insert_us << ",\n"
        << "    \"trial_max_us\": [" << latency.trial_max_us[0] << ", "
        << latency.trial_max_us[1] << ", " << latency.trial_max_us[2] << "],\n"
        << "    \"concurrent_ok\": "
        << (latency.concurrent_ok ? "true" : "false") << ",\n"
        << "    \"concurrent_reads\": " << latency.concurrent_reads
        << "\n  }\n"
        << "}\n";
    out.flush();
    return out.good() ? 0 : 4;
}
