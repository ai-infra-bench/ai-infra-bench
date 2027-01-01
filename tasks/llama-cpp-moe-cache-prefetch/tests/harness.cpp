// Worker of the MoE cache grader: drives struct moe_cache_lru of src/llama-moe-cache.cpp, one decode step (one MoE
// layer of one token) at a time, over stdin/stdout. It gets a step only after it has answered the previous one.
//
// Protocol, little endian, int32/float32:
//   init  -> n_layer, n_expert, n_used, n_slots, read (f32), other (f32)
//   step  -> il, ids[n_used], probs[n_expert]       (il = -1 ends the session)
//   reply <- n_fill, {expert, slot} x n_fill, n_pf, {il, expert, slot} x n_pf
// With the argument "plan", plan() alone is driven with batches of several tokens, zero slots and experts on the CPU:
//   call  -> il, n_tokens, n_zero, n_cpu, ids[n_tokens*n_used]   (il = -1 ends the session)
//   reply <- ok, n_hit, n_fill, {expert, slot} x n_fill, n_cpu, {expert, slot} x n_cpu
#include "llama-moe-cache.cpp"

#include <cstdarg>
#include <unistd.h>

// used when the harness is linked without the ggml library (the policy only needs GGML_ASSERT / GGML_ABORT)
extern "C" __attribute__((weak)) void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "%s:%d: ", file, line);
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
    fprintf(stderr, "\n");
    abort();
}

#include <algorithm>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>

namespace {

// the candidate adds to struct moe_cache_lru:
//   struct prefetch_fill { int32_t il; int32_t expert; int32_t slot; };
//   void prefetch(int32_t il, const float * probs, std::vector<prefetch_fill> & fills);
//   void set_costs(float read, float other);   (optional)
// without them the policy only reads on demand
template <typename T, typename = void> struct has_prefetch : std::false_type {};
template <typename T> struct has_prefetch<T, std::void_t<typename T::prefetch_fill,
        decltype(std::declval<T &>().prefetch(int32_t(0), (const float *) nullptr, std::declval<std::vector<typename T::prefetch_fill> &>()))>> : std::true_type {};

template <typename T, typename = void> struct has_set_costs : std::false_type {};
template <typename T> struct has_set_costs<T, std::void_t<decltype(std::declval<T &>().set_costs(0.0f, 0.0f))>> : std::true_type {};

template <typename T> void set_costs(T & lru, float read, float other) {
    if constexpr (has_set_costs<T>::value) lru.set_costs(read, other);
}

template <typename T> void prefetch(T & lru, int32_t il, const float * probs, std::vector<int32_t> & out) {
    if constexpr (has_prefetch<T>::value) {
        std::vector<typename T::prefetch_fill> pf;
        lru.prefetch(il, probs, pf);
        out.push_back((int32_t) pf.size());
        for (const auto & f : pf) { out.push_back(f.il); out.push_back(f.expert); out.push_back(f.slot); }
    } else {
        out.push_back(0);
    }
}

FILE * proto_out = nullptr;
bool rd(void * p, size_t n) { return fread(p, 1, n, stdin) == n; }
void wr(const void * p, size_t n) { fwrite(p, 1, n, proto_out); }

} // namespace

int plan_only(moe_cache_lru & lru, int32_t n_used) {
    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills, cpu;
    std::vector<int32_t> out;
    for (;;) {
        int32_t h[4];
        if (!rd(h, 4)) return 3;
        if (h[0] < 0) break;
        if (!rd(h + 1, 12) || h[1] < 1 || h[1] > 4096 || h[2] < 0 || h[2] > 64 || h[3] < 0) return 3;
        const size_t n_cpu_max = (size_t) h[3];
        ids.resize((size_t) h[1]*n_used);
        if (!rd(ids.data(), 4*ids.size())) return 3;
        size_t n_hit = 0;
        const bool ok = lru.plan(h[0], ids.data(), ids.size(), h[1], n_used, h[2],
                [n_cpu_max](size_t n) { return std::min(n, n_cpu_max); }, fills, cpu, n_hit);
        out.assign({ ok ? 1 : 0, (int32_t) n_hit, (int32_t) fills.size() });
        for (const auto & f : fills) { out.push_back(f.expert); out.push_back(f.slot); }
        out.push_back((int32_t) cpu.size());
        for (const auto & f : cpu) { out.push_back(f.expert); out.push_back(f.slot); }
        wr(out.data(), 4*out.size());
        fflush(proto_out);
    }
    return 0;
}

int main(int argc, char ** argv) {
    proto_out = fdopen(dup(1), "wb");
    dup2(2, 1);
    int32_t hdr[4]; float cost[2];
    if (!rd(hdr, sizeof(hdr)) || !rd(cost, sizeof(cost))) return 2;
    const int32_t n_layer = hdr[0], n_expert = hdr[1], n_used = hdr[2], n_slots = hdr[3];

    moe_cache_lru lru;
    lru.init(n_layer, n_expert, n_slots);
    std::vector<std::vector<int32_t>> maps(n_layer, std::vector<int32_t>(n_expert, n_slots));
    for (int32_t il = 0; il < n_layer; ++il) lru.slot_map[il] = maps[il].data();
    set_costs(lru, cost[0], cost[1]);
    if (argc > 1 && std::string(argv[1]) == "plan") {
        return plan_only(lru, n_used);
    }

    std::vector<int32_t> ids(n_used); std::vector<float> probs(n_expert);
    std::vector<moe_cache_lru::fill> fills, cpu;
    std::vector<int32_t> out;
    for (;;) {
        int32_t il;
        if (!rd(&il, 4)) return 3;
        if (il < 0) break;
        if (!rd(ids.data(), 4*n_used) || !rd(probs.data(), 4*n_expert)) return 3;
        size_t n_hit = 0;
        if (!lru.plan(il, ids.data(), ids.size(), 1, n_used, 0, [](size_t) { return (size_t) 0; }, fills, cpu, n_hit)) return 4;
        out.clear();
        out.push_back((int32_t) fills.size());
        for (const auto & f : fills) { out.push_back(f.expert); out.push_back(f.slot); }
        prefetch(lru, il, probs.data(), out);
        wr(out.data(), 4*out.size());
        fflush(proto_out);
    }
    return 0;
}
