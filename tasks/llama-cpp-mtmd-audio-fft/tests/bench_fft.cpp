#include "mtmd-audio.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

#if !defined(BASE_BUILD)
// Enforce exact public signature on candidate builds.
static_assert(
    std::is_same<decltype(&mtmd_audio_fft),
                 void (*)(const mtmd_audio_cache &, const float *, int, float *)>::value,
    "mtmd_audio_fft must accept (const mtmd_audio_cache &, const float *, int, float *)");
static_assert(
    std::is_same<decltype(&mtmd_audio_ifft),
                 void (*)(const mtmd_audio_cache &, const float *, int, float *)>::value,
    "mtmd_audio_ifft must accept (const mtmd_audio_cache &, const float *, int, float *)");
#endif

#if defined(ALLOC_GUARD)
extern "C" {
void     fft_alloc_guard_reset(void);
void     fft_alloc_guard_enable(int enabled);
uint64_t fft_alloc_guard_count(void);
uint64_t fft_alloc_guard_bytes(void);
uint64_t fft_alloc_guard_max_single(void);
}
#endif

static uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rand_uniform(uint64_t & st, float lo, float hi) {
    const double u = (double) (splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float) (lo + (hi - lo) * u);
}

static void fill_dist(std::vector<float> & buf, int count, int dist_id, uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < count; ++i) {
        float v = 0.0f;
        switch (dist_id) {
            case 0: // smooth phase-shifted chirp
                v = (float) std::sin(0.37 * i + 0.001 * (double) i * i + 0.5);
                break;
            case 1: // uniform [-1, 1]
                v = rand_uniform(st, -1.0f, 1.0f);
                break;
            case 2: // wide dynamic range [-1e4, 1e4]
                v = rand_uniform(st, -1.0e4f, 1.0e4f);
                break;
            case 3: { // signed zeros + impulses + sparse values
                uint64_t r = splitmix64(st);
                if (i == 0 || i == count - 1) {
                    v = (r & 1) ? -0.0f : 0.0f;
                } else if ((r & 7) == 0) {
                    v = (r & 8) ? -0.0f : 0.0f;
                } else if ((r & 15) == 1) {
                    v = (r & 16) ? 1.0f : -1.0f;
                } else {
                    v = 0.0f;
                }
                break;
            }
            case 4: { // subnormals and tiny floats
                uint64_t r = splitmix64(st);
                float    s = (r & 1) ? -1.0f : 1.0f;
                uint32_t bits = (uint32_t) (r & 0x007fffffU);
                if (bits == 0) {
                    bits = 1;
                }
                float f = 0.0f;
                memcpy(&f, &bits, sizeof(float));
                v = s * ((i & 1) ? f : (f * 1.0e-35f));
                break;
            }
            case 5: // alternating extremes (stays finite after DFT)
                v = ((i & 1) ? -1.0f : 1.0f) * (1.0f + (float) (i % 13) * 0.25f);
                break;
            default:
                v = rand_uniform(st, -1.0f, 1.0f);
                break;
        }
        buf[i] = v;
    }
}

static uint64_t fnv1a_floats(uint64_t h, const float * data, size_t count) {
    const uint8_t * p = (const uint8_t *) data;
    const size_t    n = count * sizeof(float);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void poison_buf(std::vector<float> & buf) {
    const uint32_t pat = 0x7fc0deadU;
    for (size_t i = 0; i < buf.size(); ++i) {
        memcpy(&buf[i], &pat, sizeof(float));
    }
}

static int run_dump(const std::string & out_path) {
    FILE * fp = std::fopen(out_path.c_str(), "wb");
    if (!fp) {
        std::fprintf(stderr, "cannot open dump path: %s\n", out_path.c_str());
        return 2;
    }

    const int sizes[] = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 24, 32, 48, 64, 100,
        256, 384, 400, 512, 640, 736, 800, 960, 1024, 1280, 1536, 1600, 1920, 2048, 2208
    };
    const int n_dists = 6;

    for (int n : sizes) {
        mtmd_audio_cache cache;
        cache.fill_sin_cos_table((uint32_t) n);
        const std::vector<float> sin_orig = cache.sin_vals;
        const std::vector<float> cos_orig = cache.cos_vals;

        for (int dist = 0; dist < n_dists; ++dist) {
            for (int inv = 0; inv < 2; ++inv) {
                const int in_len = inv ? (2 * n) : n;
#if defined(BASE_BUILD)
                std::vector<float> in(inv ? (8 * n) : (2 * n), 0.0f);
#else
                std::vector<float> in(in_len, 0.0f);
#endif
                fill_dist(in, in_len, dist, 0x12345678ULL + (uint64_t) n * 97ULL + (uint64_t) dist * 13ULL + (uint64_t) inv);
                const std::vector<float> in_copy(in.begin(), in.begin() + in_len);

                std::vector<float> out(8 * n);
                poison_buf(out);

                if (inv) {
                    mtmd_audio_ifft(cache, in.data(), n, out.data());
                } else {
                    mtmd_audio_fft(cache, in.data(), n, out.data());
                }

                if (std::memcmp(in.data(), in_copy.data(), (size_t) in_len * sizeof(float)) != 0) {
                    std::fprintf(stderr, "ERROR: input mutated for n=%d inv=%d dist=%d\n", n, inv, dist);
                    std::fclose(fp);
                    return 3;
                }
                if (cache.sin_vals != sin_orig || cache.cos_vals != cos_orig) {
                    std::fprintf(stderr, "ERROR: cache mutated for n=%d inv=%d dist=%d\n", n, inv, dist);
                    std::fclose(fp);
                    return 4;
                }

                if (std::fwrite(out.data(), sizeof(float), (size_t) (2 * n), fp) != (size_t) (2 * n)) {
                    std::fprintf(stderr, "ERROR: short write\n");
                    std::fclose(fp);
                    return 5;
                }
            }
        }
    }

    std::fclose(fp);
    return 0;
}

static int run_guard() {
#if defined(BASE_BUILD)
    std::fprintf(stderr, "guard mode is candidate-only\n");
    return 2;
#else
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) {
        return 2;
    }
    const int sizes[] = { 1, 2, 3, 4, 15, 256, 400, 512, 736, 1280, 1920, 2048, 2208 };
    for (int n : sizes) {
        mtmd_audio_cache cache;
        cache.fill_sin_cos_table((uint32_t) n);
        for (int inv = 0; inv < 2; ++inv) {
            const size_t n_floats = (size_t) (inv ? (2 * n) : n);
            const size_t n_bytes  = n_floats * sizeof(float);
            const size_t data_pages = (n_bytes + (size_t) page - 1) / (size_t) page;
            // Layout: [PROT_NONE guard] [data_pages RW->RO] [PROT_NONE guard]
            const size_t total = (data_pages + 2) * (size_t) page;
            void * raw = mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw == MAP_FAILED) {
                return 3;
            }
            uint8_t * base = (uint8_t *) raw + page;
            if (mprotect(base, data_pages * (size_t) page, PROT_READ | PROT_WRITE) != 0) {
                munmap(raw, total);
                return 4;
            }

            std::vector<float> tmp(n_floats);
            fill_dist(tmp, (int) n_floats, 1, 0xCAFEULL + (uint64_t) n * 31ULL + (uint64_t) inv);
            std::vector<float> out_hi(8 * n, 0.0f);
            std::vector<float> out_lo(8 * n, 0.0f);

            // 1. Right-aligned: last float sits flush against upper PROT_NONE page (catches overread).
            float * ptr_hi = (float *) (base + data_pages * (size_t) page - n_bytes);
            std::memcpy(ptr_hi, tmp.data(), n_bytes);
            if (mprotect(base, data_pages * (size_t) page, PROT_READ) != 0) {
                munmap(raw, total);
                return 5;
            }
            if (inv) {
                mtmd_audio_ifft(cache, ptr_hi, n, out_hi.data());
            } else {
                mtmd_audio_fft(cache, ptr_hi, n, out_hi.data());
            }

            // 2. Left-aligned: first float sits flush against lower PROT_NONE page (catches underread).
            if (mprotect(base, data_pages * (size_t) page, PROT_READ | PROT_WRITE) != 0) {
                munmap(raw, total);
                return 6;
            }
            float * ptr_lo = (float *) base;
            std::memcpy(ptr_lo, tmp.data(), n_bytes);
            if (mprotect(base, data_pages * (size_t) page, PROT_READ) != 0) {
                munmap(raw, total);
                return 7;
            }
            if (inv) {
                mtmd_audio_ifft(cache, ptr_lo, n, out_lo.data());
            } else {
                mtmd_audio_fft(cache, ptr_lo, n, out_lo.data());
            }

            if (std::memcmp(out_hi.data(), out_lo.data(), (size_t) (2 * n) * sizeof(float)) != 0) {
                std::fprintf(stderr, "ERROR: alignment-dependent output n=%d inv=%d\n", n, inv);
                munmap(raw, total);
                return 8;
            }
            munmap(raw, total);
        }
    }
    return 0;
#endif
}

static int run_alloc_and_caller(const std::string & out_path) {
#if !defined(ALLOC_GUARD)
    (void) out_path;
    return 2;
#else
    FILE * fp = std::fopen(out_path.c_str(), "wb");
    if (!fp) {
        return 2;
    }
    const int sizes[] = { 1, 3, 4, 15, 256, 400, 512, 736, 1280, 1920, 2048, 2208 };
    uint64_t total_hot_allocs = 0;
    for (int n : sizes) {
        mtmd_audio_cache cache;
        cache.fill_sin_cos_table((uint32_t) n);
        for (int inv = 0; inv < 2; ++inv) {
            const int in_len = inv ? (2 * n) : n;
#if defined(BASE_BUILD)
            std::vector<float> in(inv ? (8 * n) : (2 * n), 0.0f);
#else
            std::vector<float> in(in_len, 0.0f);
#endif
            fill_dist(in, in_len, 1, 0xBEEFULL + (uint64_t) n);
            std::vector<float> out(8 * n, 0.0f);

            fft_alloc_guard_reset();
            fft_alloc_guard_enable(1);
            if (inv) {
                mtmd_audio_ifft(cache, in.data(), n, out.data());
            } else {
                mtmd_audio_fft(cache, in.data(), n, out.data());
            }
            fft_alloc_guard_enable(0);
            const uint64_t cnt = fft_alloc_guard_count();
            if (cnt != 0) {
                std::fprintf(stderr, "ERROR: heap alloc detected n=%d inv=%d count=%llu bytes=%llu\n",
                             n, inv, (unsigned long long) cnt, (unsigned long long) fft_alloc_guard_bytes());
                total_hot_allocs += cnt;
            }
        }
    }

    // Check caller buffer shrink on mtmd_audio_streaming_istft(1280, 320).
    fft_alloc_guard_reset();
    fft_alloc_guard_enable(1);
    mtmd_audio_streaming_istft istft(1280, 320);
    fft_alloc_guard_enable(0);
    const uint64_t istft_bytes = fft_alloc_guard_bytes();
    const uint64_t istft_allocs = fft_alloc_guard_count();

    // Run 3 frames + flush to verify functional correctness.
    const int n_bins = 1280 / 2 + 1;
    std::vector<float> frame(n_bins * 2);
    fill_dist(frame, n_bins * 2, 0, 0x9999ULL);
    uint64_t istft_hash = 1469598103934665603ULL;
    for (int f = 0; f < 3; ++f) {
        auto pcm = istft.process_frame(frame.data());
        istft_hash = fnv1a_floats(istft_hash, pcm.data(), pcm.size());
    }
    auto tail = istft.flush();
    istft_hash = fnv1a_floats(istft_hash, tail.data(), tail.size());

    // Check caller buffer shrink on mtmd_audio_zonos3_synth (736, 2208).
    std::vector<float> mixer(2 * 3, 0.25f);
    std::vector<float> rs(16 * 16, 0.0625f);
    fft_alloc_guard_reset();
    fft_alloc_guard_enable(1);
    mtmd_audio_zonos3_synth synth(mixer, rs, 736, 2208, 256, 16, 16);
    fft_alloc_guard_enable(0);
    const uint64_t zonos_bytes = fft_alloc_guard_bytes();
    const uint64_t zonos_allocs = fft_alloc_guard_count();

    std::fprintf(fp,
                 "hot_allocs=%llu\n"
                 "istft_bytes=%llu\n"
                 "istft_allocs=%llu\n"
                 "istft_hash=%016llx\n"
                 "zonos_bytes=%llu\n"
                 "zonos_allocs=%llu\n",
                 (unsigned long long) total_hot_allocs,
                 (unsigned long long) istft_bytes,
                 (unsigned long long) istft_allocs,
                 (unsigned long long) istft_hash,
                 (unsigned long long) zonos_bytes,
                 (unsigned long long) zonos_allocs);
    std::fclose(fp);
    return total_hot_allocs == 0 ? 0 : 10;
#endif
}

static bool parse_workload(const std::string & w, bool & inv, int & n) {
    if (w.rfind("ifft_", 0) == 0) {
        inv = true;
        n   = std::atoi(w.c_str() + 5);
        return n > 0;
    }
    if (w.rfind("fft_", 0) == 0) {
        inv = false;
        n   = std::atoi(w.c_str() + 4);
        return n > 0;
    }
    return false;
}

static int run_bench(const std::string & workload, int iters, const std::string & cksum_path) {
    bool inv = false;
    int  n   = 0;
    if (!parse_workload(workload, inv, n) || iters <= 0) {
        std::fprintf(stderr, "invalid workload/iters\n");
        return 2;
    }

    mtmd_audio_cache cache;
    cache.fill_sin_cos_table((uint32_t) n);

    const int n_inputs = 16;
    const int in_len   = inv ? (2 * n) : n;
#if defined(BASE_BUILD)
    const int alloc_in = inv ? (8 * n) : (2 * n);
#else
    const int alloc_in = in_len;
#endif
    std::vector<std::vector<float>> inputs(n_inputs);
    for (int i = 0; i < n_inputs; ++i) {
        inputs[i].assign(alloc_in, 0.0f);
        fill_dist(inputs[i], in_len, i % 3, 0x555555ULL + (uint64_t) n * 101ULL + (uint64_t) i * 17ULL + (uint64_t) inv);
    }
    std::vector<float> out(8 * n, 0.0f);

    // Untimed tiny warmup of cache/TLB (2 calls).
    for (int i = 0; i < 2; ++i) {
        if (inv) {
            mtmd_audio_ifft(cache, inputs[i].data(), n, out.data());
        } else {
            mtmd_audio_fft(cache, inputs[i].data(), n, out.data());
        }
    }

    uint64_t fold = 0;
    for (int it = 0; it < iters; ++it) {
        auto & cur = inputs[it & (n_inputs - 1)];
        if (inv) {
            mtmd_audio_ifft(cache, cur.data(), n, out.data());
        } else {
            mtmd_audio_fft(cache, cur.data(), n, out.data());
        }
        // Lightweight output dependency so the compiler cannot elide or reorder transforms.
        const uint64_t * o64 = (const uint64_t *) out.data();
        const size_t     n64 = (size_t) n; // 2*N floats == N uint64_t words
        uint64_t         x   = 0;
        for (size_t j = 0; j < n64; ++j) {
            x ^= o64[j];
        }
        fold = (fold * 1315423911ULL) ^ x ^ (uint64_t) it;
        asm volatile("" : "+m"(out[0]) : "r"(fold) : "memory");
    }

    FILE * fp = std::fopen(cksum_path.c_str(), "wb");
    if (!fp) {
        return 3;
    }
    std::fprintf(fp, "%016llx\n", (unsigned long long) fold);
    std::fclose(fp);
    return 0;
}

int main(int argc, char ** argv) {
    std::string mode;
    std::string out_path;
    std::string workload;
    std::string cksum_path;
    int         iters = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.rfind("--mode=", 0) == 0) {
            mode = arg.substr(7);
        } else if (arg.rfind("--out=", 0) == 0) {
            out_path = arg.substr(6);
        } else if (arg.rfind("--workload=", 0) == 0) {
            workload = arg.substr(11);
        } else if (arg.rfind("--iters=", 0) == 0) {
            iters = std::atoi(arg.substr(8).c_str());
        } else if (arg.rfind("--cksum-out=", 0) == 0) {
            cksum_path = arg.substr(12);
        }
    }

    if (mode == "dump") {
        return run_dump(out_path);
    }
    if (mode == "guard") {
        return run_guard();
    }
    if (mode == "alloc") {
        return run_alloc_and_caller(out_path);
    }
    if (mode == "bench") {
        return run_bench(workload, iters, cksum_path);
    }
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 2;
}
