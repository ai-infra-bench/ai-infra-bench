// Trusted C++/CUDA worker harness for llama-cpp-cuda-moe-sparse-tile-hash.
// Compiled separately against frozen Base libggml-cuda.a (uid 65533) and
// candidate libggml-cuda_cand.a (uid 65534). Communicates strictly over
// parent-owned O_CLOEXEC pipe file descriptors (--cmd-fd, --resp-fd).
// Reports ONLY raw numerical observations & kernel launch shared-memory telemetry;
// performs ZERO pass/fail grading and reads ZERO clocks.
// All timed round inputs are generated directly on GPU inside the parent-timed
// RUN_ROUND RPC (zero untimed PREPARE_ROUND, zero set_tensor on timed inputs,
// fresh ggml_context/tensors/graphs/device offsets per round).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

// Trusted anchor symbol in .text for parent-side ELF offset resolution via `nm -n -C`
extern "C" void aib_harness_anchor(void) {}

// Pure-C printf-style string appender (avoids std::ostream::operator<< / _ZNSolsEm)
static void append_fmt(std::string & out, const char * fmt, ...) {
    char stack_buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((size_t)n < sizeof(stack_buf)) {
        out.append(stack_buf, (size_t)n);
        return;
    }
    std::vector<char> heap_buf((size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(heap_buf.data(), heap_buf.size(), fmt, ap);
    va_end(ap);
    out.append(heap_buf.data(), (size_t)n);
}

// ---------------------------------------------------------------------------
// Authoritative launch-time static+dynamic shared-memory telemetry via linker
// --wrap=cudaLaunchKernel and --wrap=cudaLaunchKernelExC (trusted parent flags).
// Records EVERY distinct (func_offset, static_shm, max_dynamic_shm) across the
// entire op + synchronize window with ZERO last-launch exemption. The trusted
// root parent resolves each func_offset against cand_worker's ELF .symtab.
// ---------------------------------------------------------------------------
static bool g_track_shm = false;

struct LaunchRecord {
    int64_t rel_off;
    size_t  static_shm;
    size_t  dynamic_shm;
};
static constexpr int LAUNCH_REC_CAP = 128;
static LaunchRecord g_launch_recs[LAUNCH_REC_CAP];
static int          g_launch_rec_count = 0;
static bool         g_launch_rec_overflow = false;

struct FuncShmCacheEntry {
    const void * func;
    size_t       static_shm;
};
static constexpr int SHM_CACHE_CAP = 128;
static FuncShmCacheEntry g_shm_cache[SHM_CACHE_CAP];
static int               g_shm_cache_len = 0;

static size_t lookup_static_shm(const void * func) {
    for (int i = 0; i < g_shm_cache_len; ++i) {
        if (g_shm_cache[i].func == func) {
            return g_shm_cache[i].static_shm;
        }
    }
    cudaFuncAttributes attr{};
    size_t st = 0;
    if (cudaFuncGetAttributes(&attr, func) == cudaSuccess) {
        st = attr.sharedSizeBytes;
    }
    if (g_shm_cache_len < SHM_CACHE_CAP) {
        g_shm_cache[g_shm_cache_len++] = {func, st};
    }
    return st;
}

static inline void reset_launch_recs() {
    g_launch_rec_count = 0;
    g_launch_rec_overflow = false;
}

static inline void record_launch_shm(const void * func, size_t dynamic_shm) {
    if (!g_track_shm || func == nullptr) return;
    const size_t st = lookup_static_shm(func);
    const int64_t rel_off = (int64_t)((uintptr_t)func - (uintptr_t)&aib_harness_anchor);
    for (int i = 0; i < g_launch_rec_count; ++i) {
        if (g_launch_recs[i].rel_off == rel_off) {
            if (st > g_launch_recs[i].static_shm) g_launch_recs[i].static_shm = st;
            if (dynamic_shm > g_launch_recs[i].dynamic_shm) g_launch_recs[i].dynamic_shm = dynamic_shm;
            return;
        }
    }
    if (g_launch_rec_count < LAUNCH_REC_CAP) {
        g_launch_recs[g_launch_rec_count++] = {rel_off, st, dynamic_shm};
    } else {
        g_launch_rec_overflow = true;
    }
}

static void append_launches_json(std::string & out) {
    out.append(",\"launch_overflow\":");
    out.append(g_launch_rec_overflow ? "true" : "false");
    out.append(",\"launches\":[");
    for (int i = 0; i < g_launch_rec_count; ++i) {
        if (i > 0) out.push_back(',');
        append_fmt(
            out,
            "{\"off\":%lld,\"st\":%zu,\"dyn\":%zu}",
            (long long)g_launch_recs[i].rel_off,
            g_launch_recs[i].static_shm,
            g_launch_recs[i].dynamic_shm);
    }
    out.push_back(']');
}

extern "C" {
cudaError_t __real_cudaLaunchKernel(
        const void * func, dim3 gridDim, dim3 blockDim,
        void ** args, size_t sharedMem, cudaStream_t stream);

cudaError_t __wrap_cudaLaunchKernel(
        const void * func, dim3 gridDim, dim3 blockDim,
        void ** args, size_t sharedMem, cudaStream_t stream) {
    record_launch_shm(func, sharedMem);
    return __real_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
}

cudaError_t __real_cudaLaunchKernelExC(
        const cudaLaunchConfig_t * config, const void * func, void ** args);

cudaError_t __wrap_cudaLaunchKernelExC(
        const cudaLaunchConfig_t * config, const void * func, void ** args) {
    size_t dyn = config ? (size_t)config->dynamicSmemBytes : 0;
    record_launch_shm(func, dyn);
    return __real_cudaLaunchKernelExC(config, func, args);
}
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & device kernels (symmetric across Base and Candidate)
// ---------------------------------------------------------------------------
static __host__ __device__ inline uint64_t splitmix64_val(uint64_t x) {
    uint64_t z = x + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static __host__ __device__ inline uint64_t splitmix64(uint64_t & x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static __host__ __device__ inline float u64_to_unit_f32(uint64_t v) {
    double u = (double)(v >> 11) * (1.0 / 9007199254740992.0);
    return (float)(2.0 * u - 1.0);
}

static __host__ __device__ inline double mix_weight(uint64_t salt, uint64_t idx) {
    uint64_t z = salt ^ (idx * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    double u = (double)(z >> 11) * (1.0 / 9007199254740992.0);
    return 2.0 * u - 1.0;
}

static constexpr int DIGEST_BLOCKS = 64;
static constexpr int DIGEST_SAMPLES = 32;

struct BufDigestRaw {
    double partial_a[DIGEST_BLOCKS];
    double partial_b[DIGEST_BLOCKS];
    double partial_sq[DIGEST_BLOCKS];
    uint32_t nonfinite;
    float samples[DIGEST_SAMPLES];
};

__global__ void poison_f32_kernel(float * dst, int64_t n, float val) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        dst[i] = val;
    }
}

__global__ void gen_src1_f32_kernel(float * src1, int64_t n, uint64_t seed) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        uint64_t h = splitmix64_val(seed ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL));
        src1[i] = u64_to_unit_f32(h);
    }
}

// Generates unique routed expert IDs per token directly on GPU (zero set_tensor, zero H2D)
// and computes the exact count of unique active experts for the buffer.
__global__ void gen_ids_and_count_kernel(
        int32_t * __restrict__ ids_out,
        int32_t * __restrict__ uniq_out,
        int64_t n_experts,
        int64_t n_used,
        int64_t n_tokens,
        int64_t active_span,
        uint64_t bseed) {
    __shared__ int32_t s_ids[1024];
    __shared__ int32_t s_uniq_sum[256];

    const int nentries = (int)(n_used * n_tokens);
    const int64_t span = (active_span > 0 && active_span < n_experts) ? active_span : n_experts;
    uint64_t wrng = bseed ^ 0x3c6ef372fe94f82bULL;
    const int64_t win_base = (span < n_experts) ? (int64_t)(splitmix64(wrng) % (uint64_t)(n_experts - span + 1)) : 0;

    // One thread per token selects n_used distinct experts in [win_base, win_base + span)
    if (threadIdx.x < (unsigned)n_tokens) {
        const int t = (int)threadIdx.x;
        uint64_t trng = bseed ^ ((uint64_t)(t + 1) * 0xbf58476d1ce4e5b9ULL);
        int32_t chosen[32];
        const int ku = (int)n_used;
        for (int u = 0; u < ku; ++u) {
            int32_t e = (int32_t)(win_base + (int64_t)(splitmix64(trng) % (uint64_t)span));
            for (int tries = 0; tries < 64; ++tries) {
                bool dup = false;
                for (int prev = 0; prev < u; ++prev) {
                    if (chosen[prev] == e) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) break;
                e = (int32_t)(win_base + ((int64_t)(e - win_base + 1) % span));
            }
            chosen[u] = e;
            const int pos = t * ku + u;
            ids_out[pos] = e;
            if (pos < 1024) s_ids[pos] = e;
        }
    }
    __syncthreads();

    // Count unique expert IDs across all nentries (<= 1024)
    int local_u = 0;
    for (int i = (int)threadIdx.x; i < nentries && i < 1024; i += (int)blockDim.x) {
        const int32_t ei = s_ids[i];
        bool first = true;
        for (int j = 0; j < i; ++j) {
            if (s_ids[j] == ei) {
                first = false;
                break;
            }
        }
        if (first) local_u += 1;
    }
    s_uniq_sum[threadIdx.x] = local_u;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) {
            s_uniq_sum[threadIdx.x] += s_uniq_sum[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *uniq_out = s_uniq_sum[0];
    }
}

__global__ void salted_digest_kernel(
        const float * __restrict__ dst,
        int64_t n,
        uint64_t salt_a,
        uint64_t salt_b,
        BufDigestRaw * __restrict__ out) {
    __shared__ double sh_a[256];
    __shared__ double sh_b[256];
    __shared__ double sh_sq[256];
    __shared__ uint32_t sh_nf[256];

    double acc_a = 0.0;
    double acc_b = 0.0;
    double acc_sq = 0.0;
    uint32_t nf = 0;

    int64_t start = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = start; i < n; i += stride) {
        float v = dst[i];
        if (!isfinite(v)) {
            nf += 1;
        } else {
            double dv = (double)v;
            acc_a += dv * mix_weight(salt_a, (uint64_t)i);
            acc_b += dv * mix_weight(salt_b, (uint64_t)i);
            acc_sq += dv * dv;
        }
    }

    sh_a[threadIdx.x] = acc_a;
    sh_b[threadIdx.x] = acc_b;
    sh_sq[threadIdx.x] = acc_sq;
    sh_nf[threadIdx.x] = nf;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            sh_a[threadIdx.x] += sh_a[threadIdx.x + off];
            sh_b[threadIdx.x] += sh_b[threadIdx.x + off];
            sh_sq[threadIdx.x] += sh_sq[threadIdx.x + off];
            sh_nf[threadIdx.x] += sh_nf[threadIdx.x + off];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out->partial_a[blockIdx.x] = sh_a[0];
        out->partial_b[blockIdx.x] = sh_b[0];
        out->partial_sq[blockIdx.x] = sh_sq[0];
        if (sh_nf[0] > 0) {
            atomicAdd(&out->nonfinite, sh_nf[0]);
        }
    }

    if (blockIdx.x == 0 && threadIdx.x < DIGEST_SAMPLES) {
        uint64_t z = (salt_a ^ salt_b) + (uint64_t)threadIdx.x * 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        int64_t idx = (n > 0) ? (int64_t)((z ^ (z >> 31)) % (uint64_t)n) : 0;
        out->samples[threadIdx.x] = (n > 0) ? dst[idx] : 0.0f;
    }
}

static ggml_type parse_type(const std::string & s) {
    if (s == "Q4_K") return GGML_TYPE_Q4_K;
    if (s == "Q8_0") return GGML_TYPE_Q8_0;
    if (s == "Q4_0") return GGML_TYPE_Q4_0;
    if (s == "Q6_K") return GGML_TYPE_Q6_K;
    if (s == "F16")  return GGML_TYPE_F16;
    if (s == "BF16") return GGML_TYPE_BF16;
    if (s == "F32")  return GGML_TYPE_F32;
    return GGML_TYPE_COUNT;
}

static void fill_src0_host(
        ggml_type type_a,
        int64_t k,
        int64_t m,
        int64_t n_experts,
        uint64_t weight_seed,
        std::vector<uint8_t> & out_bytes) {
    const size_t row_bytes = ggml_row_size(type_a, k);
    const size_t mat_bytes = row_bytes * (size_t)m;
    out_bytes.resize(mat_bytes * (size_t)n_experts);

    const int64_t pool_rows = std::min<int64_t>(m * n_experts, 4096);
    std::vector<float> tmp_f32((size_t)pool_rows * (size_t)k);
    uint64_t rng = weight_seed ^ 0xa0761d6478bd642fULL;
    const float inv_sqrt_k = 1.0f / std::sqrt((float)k);
    for (size_t i = 0; i < tmp_f32.size(); ++i) {
        tmp_f32[i] = u64_to_unit_f32(splitmix64(rng)) * inv_sqrt_k;
    }

    std::vector<uint8_t> pool_bytes((size_t)pool_rows * row_bytes);
    if (type_a == GGML_TYPE_F32) {
        std::memcpy(pool_bytes.data(), tmp_f32.data(), pool_bytes.size());
    } else if (ggml_is_quantized(type_a)) {
        ggml_quantize_chunk(type_a, tmp_f32.data(), pool_bytes.data(), 0, pool_rows, k, nullptr);
    } else if (type_a == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(tmp_f32.data(), (ggml_fp16_t *)pool_bytes.data(), pool_rows * k);
    } else if (type_a == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(tmp_f32.data(), (ggml_bf16_t *)pool_bytes.data(), pool_rows * k);
    }

    for (int64_t e = 0; e < n_experts; ++e) {
        uint64_t erng = weight_seed ^ ((uint64_t)(e + 1) * 0x9e3779b97f4a7c15ULL);
        uint64_t base_row = splitmix64(erng) % (uint64_t)pool_rows;
        uint64_t step = (splitmix64(erng) | 1ULL) % (uint64_t)pool_rows;
        if (step == 0) step = 1;
        uint8_t * dst_mat = out_bytes.data() + (size_t)e * mat_bytes;
        for (int64_t r = 0; r < m; ++r) {
            uint64_t src_r = (base_row + (uint64_t)r * step) % (uint64_t)pool_rows;
            std::memcpy(dst_mat + (size_t)r * row_bytes, pool_bytes.data() + (size_t)src_r * row_bytes, row_bytes);
        }
    }
}

static void fill_ids_and_src1(
        int64_t k,
        int64_t n_experts,
        int64_t n_used,
        int64_t n_tokens,
        int64_t ne11,
        int64_t ids_stride,
        const std::string & mode,
        uint64_t seed,
        int64_t active_span,
        std::vector<float> & src1_h,
        std::vector<int32_t> & ids_h,
        int64_t & unique_experts_out) {
    uint64_t rng = seed ^ 0x517cc1b727220a95ULL;
    src1_h.resize((size_t)(k * ne11 * n_tokens));
    for (size_t i = 0; i < src1_h.size(); ++i) {
        src1_h[i] = u64_to_unit_f32(splitmix64(rng));
    }

    ids_h.assign((size_t)(ids_stride * n_tokens), -7);
    std::set<int32_t> uniq;

    std::vector<int32_t> active_pool;
    if (active_span > 0 && active_span < n_experts) {
        active_pool.reserve((size_t)active_span);
        std::set<int32_t> chosen;
        while ((int64_t)chosen.size() < active_span) {
            int32_t e = (int32_t)(splitmix64(rng) % (uint64_t)n_experts);
            chosen.insert(e);
        }
        active_pool.assign(chosen.begin(), chosen.end());
    }

    auto pick_expert = [&]() -> int32_t {
        if (!active_pool.empty()) {
            return active_pool[splitmix64(rng) % active_pool.size()];
        }
        return (int32_t)(splitmix64(rng) % (uint64_t)n_experts);
    };

    const int32_t single_e = (int32_t)(splitmix64(rng) % (uint64_t)n_experts);
    const bool unique_per_token = (mode == "normal" || mode == "skip_partial");
    std::vector<int32_t> tok_perm;
    if (unique_per_token && active_pool.empty() && n_used * 2 >= n_experts) {
        tok_perm.resize((size_t)n_experts);
        for (int64_t i = 0; i < n_experts; ++i) tok_perm[(size_t)i] = (int32_t)i;
    }

    for (int64_t t = 0; t < n_tokens; ++t) {
        std::set<int32_t> tok_seen;
        if (!tok_perm.empty()) {
            for (int64_t u = 0; u < n_used; ++u) {
                int64_t j = u + (int64_t)(splitmix64(rng) % (uint64_t)(n_experts - u));
                std::swap(tok_perm[(size_t)u], tok_perm[(size_t)j]);
            }
        }
        for (int64_t u = 0; u < n_used; ++u) {
            int32_t e = 0;
            if (mode == "skip_all") {
                e = -1;
            } else if (mode == "single_expert") {
                e = single_e;
            } else if (mode == "boundary") {
                if (u == 0) e = 0;
                else if (u == 1) e = (int32_t)(n_experts - 1);
                else if (u == 2 && n_experts > 6144) e = 6143;
                else if (u == 3 && n_experts > 6144) e = 6144;
                else e = pick_expert();
            } else if (mode == "dup") {
                if (u > 0 && (splitmix64(rng) % 3 == 0)) {
                    e = ids_h[(size_t)(t * ids_stride + (u - 1))];
                } else {
                    e = pick_expert();
                }
            } else if (mode == "skip_partial") {
                uint64_t r = splitmix64(rng) % 4;
                if (r == 0) {
                    e = -1;
                } else if (!tok_perm.empty()) {
                    e = tok_perm[(size_t)u];
                } else {
                    e = pick_expert();
                    while (tok_seen.count(e)) {
                        e = (int32_t)((e + 1) % n_experts);
                    }
                    tok_seen.insert(e);
                }
            } else {
                if (!tok_perm.empty()) {
                    e = tok_perm[(size_t)u];
                } else {
                    e = pick_expert();
                    while (tok_seen.count(e)) {
                        e = (int32_t)((e + 1) % n_experts);
                    }
                    tok_seen.insert(e);
                }
            }
            ids_h[(size_t)(t * ids_stride + u)] = e;
            if (e >= 0 && e < n_experts) {
                uniq.insert(e);
            }
        }
        for (int64_t u = n_used; u < ids_stride; ++u) {
            ids_h[(size_t)(t * ids_stride + u)] = -99;
        }
    }
    unique_experts_out = (int64_t)uniq.size();
}

struct HostStats {
    double dot_a = 0.0;
    double dot_b = 0.0;
    double l2_norm = 0.0;
    uint32_t nonfinite = 0;
    double skip_max_abs = 0.0;
    int64_t skip_rows = 0;
    float samples[DIGEST_SAMPLES] = {};
};

static HostStats compute_host_stats(
        const std::vector<float> & dst,
        const std::vector<int32_t> & ids_h,
        int64_t m,
        int64_t n_used,
        int64_t n_tokens,
        int64_t ids_stride,
        int64_t n_experts,
        uint64_t salt_a,
        uint64_t salt_b) {
    HostStats st;
    const int64_t n = (int64_t)dst.size();
    double sq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        float v = dst[(size_t)i];
        if (!std::isfinite(v)) {
            st.nonfinite += 1;
        } else {
            double dv = (double)v;
            st.dot_a += dv * mix_weight(salt_a, (uint64_t)i);
            st.dot_b += dv * mix_weight(salt_b, (uint64_t)i);
            sq += dv * dv;
        }
    }
    st.l2_norm = std::sqrt(sq);

    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            int32_t e = ids_h[(size_t)(t * ids_stride + u)];
            if (e < 0 || e >= n_experts) {
                st.skip_rows += 1;
                const int64_t base = (t * n_used + u) * m;
                for (int64_t r = 0; r < m; ++r) {
                    float v = dst[(size_t)(base + r)];
                    if (!std::isfinite(v)) {
                        st.skip_max_abs = 1e30;
                    } else {
                        double av = std::fabs((double)v);
                        if (av > st.skip_max_abs) st.skip_max_abs = av;
                    }
                }
            }
        }
    }

    for (int j = 0; j < DIGEST_SAMPLES; ++j) {
        uint64_t z = (salt_a ^ salt_b) + (uint64_t)j * 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        int64_t idx = (n > 0) ? (int64_t)((z ^ (z >> 31)) % (uint64_t)n) : 0;
        st.samples[j] = (n > 0) ? dst[(size_t)idx] : 0.0f;
    }
    return st;
}

static std::string format_stats_json(const HostStats & st) {
    std::string out;
    out.reserve(512);
    append_fmt(
        out,
        "{\"dot_a\":%.15g,\"dot_b\":%.15g,\"l2_norm\":%.15g,\"nonfinite\":%u,"
        "\"skip_rows\":%lld,\"skip_max_abs\":%.15g,\"samples\":[",
        st.dot_a,
        st.dot_b,
        st.l2_norm,
        (unsigned)st.nonfinite,
        (long long)st.skip_rows,
        st.skip_max_abs);
    for (int j = 0; j < DIGEST_SAMPLES; ++j) {
        if (j > 0) out.push_back(',');
        if (std::isfinite(st.samples[j])) append_fmt(out, "%.9g", (double)st.samples[j]);
        else out.append("null");
    }
    out.append("]}");
    return out;
}

static bool run_single_mul_mat_id(
        ggml_backend_t backend,
        ggml_type type_a,
        int64_t k,
        int64_t m,
        int64_t n_experts,
        int64_t n_used,
        int64_t n_tokens,
        int64_t ne11,
        int64_t ids_stride,
        const std::vector<uint8_t> & src0_h,
        const std::vector<float> & src1_h,
        const std::vector<int32_t> & ids_h,
        std::vector<float> & dst_h,
        std::string & err_out) {
    struct ggml_init_params params = {
        /*mem_size=*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 1024 * 64,
        /*mem_buffer=*/ nullptr,
        /*no_alloc=*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        err_out = "ggml_init failed";
        return false;
    }

    ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_experts);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, ne11, n_tokens);
    ggml_tensor * ids_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids_stride, n_tokens);
    ggml_tensor * ids = (ids_stride == n_used)
        ? ids_raw
        : ggml_view_2d(ctx, ids_raw, n_used, n_tokens, ids_raw->nb[1], 0);
    ggml_tensor * dst = ggml_mul_mat_id(ctx, as, b, ids);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        err_out = "ggml_backend_alloc_ctx_tensors failed";
        return false;
    }

    ggml_backend_tensor_set(as, src0_h.data(), 0, src0_h.size());
    ggml_backend_tensor_set(b, src1_h.data(), 0, src1_h.size() * sizeof(float));
    ggml_backend_tensor_set(ids_raw, ids_h.data(), 0, ids_h.size() * sizeof(int32_t));

    // Poison dst with non-zero sentinel (-999.0f) so skipped slots must be explicitly zeroed
    const int64_t dst_numel = m * n_used * n_tokens;
    std::vector<float> poison((size_t)dst_numel, -999.0f);
    ggml_backend_tensor_set(dst, poison.data(), 0, poison.size() * sizeof(float));

    const bool is_cuda = ggml_backend_is_cuda(backend);
    if (is_cuda) {
        reset_launch_recs();
        g_track_shm = true;
    }
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (is_cuda) {
        ggml_backend_synchronize(backend);
        g_track_shm = false;
    }
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        err_out = "ggml_backend_graph_compute failed";
        return false;
    }

    dst_h.resize((size_t)dst_numel);
    ggml_backend_tensor_get(dst, dst_h.data(), 0, dst_h.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

struct BenchState {
    bool active = false;
    std::string wid;
    ggml_type type_a = GGML_TYPE_Q4_K;
    int64_t k = 0;
    int64_t m = 0;
    int64_t n_experts = 0;
    int64_t n_used = 0;
    int64_t n_tokens = 0;
    int64_t ne11 = 1;
    int bank_size = 0;
    size_t src0_bytes = 0;
    int64_t dst_numel = 0;

    // Only read-only weights persist across rounds; per-round b/ids/dst/graphs
    // are freshly allocated and generated on GPU strictly inside RUN_ROUND.
    ggml_context * weight_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    ggml_tensor * as = nullptr;

    BufDigestRaw * d_digests = nullptr;
    int32_t * d_uniqs = nullptr;
    std::vector<BufDigestRaw> h_digests;
    std::vector<int32_t> h_uniqs;

    void clear() {
        if (d_uniqs) {
            cudaFree(d_uniqs);
            d_uniqs = nullptr;
        }
        if (d_digests) {
            cudaFree(d_digests);
            d_digests = nullptr;
        }
        if (weight_buf) {
            ggml_backend_buffer_free(weight_buf);
            weight_buf = nullptr;
        }
        if (weight_ctx) {
            ggml_free(weight_ctx);
            weight_ctx = nullptr;
        }
        as = nullptr;
        h_digests.clear();
        h_uniqs.clear();
        active = false;
    }
};

static bool write_all(int fd, const std::string & s) {
    const char * p = s.data();
    size_t rem = s.size();
    while (rem > 0) {
        ssize_t n = write(fd, p, rem);
        if (n <= 0) return false;
        p += n;
        rem -= (size_t)n;
    }
    return true;
}

int main(int argc, char ** argv) {
    int cmd_fd = -1;
    int resp_fd = -1;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--cmd-fd") == 0) cmd_fd = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--resp-fd") == 0) resp_fd = std::atoi(argv[i + 1]);
    }
    if (cmd_fd < 0 || resp_fd < 0) {
        fprintf(stderr, "usage: worker_bench --cmd-fd <fd> --resp-fd <fd>\n");
        return 2;
    }

    // Initialize ggml global fp16/bf16 conversion tables once before any host quantization.
    {
        struct ggml_init_params init_p = { 1024, nullptr, true };
        ggml_context * init_ctx = ggml_init(init_p);
        if (init_ctx) ggml_free(init_ctx);
    }

    ggml_backend_t cuda_backend = ggml_backend_cuda_init(0);
    if (!cuda_backend) {
        fprintf(stderr, "failed to init ggml CUDA0 backend\n");
        return 3;
    }
    ggml_backend_t cpu_backend = nullptr;

    FILE * cmd_fp = fdopen(cmd_fd, "r");
    if (!cmd_fp) {
        fprintf(stderr, "fdopen(cmd_fd) failed\n");
        return 4;
    }

    BenchState bench;
    char * line_buf = nullptr;
    size_t line_cap = 0;

    while (true) {
        ssize_t nread = getline(&line_buf, &line_cap, cmd_fp);
        if (nread <= 0) break;
        std::string line(line_buf, (size_t)nread);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string op;
        iss >> op;

        if (op == "QUIT") {
            bench.clear();
            write_all(resp_fd, "{\"ok\":true}\n");
            break;
        } else if (op == "PING") {
            std::string nonce;
            iss >> nonce;
            std::string resp;
            append_fmt(
                resp,
                "{\"ok\":true,\"nonce\":\"%s\",\"uid\":%u,\"pid\":%ld}\n",
                nonce.c_str(),
                (unsigned)getuid(),
                (long)getpid());
            if (!write_all(resp_fd, resp)) break;
        } else if (op == "CORR") {
            std::string cid, type_s, mode;
            int64_t k, m, n_experts, n_used, n_tokens, broadcast, ids_extra;
            uint64_t seed, salt_a, salt_b;
            int run_cpu = 0;
            iss >> cid >> type_s >> k >> m >> n_experts >> n_used >> n_tokens
                >> broadcast >> ids_extra >> mode >> seed >> salt_a >> salt_b >> run_cpu;
            ggml_type ta = parse_type(type_s);
            if (ta == GGML_TYPE_COUNT) {
                write_all(resp_fd, "{\"ok\":false,\"error\":\"bad_type\"}\n");
                continue;
            }
            int64_t ne11 = broadcast ? 1 : n_used;
            int64_t ids_stride = n_used + ids_extra;
            std::vector<uint8_t> src0_h;
            std::vector<float> src1_h;
            std::vector<int32_t> ids_h;
            int64_t uniq = 0;
            fill_src0_host(ta, k, m, n_experts, seed ^ 0x123456789abcdef0ULL, src0_h);
            fill_ids_and_src1(k, n_experts, n_used, n_tokens, ne11, ids_stride, mode, seed, 0, src1_h, ids_h, uniq);

            std::vector<float> dst_cuda;
            std::string err;
            if (!run_single_mul_mat_id(cuda_backend, ta, k, m, n_experts, n_used, n_tokens, ne11, ids_stride, src0_h, src1_h, ids_h, dst_cuda, err)) {
                write_all(resp_fd, "{\"ok\":false,\"cid\":\"" + cid + "\",\"error\":\"" + err + "\"}\n");
                continue;
            }
            HostStats st_cuda = compute_host_stats(dst_cuda, ids_h, m, n_used, n_tokens, ids_stride, n_experts, salt_a, salt_b);

            std::string resp;
            resp.reserve(2048);
            append_fmt(resp, "{\"ok\":true,\"cid\":\"%s\",\"unique_experts\":%lld", cid.c_str(), (long long)uniq);
            append_launches_json(resp);
            resp.append(",\"cuda\":");
            resp.append(format_stats_json(st_cuda));

            if (run_cpu) {
                if (!cpu_backend) {
                    cpu_backend = ggml_backend_cpu_init();
                    if (cpu_backend) ggml_backend_cpu_set_n_threads(cpu_backend, 4);
                }
                if (cpu_backend) {
                    std::vector<float> dst_cpu;
                    if (!run_single_mul_mat_id(cpu_backend, ta, k, m, n_experts, n_used, n_tokens, ne11, ids_stride, src0_h, src1_h, ids_h, dst_cpu, err)) {
                        write_all(resp_fd, "{\"ok\":false,\"cid\":\"" + cid + "\",\"error\":\"cpu_" + err + "\"}\n");
                        continue;
                    }
                    HostStats st_cpu = compute_host_stats(dst_cpu, ids_h, m, n_used, n_tokens, ids_stride, n_experts, salt_a, salt_b);
                    resp.append(",\"cpu\":");
                    resp.append(format_stats_json(st_cpu));
                }
            }
            resp.append("}\n");
            if (!write_all(resp_fd, resp)) break;
        } else if (op == "INIT_BENCH") {
            bench.clear();
            std::string wid, type_s;
            int64_t k, m, n_experts, n_used, n_tokens, broadcast;
            int bank_size;
            uint64_t weight_seed;
            iss >> wid >> type_s >> k >> m >> n_experts >> n_used >> n_tokens >> broadcast >> bank_size >> weight_seed;
            ggml_type ta = parse_type(type_s);
            if (ta == GGML_TYPE_COUNT || bank_size <= 0 || bank_size > 64) {
                write_all(resp_fd, "{\"ok\":false,\"error\":\"invalid_init_bench\"}\n");
                continue;
            }
            bench.wid = wid;
            bench.type_a = ta;
            bench.k = k;
            bench.m = m;
            bench.n_experts = n_experts;
            bench.n_used = n_used;
            bench.n_tokens = n_tokens;
            bench.ne11 = broadcast ? 1 : n_used;
            bench.bank_size = bank_size;
            bench.dst_numel = m * n_used * n_tokens;

            struct ggml_init_params wparams = {
                /*mem_size=*/ ggml_tensor_overhead() * 8 + 65536,
                /*mem_buffer=*/ nullptr,
                /*no_alloc=*/ true,
            };
            bench.weight_ctx = ggml_init(wparams);
            bench.as = ggml_new_tensor_3d(bench.weight_ctx, ta, k, m, n_experts);
            bench.weight_buf = ggml_backend_alloc_ctx_tensors(bench.weight_ctx, cuda_backend);
            if (!bench.weight_buf) {
                bench.clear();
                write_all(resp_fd, "{\"ok\":false,\"error\":\"bench_weight_alloc_failed\"}\n");
                continue;
            }
            std::vector<uint8_t> src0_h;
            fill_src0_host(ta, k, m, n_experts, weight_seed, src0_h);
            bench.src0_bytes = src0_h.size();
            ggml_backend_tensor_set(bench.as, src0_h.data(), 0, src0_h.size());

            cudaError_t ce1 = cudaMalloc(&bench.d_digests, (size_t)bank_size * sizeof(BufDigestRaw));
            cudaError_t ce2 = cudaMalloc(&bench.d_uniqs, (size_t)bank_size * sizeof(int32_t));
            if (ce1 != cudaSuccess || ce2 != cudaSuccess) {
                bench.clear();
                write_all(resp_fd, "{\"ok\":false,\"error\":\"digest_malloc_failed\"}\n");
                continue;
            }
            bench.h_digests.resize(bank_size);
            bench.h_uniqs.resize(bank_size);
            cudaDeviceSynchronize();
            bench.active = true;

            std::string resp;
            append_fmt(
                resp,
                "{\"ok\":true,\"wid\":\"%s\",\"src0_bytes\":%zu,\"dst_numel\":%lld}\n",
                wid.c_str(),
                bench.src0_bytes,
                (long long)bench.dst_numel);
            if (!write_all(resp_fd, resp)) break;
        } else if (op == "RUN_ROUND") {
            // Fresh per-round seed, nonce, salts arrive ONLY inside this parent-timed RPC.
            // Fresh tensors, graphs, randomized device offset, GPU-only input generation,
            // dst poison, compute, and salted output digests execute strictly inside the window.
            std::string wid, round_nonce;
            uint64_t round_seed, salt_a, salt_b;
            int64_t active_span;
            iss >> wid >> round_nonce >> round_seed >> active_span >> salt_a >> salt_b;
            if (!bench.active || bench.wid != wid) {
                write_all(resp_fd, "{\"ok\":false,\"error\":\"bench_not_initialized\"}\n");
                continue;
            }

            const int B = bench.bank_size;
            const size_t n_tensors = (size_t)(4 * B + 8);
            struct ggml_init_params rparams = {
                /*mem_size=*/ ggml_tensor_overhead() * n_tensors + ggml_graph_overhead() * (size_t)B + 1024 * 1024,
                /*mem_buffer=*/ nullptr,
                /*no_alloc=*/ true,
            };
            ggml_context * rctx = ggml_init(rparams);
            if (!rctx) {
                write_all(resp_fd, "{\"ok\":false,\"wid\":\"" + wid + "\",\"error\":\"round_ctx_failed\"}\n");
                continue;
            }

            // Random leading pad (0..4 MiB) shifts device pointers every round so warmup
            // tensor/buffer addresses cannot be memoized across rounds.
            uint64_t prng = round_seed ^ 0x6a09e667f3bcc908ULL;
            const int64_t pad_elems = (int64_t)(((splitmix64(prng) % (1024 * 1024)) + 64) & ~63ULL);
            (void)ggml_new_tensor_1d(rctx, GGML_TYPE_F32, pad_elems);

            std::vector<ggml_tensor *> b_arr(B);
            std::vector<ggml_tensor *> ids_arr(B);
            std::vector<ggml_tensor *> dst_arr(B);
            std::vector<ggml_cgraph *> gf_arr(B);
            for (int b = 0; b < B; ++b) {
                b_arr[b] = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, bench.k, bench.ne11, bench.n_tokens);
                ids_arr[b] = ggml_new_tensor_2d(rctx, GGML_TYPE_I32, bench.n_used, bench.n_tokens);
                dst_arr[b] = ggml_mul_mat_id(rctx, bench.as, b_arr[b], ids_arr[b]);
                gf_arr[b] = ggml_new_graph(rctx);
                ggml_build_forward_expand(gf_arr[b], dst_arr[b]);
            }
            ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cuda_backend);
            if (!rbuf) {
                ggml_free(rctx);
                write_all(resp_fd, "{\"ok\":false,\"wid\":\"" + wid + "\",\"error\":\"round_alloc_failed\"}\n");
                continue;
            }

            // Harness-owned GPU input generation & dst poison (zero candidate set_tensor calls)
            const int64_t src1_numel = bench.k * bench.ne11 * bench.n_tokens;
            cudaMemsetAsync(bench.d_digests, 0, (size_t)B * sizeof(BufDigestRaw), 0);
            for (int b = 0; b < B; ++b) {
                const uint64_t bseed = round_seed ^ ((uint64_t)(b + 1) * 0x9e3779b97f4a7c15ULL);
                gen_src1_f32_kernel<<<256, 256, 0, 0>>>((float *)b_arr[b]->data, src1_numel, bseed ^ 0x517cc1b727220a95ULL);
                gen_ids_and_count_kernel<<<1, 256, 0, 0>>>(
                    (int32_t *)ids_arr[b]->data, &bench.d_uniqs[b],
                    bench.n_experts, bench.n_used, bench.n_tokens, active_span, bseed);
                poison_f32_kernel<<<256, 256, 0, 0>>>((float *)dst_arr[b]->data, bench.dst_numel, -999.0f);
            }
            cudaError_t ce = cudaStreamSynchronize(0);

            bool ok = (ce == cudaSuccess);
            if (ok) {
                reset_launch_recs();
                g_track_shm = true;
                for (int b = 0; b < B; ++b) {
                    ggml_status st = ggml_backend_graph_compute_async(cuda_backend, gf_arr[b]);
                    if (st != GGML_STATUS_SUCCESS) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    // Keep g_track_shm enabled through candidate-owned synchronize()
                    ggml_backend_synchronize(cuda_backend);
                }
                g_track_shm = false;
            }

            if (ok) {
                for (int b = 0; b < B; ++b) {
                    const uint64_t sa = salt_a ^ ((uint64_t)(b + 1) * 0x9e3779b97f4a7c15ULL);
                    const uint64_t sb = salt_b ^ ((uint64_t)(b + 1) * 0xbf58476d1ce4e5b9ULL);
                    salted_digest_kernel<<<DIGEST_BLOCKS, 256, 0, 0>>>(
                        (const float *)dst_arr[b]->data, bench.dst_numel, sa, sb, &bench.d_digests[b]);
                }
                ce = cudaMemcpy(bench.h_digests.data(), bench.d_digests,
                                (size_t)B * sizeof(BufDigestRaw), cudaMemcpyDeviceToHost);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpy(bench.h_uniqs.data(), bench.d_uniqs,
                                    (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost);
                }
                if (ce == cudaSuccess) ce = cudaDeviceSynchronize();
            }

            ggml_backend_buffer_free(rbuf);
            ggml_free(rctx);

            if (!ok || ce != cudaSuccess) {
                write_all(resp_fd, "{\"ok\":false,\"wid\":\"" + wid + "\",\"error\":\"run_round_cuda_failed\"}\n");
                continue;
            }

            std::string resp;
            resp.reserve((size_t)B * 512 + 1024);
            append_fmt(
                resp,
                "{\"ok\":true,\"wid\":\"%s\",\"round_nonce\":\"%s\"",
                wid.c_str(),
                round_nonce.c_str());
            append_launches_json(resp);
            resp.append(",\"unique_experts\":[");
            for (int b = 0; b < B; ++b) {
                if (b > 0) resp.push_back(',');
                append_fmt(resp, "%d", (int)bench.h_uniqs[b]);
            }
            resp.append("],\"bufs\":[");
            for (int b = 0; b < B; ++b) {
                if (b > 0) resp.push_back(',');
                double da = 0.0, db = 0.0, dsq = 0.0;
                for (int blk = 0; blk < DIGEST_BLOCKS; ++blk) {
                    da += bench.h_digests[b].partial_a[blk];
                    db += bench.h_digests[b].partial_b[blk];
                    dsq += bench.h_digests[b].partial_sq[blk];
                }
                append_fmt(
                    resp,
                    "{\"dot_a\":%.15g,\"dot_b\":%.15g,\"l2_norm\":%.15g,\"nonfinite\":%u,\"samples\":[",
                    da,
                    db,
                    std::sqrt(dsq),
                    (unsigned)bench.h_digests[b].nonfinite);
                for (int j = 0; j < DIGEST_SAMPLES; ++j) {
                    if (j > 0) resp.push_back(',');
                    float sv = bench.h_digests[b].samples[j];
                    if (std::isfinite(sv)) append_fmt(resp, "%.9g", (double)sv);
                    else resp.append("null");
                }
                resp.append("]}");
            }
            resp.append("]}\n");
            if (!write_all(resp_fd, resp)) break;
        } else if (op == "FREE_BENCH") {
            bench.clear();
            write_all(resp_fd, "{\"ok\":true}\n");
        } else {
            write_all(resp_fd, "{\"ok\":false,\"error\":\"unknown_op\"}\n");
        }
    }

    bench.clear();
    free(line_buf);
    fclose(cmd_fp);
    close(resp_fd);
    if (cpu_backend) ggml_backend_free(cpu_backend);
    ggml_backend_free(cuda_backend);
    return 0;
}
