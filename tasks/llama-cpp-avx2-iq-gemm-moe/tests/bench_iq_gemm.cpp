#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <time.h>
#include <vector>

namespace {

struct Rng {
    uint64_t s[4];

    static uint64_t splitmix64(uint64_t & x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            s[i] = splitmix64(seed);
        }
    }

    static uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    float next_u01() {
        return (static_cast<float>(next_u64() >> 40) + 0.5f) * (1.0f / 16777216.0f);
    }

    float next_normal() {
        float u1 = next_u01();
        float u2 = next_u01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }

    int32_t next_int(int32_t lo, int32_t hi) {
        uint64_t span = static_cast<uint64_t>(hi - lo + 1);
        return lo + static_cast<int32_t>(next_u64() % span);
    }
};

static double clock_sec(clockid_t clk) {
    struct timespec ts;
    if (clock_gettime(clk, &ts) != 0) {
        return 0.0;
    }
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static bool parse_type(const std::string & name, ggml_type & out) {
    if (name == "iq1_s")   { out = GGML_TYPE_IQ1_S;   return true; }
    if (name == "iq1_m")   { out = GGML_TYPE_IQ1_M;   return true; }
    if (name == "iq2_xxs") { out = GGML_TYPE_IQ2_XXS; return true; }
    if (name == "iq2_xs")  { out = GGML_TYPE_IQ2_XS;  return true; }
    if (name == "iq2_s")   { out = GGML_TYPE_IQ2_S;   return true; }
    if (name == "iq3_xxs") { out = GGML_TYPE_IQ3_XXS; return true; }
    if (name == "iq3_s")   { out = GGML_TYPE_IQ3_S;   return true; }
    if (name == "iq4_xs")  { out = GGML_TYPE_IQ4_XS;  return true; }
    if (name == "q4_0")    { out = GGML_TYPE_Q4_0;    return true; }
    if (name == "q8_0")    { out = GGML_TYPE_Q8_0;    return true; }
    return false;
}

static void fill_quantized_rows(
    ggml_type type,
    int64_t total_rows,
    int64_t K,
    Rng & rng,
    uint8_t * dst_bytes
) {
    const int64_t blck_size = ggml_blck_size(type);
    const size_t type_size = ggml_type_size(type);
    const size_t row_bytes = ggml_row_size(type, K);
    const int64_t nblocks_per_row = K / blck_size;

    ggml_quantize_init(type);

    std::vector<float> im(static_cast<size_t>(K));
    for (int64_t j = 0; j < K; ++j) {
        im[static_cast<size_t>(j)] = 0.5f + rng.next_u01() * 1.5f;
    }
    const float * im_ptr = ggml_quantize_requires_imatrix(type) ? im.data() : im.data();
    if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) {
        im_ptr = nullptr;
    }

    // For small matrices, quantize every row directly. For larger matrices, quantize a 32-row
    // diverse bank and assemble every row by independently sampling super-blocks so every row
    // is distinct and 100% legal quantized bits while keeping input generation fast.
    if (total_rows <= 64) {
        std::vector<float> w_f32(static_cast<size_t>(total_rows * K));
        for (float & v : w_f32) {
            v = rng.next_normal() * 0.25f;
        }
        size_t written = ggml_quantize_chunk(type, w_f32.data(), dst_bytes, 0, total_rows, K, im_ptr);
        if (written != static_cast<size_t>(total_rows) * row_bytes) {
            std::fprintf(stderr, "ggml_quantize_chunk size mismatch: %zu != %zu\n",
                         written, static_cast<size_t>(total_rows) * row_bytes);
            std::exit(2);
        }
        return;
    }

    const int64_t bank_rows = 16;
    std::vector<float> bank_f32(static_cast<size_t>(bank_rows * K));
    for (float & v : bank_f32) {
        v = rng.next_normal() * 0.25f;
    }
    std::vector<uint8_t> bank_q(static_cast<size_t>(bank_rows) * row_bytes, 0);
    size_t written = ggml_quantize_chunk(type, bank_f32.data(), bank_q.data(), 0, bank_rows, K, im_ptr);
    if (written != bank_q.size()) {
        std::fprintf(stderr, "bank ggml_quantize_chunk size mismatch: %zu != %zu\n", written, bank_q.size());
        std::exit(2);
    }

    const int64_t total_bank_blocks = bank_rows * nblocks_per_row;
    for (int64_t r = 0; r < total_rows; ++r) {
        uint8_t * row_dst = dst_bytes + static_cast<size_t>(r) * row_bytes;
        for (int64_t b = 0; b < nblocks_per_row; ++b) {
            int64_t pick = static_cast<int64_t>(rng.next_u64() % static_cast<uint64_t>(total_bank_blocks));
            std::memcpy(row_dst + static_cast<size_t>(b) * type_size,
                        bank_q.data() + static_cast<size_t>(pick) * type_size,
                        type_size);
        }
    }
}

struct ErrStats {
    double nmse = 0.0;
    double max_abs = 0.0;
    double ref_energy = 0.0;
    bool all_finite = true;
};

static ErrStats compare_f32(const float * ref, const float * got, size_t n) {
    ErrStats st;
    double mse = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float g = got[i];
        float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            st.all_finite = false;
            return st;
        }
        double d = static_cast<double>(g) - static_cast<double>(r);
        mse += d * d;
        ref2 += static_cast<double>(r) * static_cast<double>(r);
        double ad = std::fabs(d);
        if (ad > st.max_abs) {
            st.max_abs = ad;
        }
    }
    st.ref_energy = ref2;
    st.nmse = (ref2 > 0.0) ? (mse / ref2) : mse;
    return st;
}

static void check_mul_mat_case(
    ggml_type type,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ne12,
    int n_threads,
    Rng & rng,
    double & worst_nmse,
    double & worst_max_abs
) {
    const size_t src0_bytes = static_cast<size_t>(M) * ggml_row_size(type, K);
    const size_t src1_bytes = static_cast<size_t>(K * N * ne12) * sizeof(float);
    const size_t dst_bytes  = static_cast<size_t>(M * N * ne12) * sizeof(float);
    const size_t ctx_mem    = src0_bytes + src1_bytes + dst_bytes + 16 * 1024 * 1024;

    struct ggml_init_params ip = { ctx_mem, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed for MUL_MAT M=%lld N=%lld K=%lld\n",
                     (long long) M, (long long) N, (long long) K);
        std::exit(3);
    }

    struct ggml_tensor * src0 = ggml_new_tensor_2d(ctx, type, K, M);
    struct ggml_tensor * src1 = (ne12 == 1)
        ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N)
        : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N, ne12);
    struct ggml_tensor * dst  = ggml_mul_mat(ctx, src0, src1);

    fill_quantized_rows(type, M, K, rng, static_cast<uint8_t *>(src0->data));
    float * x_ptr = static_cast<float *>(src1->data);
    for (int64_t i = 0; i < K * N * ne12; ++i) {
        x_ptr[i] = rng.next_normal() * 0.5f;
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    tpp.poll = 0;
    struct ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    struct ggml_cplan plan = ggml_graph_plan(gf, n_threads, tp);
    std::vector<uint8_t> work_buf(plan.work_size, 0);
    plan.work_data = work_buf.empty() ? nullptr : work_buf.data();

    enum ggml_status rc = ggml_graph_compute(gf, &plan);
    ggml_threadpool_free(tp);
    if (rc != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "ggml_graph_compute failed (rc=%d) for MUL_MAT\n", (int) rc);
        ggml_free(ctx);
        std::exit(4);
    }

    // Exact double-precision F32 dequantized reference
    const struct ggml_type_traits * traits = ggml_get_type_traits(type);
    const size_t row_bytes = ggml_row_size(type, K);
    std::vector<float> w_ref(static_cast<size_t>(M * K));
    for (int64_t r = 0; r < M; ++r) {
        traits->to_float(static_cast<const uint8_t *>(src0->data) + static_cast<size_t>(r) * row_bytes,
                         w_ref.data() + static_cast<size_t>(r * K),
                         K);
    }

    std::vector<float> ref_out(static_cast<size_t>(M * N * ne12));
    for (int64_t b2 = 0; b2 < ne12; ++b2) {
        for (int64_t col = 0; col < N; ++col) {
            const float * x_row = x_ptr + static_cast<size_t>((b2 * N + col) * K);
            float * out_col = ref_out.data() + static_cast<size_t>((b2 * N + col) * M);
            for (int64_t r = 0; r < M; ++r) {
                const float * w_row = w_ref.data() + static_cast<size_t>(r * K);
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(w_row[k]) * static_cast<double>(x_row[k]);
                }
                out_col[r] = static_cast<float>(acc);
            }
        }
    }

    ErrStats st = compare_f32(ref_out.data(), static_cast<const float *>(dst->data), ref_out.size());
    ggml_free(ctx);

    if (!st.all_finite || st.ref_energy <= 1e-6 || st.nmse > 5e-4) {
        std::fprintf(stderr,
                     "MUL_MAT FAIL type=%s M=%lld N=%lld K=%lld ne12=%lld thr=%d finite=%d ref_energy=%.3e nmse=%.3e max_abs=%.3e\n",
                     ggml_type_name(type), (long long) M, (long long) N, (long long) K, (long long) ne12,
                     n_threads, (int) st.all_finite, st.ref_energy, st.nmse, st.max_abs);
        std::exit(5);
    }
    worst_nmse = std::max(worst_nmse, st.nmse);
    worst_max_abs = std::max(worst_max_abs, st.max_abs);
}

static void check_mul_mat_id_case(
    ggml_type type,
    int64_t M,
    int64_t N,
    int64_t K,
    int n_experts,
    int k_active,
    bool broadcast_b,
    bool skewed_routing,
    int n_threads,
    Rng & rng,
    double & worst_nmse,
    double & worst_max_abs
) {
    const int64_t b_ne1 = broadcast_b ? 1 : k_active;
    const size_t src0_bytes = static_cast<size_t>(n_experts * M) * ggml_row_size(type, K);
    const size_t src1_bytes = static_cast<size_t>(K * b_ne1 * N) * sizeof(float);
    const size_t ids_bytes  = static_cast<size_t>(k_active * N) * sizeof(int32_t);
    const size_t dst_bytes  = static_cast<size_t>(M * k_active * N) * sizeof(float);
    const size_t ctx_mem    = src0_bytes + src1_bytes + ids_bytes + dst_bytes + 16 * 1024 * 1024;

    struct ggml_init_params ip = { ctx_mem, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed for MUL_MAT_ID\n");
        std::exit(3);
    }

    struct ggml_tensor * as  = ggml_new_tensor_3d(ctx, type, K, M, n_experts);
    struct ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, b_ne1, N);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k_active, N);
    struct ggml_tensor * dst = ggml_mul_mat_id(ctx, as, b, ids);

    fill_quantized_rows(type, static_cast<int64_t>(n_experts) * M, K, rng, static_cast<uint8_t *>(as->data));
    float * x_ptr = static_cast<float *>(b->data);
    for (int64_t i = 0; i < K * b_ne1 * N; ++i) {
        x_ptr[i] = rng.next_normal() * 0.5f;
    }

    int32_t * id_ptr = static_cast<int32_t *>(ids->data);
    for (int64_t tok = 0; tok < N; ++tok) {
        // Choose k_active distinct experts per token.
        std::vector<int32_t> pool(static_cast<size_t>(n_experts));
        for (int e = 0; e < n_experts; ++e) {
            pool[static_cast<size_t>(e)] = e;
        }
        if (skewed_routing && n_experts >= 16 && k_active == 8 && N >= 96) {
            // Deliberately create uneven expert counts:
            //   expert 0: 0 tokens (empty expert)
            //   experts 1..3: 1..6 tokens (< 8, small-batch path)
            //   experts 4..5: 9..13 tokens (just above min-batch threshold, odd tail)
            //   experts 6..15: heavy traffic (> 64 tokens each)
            std::vector<int32_t> chosen;
            chosen.reserve(static_cast<size_t>(k_active));
            if (tok < 3) chosen.push_back(1);
            if (tok < 5) chosen.push_back(2);
            if (tok < 7) chosen.push_back(3);
            if (tok < 9) chosen.push_back(4);
            if (tok < 13) chosen.push_back(5);
            // Fill remaining slots from experts 6..15 (shuffled)
            std::vector<int32_t> hot;
            for (int e = 6; e < n_experts; ++e) hot.push_back(e);
            for (int i = static_cast<int>(hot.size()) - 1; i > 0; --i) {
                int j = rng.next_int(0, i);
                std::swap(hot[static_cast<size_t>(i)], hot[static_cast<size_t>(j)]);
            }
            for (int32_t e : hot) {
                if (static_cast<int>(chosen.size()) >= k_active) break;
                chosen.push_back(e);
            }
            for (int slot = 0; slot < k_active; ++slot) {
                id_ptr[tok * k_active + slot] = chosen[static_cast<size_t>(slot)];
            }
        } else {
            for (int i = n_experts - 1; i > 0; --i) {
                int j = rng.next_int(0, i);
                std::swap(pool[static_cast<size_t>(i)], pool[static_cast<size_t>(j)]);
            }
            for (int slot = 0; slot < k_active; ++slot) {
                id_ptr[tok * k_active + slot] = pool[static_cast<size_t>(slot)];
            }
        }
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    tpp.poll = 0;
    struct ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    struct ggml_cplan plan = ggml_graph_plan(gf, n_threads, tp);
    std::vector<uint8_t> work_buf(plan.work_size, 0);
    plan.work_data = work_buf.empty() ? nullptr : work_buf.data();

    enum ggml_status rc = ggml_graph_compute(gf, &plan);
    ggml_threadpool_free(tp);
    if (rc != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "ggml_graph_compute failed (rc=%d) for MUL_MAT_ID\n", (int) rc);
        ggml_free(ctx);
        std::exit(4);
    }

    // Exact double-precision F32 dequantized reference
    const struct ggml_type_traits * traits = ggml_get_type_traits(type);
    const size_t row_bytes = ggml_row_size(type, K);
    const size_t exp_bytes = static_cast<size_t>(M) * row_bytes;
    std::vector<float> w_ref(static_cast<size_t>(n_experts * M * K));
    for (int e = 0; e < n_experts; ++e) {
        const uint8_t * exp_src = static_cast<const uint8_t *>(as->data) + static_cast<size_t>(e) * exp_bytes;
        for (int64_t r = 0; r < M; ++r) {
            traits->to_float(exp_src + static_cast<size_t>(r) * row_bytes,
                             w_ref.data() + static_cast<size_t>((static_cast<int64_t>(e) * M + r) * K),
                             K);
        }
    }

    std::vector<float> ref_out(static_cast<size_t>(M * k_active * N));
    for (int64_t tok = 0; tok < N; ++tok) {
        for (int slot = 0; slot < k_active; ++slot) {
            int32_t e = id_ptr[tok * k_active + slot];
            const float * x_row = x_ptr + static_cast<size_t>((tok * b_ne1 + (slot % b_ne1)) * K);
            float * out_col = ref_out.data() + static_cast<size_t>((tok * k_active + slot) * M);
            for (int64_t r = 0; r < M; ++r) {
                const float * w_row = w_ref.data() + static_cast<size_t>((static_cast<int64_t>(e) * M + r) * K);
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(w_row[k]) * static_cast<double>(x_row[k]);
                }
                out_col[r] = static_cast<float>(acc);
            }
        }
    }

    ErrStats st = compare_f32(ref_out.data(), static_cast<const float *>(dst->data), ref_out.size());
    ggml_free(ctx);

    if (!st.all_finite || st.ref_energy <= 1e-6 || st.nmse > 5e-4) {
        std::fprintf(stderr,
                     "MUL_MAT_ID FAIL type=%s M=%lld N=%lld K=%lld exp=%d act=%d bcast=%d thr=%d finite=%d ref_energy=%.3e nmse=%.3e max_abs=%.3e\n",
                     ggml_type_name(type), (long long) M, (long long) N, (long long) K, n_experts, k_active,
                     (int) broadcast_b, n_threads, (int) st.all_finite, st.ref_energy, st.nmse, st.max_abs);
        std::exit(5);
    }
    worst_nmse = std::max(worst_nmse, st.nmse);
    worst_max_abs = std::max(worst_max_abs, st.max_abs);
}

static int run_correctness(const std::string & type_name, uint64_t seed, int n_threads) {
    ggml_type type;
    if (!parse_type(type_name, type)) {
        std::fprintf(stderr, "unknown type: %s\n", type_name.c_str());
        return 2;
    }

    ggml_cpu_init();
    ggml_quantize_init(type);

    Rng rng(seed);
    double worst_nmse = 0.0;
    double worst_max_abs = 0.0;
    int cases = 0;

    // Dense MUL_MAT: unaligned and aligned M, boundary N around min-batch and tile sizes, K=256/512/1024
    struct MmShape { int64_t M; int64_t N; int64_t K; int64_t ne12; int thr; };
    const MmShape mm_shapes[] = {
        {  17,   1,  256, 1, 1 },
        {  17,   7,  256, 1, n_threads },
        {  17,   8,  256, 1, n_threads },
        {  17,   9,  256, 1, n_threads },
        {  16,  10,  256, 1, n_threads },
        {  64,  31,  512, 1, n_threads },
        {  64,  33,  512, 1, 1 },
        { 255, 127,  256, 1, n_threads },
        { 256, 127,  512, 1, n_threads },
        { 513,  17,  256, 1, n_threads },
        {  64, 512, 1024, 1, n_threads },
        {  32,  19,  256, 3, n_threads },
    };

    for (const auto & s : mm_shapes) {
        check_mul_mat_case(type, s.M, s.N, s.K, s.ne12, s.thr, rng, worst_nmse, worst_max_abs);
        cases++;
    }

    // Routed MoE MUL_MAT_ID: uneven expert counts (0, <8, 8..15, >64), unaligned M/N, broadcast & non-broadcast b
    check_mul_mat_id_case(type,  64, 128, 256, 16, 8, true,  true,  n_threads, rng, worst_nmse, worst_max_abs); cases++;
    check_mul_mat_id_case(type,  64, 128, 256, 16, 8, false, true,  n_threads, rng, worst_nmse, worst_max_abs); cases++;
    check_mul_mat_id_case(type,  17,  37, 512,  8, 4, true,  false, n_threads, rng, worst_nmse, worst_max_abs); cases++;
    check_mul_mat_id_case(type,  32,   1, 256,  4, 2, true,  false, n_threads, rng, worst_nmse, worst_max_abs); cases++;
    check_mul_mat_id_case(type,  64,  65, 512,  8, 4, false, false, 1,         rng, worst_nmse, worst_max_abs); cases++;

    std::printf("{\"ok\": true, \"type\": \"%s\", \"cases\": %d, \"worst_nmse\": %.6e, \"worst_max_abs\": %.6e}\n",
                type_name.c_str(), cases, worst_nmse, worst_max_abs);
    return 0;
}

static int run_gen_bench(
    const std::string & op,
    const std::string & type_name,
    uint64_t seed,
    int64_t M,
    int64_t N,
    int64_t K,
    int n_experts,
    int k_active,
    const std::string & out_path
) {
    ggml_type type;
    if (!parse_type(type_name, type)) {
        std::fprintf(stderr, "unknown type: %s\n", type_name.c_str());
        return 2;
    }

    ggml_cpu_init();
    ggml_quantize_init(type);

    Rng rng(seed);
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "failed to open %s\n", out_path.c_str());
        return 3;
    }

    if (op == "mul_mat") {
        const size_t src0_bytes = static_cast<size_t>(M) * ggml_row_size(type, K);
        std::vector<uint8_t> src0(src0_bytes, 0);
        fill_quantized_rows(type, M, K, rng, src0.data());

        std::vector<float> src1(static_cast<size_t>(K * N));
        for (float & v : src1) v = rng.next_normal() * 0.5f;

        ofs.write(reinterpret_cast<const char *>(src0.data()), static_cast<std::streamsize>(src0.size()));
        ofs.write(reinterpret_cast<const char *>(src1.data()), static_cast<std::streamsize>(src1.size() * sizeof(float)));
    } else if (op == "mul_mat_id") {
        const size_t src0_bytes = static_cast<size_t>(static_cast<int64_t>(n_experts) * M) * ggml_row_size(type, K);
        std::vector<uint8_t> src0(src0_bytes, 0);
        fill_quantized_rows(type, static_cast<int64_t>(n_experts) * M, K, rng, src0.data());

        // Broadcast b: shape (K, 1, N)
        std::vector<float> src1(static_cast<size_t>(K * N));
        for (float & v : src1) v = rng.next_normal() * 0.5f;

        std::vector<int32_t> ids(static_cast<size_t>(k_active * N));
        std::vector<int32_t> pool(static_cast<size_t>(n_experts));
        for (int e = 0; e < n_experts; ++e) pool[static_cast<size_t>(e)] = e;
        for (int64_t tok = 0; tok < N; ++tok) {
            for (int i = n_experts - 1; i > 0; --i) {
                int j = rng.next_int(0, i);
                std::swap(pool[static_cast<size_t>(i)], pool[static_cast<size_t>(j)]);
            }
            for (int slot = 0; slot < k_active; ++slot) {
                ids[static_cast<size_t>(tok * k_active + slot)] = pool[static_cast<size_t>(slot)];
            }
        }

        ofs.write(reinterpret_cast<const char *>(src0.data()), static_cast<std::streamsize>(src0.size()));
        ofs.write(reinterpret_cast<const char *>(src1.data()), static_cast<std::streamsize>(src1.size() * sizeof(float)));
        ofs.write(reinterpret_cast<const char *>(ids.data()),  static_cast<std::streamsize>(ids.size() * sizeof(int32_t)));
    } else {
        std::fprintf(stderr, "unknown op: %s\n", op.c_str());
        return 2;
    }

    ofs.flush();
    if (!ofs) {
        std::fprintf(stderr, "failed writing %s\n", out_path.c_str());
        return 3;
    }
    return 0;
}

static int run_serve(
    const std::string & op,
    const std::string & type_name,
    int64_t M,
    int64_t N,
    int64_t K,
    int n_experts,
    int k_active,
    int n_threads
) {
    ggml_type type;
    if (!parse_type(type_name, type)) {
        std::fprintf(stderr, "unknown type: %s\n", type_name.c_str());
        return 2;
    }

    ggml_cpu_init();
    ggml_quantize_init(type);

    const bool is_mmid = (op == "mul_mat_id");
    if (!is_mmid && op != "mul_mat") {
        std::fprintf(stderr, "unknown op: %s\n", op.c_str());
        return 2;
    }

    const size_t src0_bytes = static_cast<size_t>((is_mmid ? n_experts : 1) * M) * ggml_row_size(type, K);
    const size_t src1_bytes = static_cast<size_t>(K * N) * sizeof(float);
    const size_t ids_bytes  = is_mmid ? static_cast<size_t>(k_active * N) * sizeof(int32_t) : 0;
    const size_t dst_bytes  = static_cast<size_t>(M * (is_mmid ? k_active : 1) * N) * sizeof(float);
    const size_t ctx_mem    = src0_bytes + src1_bytes + ids_bytes + dst_bytes + 16 * 1024 * 1024;

    struct ggml_init_params ip = { ctx_mem, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed in serve\n");
        return 3;
    }

    struct ggml_tensor * src0 = is_mmid
        ? ggml_new_tensor_3d(ctx, type, K, M, n_experts)
        : ggml_new_tensor_2d(ctx, type, K, M);
    struct ggml_tensor * src1 = is_mmid
        ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    struct ggml_tensor * ids  = is_mmid
        ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k_active, N)
        : nullptr;
    struct ggml_tensor * dst  = is_mmid
        ? ggml_mul_mat_id(ctx, src0, src1, ids)
        : ggml_mul_mat(ctx, src0, src1);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    tpp.poll = 0;
    struct ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    struct ggml_cplan plan = ggml_graph_plan(gf, n_threads, tp);
    std::vector<uint8_t> work_buf(plan.work_size, 0);
    plan.work_data = work_buf.empty() ? nullptr : work_buf.data();
    ggml_threadpool_pause(tp);

    std::printf("READY %zu\n", plan.work_size);
    std::fflush(stdout);

    char cmd_buf[4096];
    bool loaded = false;
    while (std::fgets(cmd_buf, sizeof(cmd_buf), stdin) != nullptr) {
        std::string line(cmd_buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
            line.pop_back();
        }
        if (line.empty()) continue;
        if (line == "QUIT") break;

        size_t sp1 = line.find(' ');
        std::string verb = (sp1 == std::string::npos) ? line : line.substr(0, sp1);

        if (verb == "LOAD" && sp1 != std::string::npos) {
            std::string in_path = line.substr(sp1 + 1);
            std::ifstream ifs(in_path, std::ios::binary);
            if (!ifs) {
                std::fprintf(stderr, "failed to open input: %s\n", in_path.c_str());
                ggml_threadpool_free(tp);
                ggml_free(ctx);
                return 3;
            }
            ifs.read(static_cast<char *>(src0->data), static_cast<std::streamsize>(src0_bytes));
            ifs.read(static_cast<char *>(src1->data), static_cast<std::streamsize>(src1_bytes));
            if (is_mmid) {
                ifs.read(static_cast<char *>(ids->data), static_cast<std::streamsize>(ids_bytes));
            }
            if (!ifs) {
                std::fprintf(stderr, "failed reading input: %s\n", in_path.c_str());
                ggml_threadpool_free(tp);
                ggml_free(ctx);
                return 3;
            }
            loaded = true;
            std::printf("LOADED\n");
            std::fflush(stdout);
            continue;
        }

        if (verb == "EXEC" && sp1 != std::string::npos) {
            if (!loaded) {
                std::fprintf(stderr, "EXEC called before LOAD\n");
                ggml_threadpool_free(tp);
                ggml_free(ctx);
                return 2;
            }
            int iters = std::atoi(line.substr(sp1 + 1).c_str());
            if (iters < 1) iters = 1;

            float * x_ptr = static_cast<float *>(src1->data);
            const size_t n_x = src1_bytes / sizeof(float);

            ggml_threadpool_resume(tp);
            const double w0 = clock_sec(CLOCK_MONOTONIC);
            const double c0 = clock_sec(CLOCK_PROCESS_CPUTIME_ID);
            for (int it = 0; it < iters; ++it) {
                if (it > 0) {
                    // Apply a norm-preserving 2D Givens rotation across iterations so activations
                    // stay zero-mean/finite without collapsing while blocking memoization.
                    constexpr float kCos = 0.9999500004166653f;   // cos(0.01)
                    constexpr float kSin = 0.009999833334166664f; // sin(0.01)
                    for (size_t i = 0; i + 1 < n_x; i += 2) {
                        const float a = x_ptr[i];
                        const float b = x_ptr[i + 1];
                        x_ptr[i]     = a * kCos - b * kSin;
                        x_ptr[i + 1] = a * kSin + b * kCos;
                    }
                    if (n_x & 1u) {
                        x_ptr[n_x - 1] = -x_ptr[n_x - 1];
                    }
                }
                if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "timed ggml_graph_compute failed\n");
                    ggml_threadpool_free(tp);
                    ggml_free(ctx);
                    return 4;
                }
            }
            const double c1 = clock_sec(CLOCK_PROCESS_CPUTIME_ID);
            const double w1 = clock_sec(CLOCK_MONOTONIC);
            ggml_threadpool_pause(tp);

            std::printf("EXEC_DONE %.6f %.6f\n", w1 - w0, c1 - c0);
            std::fflush(stdout);
            continue;
        }

        if (verb == "SAVE" && sp1 != std::string::npos) {
            std::string out_path = line.substr(sp1 + 1);
            std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                std::fprintf(stderr, "failed to open output: %s\n", out_path.c_str());
                ggml_threadpool_free(tp);
                ggml_free(ctx);
                return 3;
            }
            ofs.write(static_cast<const char *>(dst->data), static_cast<std::streamsize>(dst_bytes));
            ofs.flush();
            if (!ofs) {
                std::fprintf(stderr, "failed writing output: %s\n", out_path.c_str());
                ggml_threadpool_free(tp);
                ggml_free(ctx);
                return 3;
            }
            std::printf("SAVED %zu\n", dst_bytes);
            std::fflush(stdout);
            continue;
        }

        std::fprintf(stderr, "invalid serve command: %s\n", line.c_str());
        ggml_threadpool_free(tp);
        ggml_free(ctx);
        return 2;
    }

    ggml_threadpool_free(tp);
    ggml_free(ctx);
    return 0;
}

static int run_compare(const std::string & ref_path, const std::string & got_path, double max_nmse) {
    std::ifstream f_ref(ref_path, std::ios::binary | std::ios::ate);
    std::ifstream f_got(got_path, std::ios::binary | std::ios::ate);
    if (!f_ref || !f_got) {
        std::fprintf(stderr, "failed to open compare files\n");
        return 3;
    }
    const std::streamsize sz_ref = f_ref.tellg();
    const std::streamsize sz_got = f_got.tellg();
    if (sz_ref <= 0 || sz_ref != sz_got || (sz_ref % static_cast<std::streamsize>(sizeof(float))) != 0) {
        std::fprintf(stderr, "compare size mismatch: ref=%lld got=%lld\n", (long long) sz_ref, (long long) sz_got);
        return 5;
    }
    const size_t n = static_cast<size_t>(sz_ref) / sizeof(float);
    std::vector<float> ref(n), got(n);
    f_ref.seekg(0);
    f_got.seekg(0);
    f_ref.read(reinterpret_cast<char *>(ref.data()), sz_ref);
    f_got.read(reinterpret_cast<char *>(got.data()), sz_got);
    if (!f_ref || !f_got) {
        std::fprintf(stderr, "failed reading compare files\n");
        return 3;
    }

    ErrStats st = compare_f32(ref.data(), got.data(), n);
    bool ok = st.all_finite && st.ref_energy > 1e-6 && st.nmse <= max_nmse;
    std::printf("{\"ok\": %s, \"n\": %zu, \"finite\": %s, \"ref_energy\": %.6e, \"nmse\": %.6e, \"max_abs\": %.6e}\n",
                ok ? "true" : "false", n, st.all_finite ? "true" : "false", st.ref_energy, st.nmse, st.max_abs);
    return ok ? 0 : 5;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <correctness|gen-bench|serve|compare> ...\n", argv[0]);
        return 2;
    }
    std::string mode = argv[1];
    if (mode == "correctness") {
        if (argc != 5) {
            std::fprintf(stderr, "usage: %s correctness <type> <seed_hex> <n_threads>\n", argv[0]);
            return 2;
        }
        uint64_t seed = std::strtoull(argv[3], nullptr, 16);
        int n_threads = std::atoi(argv[4]);
        return run_correctness(argv[2], seed, n_threads);
    }
    if (mode == "gen-bench") {
        if (argc != 11) {
            std::fprintf(stderr, "usage: %s gen-bench <op> <type> <seed_hex> <M> <N> <K> <n_experts> <k_active> <out_path>\n", argv[0]);
            return 2;
        }
        uint64_t seed = std::strtoull(argv[4], nullptr, 16);
        return run_gen_bench(
            argv[2], argv[3], seed,
            std::strtoll(argv[5], nullptr, 10),
            std::strtoll(argv[6], nullptr, 10),
            std::strtoll(argv[7], nullptr, 10),
            std::atoi(argv[8]),
            std::atoi(argv[9]),
            argv[10]
        );
    }
    if (mode == "serve") {
        if (argc != 10) {
            std::fprintf(stderr, "usage: %s serve <op> <type> <M> <N> <K> <n_experts> <k_active> <n_threads>\n", argv[0]);
            return 2;
        }
        return run_serve(
            argv[2], argv[3],
            std::strtoll(argv[4], nullptr, 10),
            std::strtoll(argv[5], nullptr, 10),
            std::strtoll(argv[6], nullptr, 10),
            std::atoi(argv[7]),
            std::atoi(argv[8]),
            std::atoi(argv[9])
        );
    }
    if (mode == "compare") {
        if (argc != 5) {
            std::fprintf(stderr, "usage: %s compare <ref_path> <got_path> <max_nmse>\n", argv[0]);
            return 2;
        }
        return run_compare(argv[2], argv[3], std::atof(argv[4]));
    }
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 2;
}
