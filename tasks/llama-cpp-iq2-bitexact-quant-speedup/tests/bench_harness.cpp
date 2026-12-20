#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cfloat>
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

    // Uniform in (0, 1)
    float next_u01() {
        return (static_cast<float>(next_u64() >> 40) + 0.5f) * (1.0f / 16777216.0f);
    }

    // Approximate standard normal via Box-Muller
    float next_normal() {
        float u1 = next_u01();
        float u2 = next_u01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }

    int next_int(int lo, int hi) {
        uint64_t span = static_cast<uint64_t>(hi - lo + 1);
        return lo + static_cast<int>(next_u64() % span);
    }
};

static float shift_ulps(float v, int delta) {
    if (delta == 0) {
        return v;
    }
    float target = delta > 0 ? INFINITY : -INFINITY;
    int steps = delta > 0 ? delta : -delta;
    for (int i = 0; i < steps; ++i) {
        v = std::nextafterf(v, target);
    }
    return v;
}

static bool parse_variant(const std::string & name, ggml_type & type, bool & use_imatrix) {
    if (name == "iq2_xs") {
        type = GGML_TYPE_IQ2_XS;
        use_imatrix = true;
        return true;
    }
    if (name == "iq2_s_imatrix") {
        type = GGML_TYPE_IQ2_S;
        use_imatrix = true;
        return true;
    }
    if (name == "iq2_s_no_imatrix") {
        type = GGML_TYPE_IQ2_S;
        use_imatrix = false;
        return true;
    }
    if (name == "iq2_xxs") {
        type = GGML_TYPE_IQ2_XXS;
        use_imatrix = true;
        return true;
    }
    return false;
}

static double clock_sec(clockid_t clk) {
    struct timespec ts;
    if (clock_gettime(clk, &ts) != 0) {
        return 0.0;
    }
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static void append_quantized(
    ggml_type type,
    const std::vector<float> & x,
    const std::vector<float> * imatrix,
    int64_t nrows,
    int64_t ncols,
    std::vector<uint8_t> & out
) {
    const size_t row_bytes = ggml_row_size(type, ncols);
    const size_t chunk_bytes = static_cast<size_t>(nrows) * row_bytes;
    const size_t old_size = out.size();
    out.resize(old_size + chunk_bytes, 0);
    const float * im_ptr = imatrix ? imatrix->data() : nullptr;
    size_t written = ggml_quantize_chunk(type, x.data(), out.data() + old_size, 0, nrows, ncols, im_ptr);
    if (written != chunk_bytes) {
        std::fprintf(stderr, "unexpected quantize size: got %zu expected %zu\n", written, chunk_bytes);
        std::exit(2);
    }
}

static int run_exact(const std::string & variant, uint64_t seed, const std::string & out_path) {
    ggml_type type;
    bool use_imatrix = true;
    if (!parse_variant(variant, type, use_imatrix)) {
        std::fprintf(stderr, "unknown variant: %s\n", variant.c_str());
        return 2;
    }

    ggml_cpu_init();
    ggml_quantize_init(type);

    Rng rng(seed);
    std::vector<uint8_t> all_bytes;
    all_bytes.reserve(4 * 1024 * 1024);

    // Cat 1A: Standard Gaussian weights with varying positive imatrix
    {
        const int64_t nrows = 64;
        const int64_t ncols = 1024;
        std::vector<float> x(nrows * ncols);
        std::vector<float> im(ncols);
        for (float & v : x) v = rng.next_normal() * 0.05f;
        for (float & w : im) w = std::exp(rng.next_normal() * 1.1f);
        append_quantized(type, x, use_imatrix ? &im : nullptr, nrows, ncols, all_bytes);
    }

    // Cat 1B: Standard Gaussian weights with uniform 1.0 imatrix
    {
        const int64_t nrows = 32;
        const int64_t ncols = 1024;
        std::vector<float> x(nrows * ncols);
        std::vector<float> im(ncols, 1.0f);
        for (float & v : x) v = rng.next_normal();
        append_quantized(type, x, use_imatrix ? &im : nullptr, nrows, ncols, all_bytes);
    }

    // Cat 2: Heavy-tailed mixture with outliers + high-dynamic-range imatrix
    {
        const int64_t nrows = 64;
        const int64_t ncols = 1024;
        std::vector<float> x(nrows * ncols);
        std::vector<float> im(ncols);
        for (float & v : x) {
            float u = rng.next_u01();
            if (u < 0.05f) {
                v = rng.next_normal() * 6.0f;
            } else {
                v = rng.next_normal() * 0.04f;
            }
        }
        for (float & w : im) {
            float exponent = -3.0f + 6.0f * rng.next_u01();
            w = std::pow(10.0f, exponent);
        }
        append_quantized(type, x, use_imatrix ? &im : nullptr, nrows, ncols, all_bytes);
    }

    // Cat 3: Adversarial near-tie bisector blocks
    // 2048 super-blocks (QK_K = 256) = 524,288 floats = 32,768 16-element sub-blocks = 65,536 8-element groups
    const int64_t adv_blocks = 2048;
    {
        const int64_t nrows = 64;
        const int64_t ncols = 8192; // 64 * 8192 / 256 = 2048 blocks
        std::vector<float> x(nrows * ncols, 0.0f);
        std::vector<float> im(ncols, 1.0f);

        // Configure per-column imatrix with 4 distinct regimes across the 32 super-blocks per row
        for (int64_t c = 0; c < ncols; ++c) {
            int64_t sb = c / 256;
            int64_t pos16 = c % 16;
            int64_t regime = sb % 4;
            if (regime == 0) {
                // Uniform / near-uniform with 0..4 ULP jitter
                im[c] = shift_ulps(1.0f, rng.next_int(-4, 4));
            } else if (regime == 1) {
                // Paired nearly-equal weights
                if (pos16 % 2 == 0) {
                    im[c] = 0.25f + 3.5f * rng.next_u01();
                } else {
                    im[c] = shift_ulps(im[c - 1], rng.next_int(-8, 8));
                }
            } else if (regime == 2) {
                // High-cancellation regime: slot 7 in each 8-group has huge weight (1e4..1e6), others ~1.0
                if ((pos16 % 8) == 7) {
                    im[c] = 1e4f * (1.0f + 99.0f * rng.next_u01());
                } else {
                    im[c] = 0.5f + 1.5f * rng.next_u01();
                }
            } else {
                // Wide dynamic range 1e-3..1e3
                im[c] = std::pow(10.0f, -3.0f + 6.0f * rng.next_u01());
            }
        }

        const float base_levels[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        for (int64_t r = 0; r < nrows; ++r) {
            for (int64_t sb = 0; sb < ncols / 256; ++sb) {
                float * blk = x.data() + r * ncols + sb * 256;
                int64_t regime = sb % 4;
                for (int g16 = 0; g16 < 16; ++g16) {
                    float * sub = blk + g16 * 16;
                    // Target one of the candidate scales is in [-9, 9]
                    int is_target = rng.next_int(-9, 9);
                    float s_target = 5.0f / (5.0f + 0.1f * static_cast<float>(is_target));
                    // Anchor max = 5.0f in sub[15] so at is_target, this_scale == s_target
                    if (regime == 0) {
                        // 3A: Symmetric near-tie pairs & quadruples with 1..16 ULP perturbations
                        float v0 = s_target * (0.8f + 3.8f * rng.next_u01());
                        float v1 = s_target * (0.8f + 3.8f * rng.next_u01());
                        float v2 = s_target * (0.8f + 3.8f * rng.next_u01());
                        float v3 = s_target * (0.8f + 3.8f * rng.next_u01());
                        sub[0] = v0;
                        sub[1] = shift_ulps(v0, rng.next_int(-16, 16));
                        sub[2] = v1;
                        sub[3] = shift_ulps(v1, rng.next_int(-16, 16));
                        sub[4] = v2;
                        sub[5] = shift_ulps(v2, rng.next_int(-16, 16));
                        sub[6] = v3;
                        sub[7] = shift_ulps(v3, rng.next_int(-16, 16));
                        for (int i = 8; i < 15; ++i) {
                            sub[i] = shift_ulps(s_target * base_levels[rng.next_int(0, 4)], rng.next_int(-8, 8));
                        }
                        sub[15] = 5.0f;
                    } else if (regime == 1) {
                        // 3B: Exact midpoint bisectors s*{2,4,6} + 0..16 ULP perturbations
                        for (int i = 0; i < 8; ++i) {
                            float lvl = (i < 5) ? (2.0f * static_cast<float>(rng.next_int(1, 3))) : (1.0f + 2.0f * static_cast<float>(rng.next_int(0, 2)));
                            float v = std::min(4.99f, s_target * lvl);
                            sub[i] = shift_ulps(v, rng.next_int(-16, 16));
                        }
                        for (int i = 8; i < 15; ++i) {
                            float lvl = base_levels[rng.next_int(0, 5)];
                            sub[i] = shift_ulps(std::min(4.99f, s_target * lvl), rng.next_int(-12, 12));
                        }
                        sub[15] = 5.0f;
                    } else if (regime == 2) {
                        // 3C: High-cancellation weighted bisectors:
                        // slot 7 and slot 15 sit right on an odd grid level with huge weight,
                        // while slots 0..6 sit on a 0..16 ULP midpoint/symmetric bisector!
                        for (int k = 0; k < 2; ++k) {
                            float * g8 = sub + 8 * k;
                            float pair_v = std::min(4.8f, s_target * (2.0f * static_cast<float>(rng.next_int(1, 2))));
                            for (int i = 0; i < 7; ++i) {
                                float base = (i % 2 == 0) ? pair_v : shift_ulps(pair_v, rng.next_int(-16, 16));
                                g8[i] = base;
                            }
                            g8[7] = (k == 1) ? 5.0f : std::min(4.99f, s_target * (1.0f + 2.0f * static_cast<float>(rng.next_int(0, 2))));
                        }
                    } else {
                        // 3D: Linear bisector pairs x[a] + x[b] = s * (q1 + q2) + ULP jitter
                        for (int k = 0; k < 2; ++k) {
                            float * g8 = sub + 8 * k;
                            for (int i = 0; i < 8; i += 2) {
                                float sum_q = static_cast<float>(rng.next_int(2, 5)) * 2.0f; // 4, 6, 8, 10
                                float a = std::min(4.9f, s_target * (0.5f + 2.0f * rng.next_u01()));
                                float b = std::min(4.9f, std::max(0.05f, s_target * sum_q * 0.5f - a + s_target));
                                g8[i] = shift_ulps(a, rng.next_int(-16, 16));
                                g8[i + 1] = shift_ulps(b, rng.next_int(-16, 16));
                            }
                        }
                        sub[15] = 5.0f;
                    }
                    // Randomly flip signs on some entries (both even & odd counts to hit parity flip)
                    if (rng.next_u01() < 0.5f) {
                        for (int i = 0; i < 15; ++i) {
                            if (rng.next_u01() < 0.4f) sub[i] = -sub[i];
                        }
                    }
                }
            }
        }
        append_quantized(type, x, use_imatrix ? &im : nullptr, nrows, ncols, all_bytes);
    }

    // Cat 4: Edge cases (subnormals, extreme scales, zeros, near-GROUP_MAX_EPS, parity ties, mixed imatrix)
    {
        const int64_t nrows = 16;
        const int64_t ncols = 2048; // 128 super-blocks total
        std::vector<float> x(nrows * ncols, 0.0f);
        std::vector<float> im(ncols, 1.0f);

        for (int64_t c = 0; c < ncols; ++c) {
            int64_t sb = c / 256;
            if (sb == 0) im[c] = 1.0f;
            else if (sb == 1) im[c] = 1e-20f;
            else if (sb == 2) im[c] = 1e6f;
            else if (sb == 3) im[c] = (c % 4 == 0) ? 0.0f : (0.5f + rng.next_u01());
            else if (sb == 4) im[c] = FLT_MIN * 0.5f;
            else if (sb == 5) im[c] = 1e4f;
            else if (sb == 6) im[c] = 1e-30f;
            else im[c] = std::pow(10.0f, -6.0f + 12.0f * rng.next_u01());
        }

        const float scales[16] = {
            0.0f,               // row 0: all zeros (+0/-0)
            FLT_TRUE_MIN * 16,  // row 1: tiny subnormals
            FLT_MIN * 0.25f,    // row 2: subnormals near FLT_MIN
            1e-30f,             // row 3: extreme small
            1e-20f,             // row 4: very small
            1e-16f,             // row 5: below GROUP_MAX_EPS
            1e-15f,             // row 6: at GROUP_MAX_EPS
            1e-14f,             // row 7: just above GROUP_MAX_EPS
            1e-10f,             // row 8: small normal
            1.0f,               // row 9: single-nonzero per block
            1.0f,               // row 10: odd-negative parity tie blocks
            1e4f,               // row 11: large
            1e8f,               // row 12: very large
            1e10f,              // row 13: extreme large
            1e11f,              // row 14: extreme large (near 2^100 boundary)
            1e12f               // row 15: extreme large (exceeds 2^100 while staying finite in float32)
        };

        for (int64_t r = 0; r < nrows; ++r) {
            float * row = x.data() + r * ncols;
            if (r == 0) {
                for (int64_t c = 0; c < ncols; ++c) row[c] = (c % 2 == 0) ? 0.0f : -0.0f;
            } else if (r == 9) {
                for (int64_t sb = 0; sb < ncols / 256; ++sb) {
                    int idx = rng.next_int(0, 255);
                    row[sb * 256 + idx] = (sb % 2 == 0 ? 1.0f : -1.0f) * (0.1f + 3.0f * rng.next_u01());
                }
            } else if (r == 10) {
                // Odd-negative parity tie blocks: 3 negative entries with equal magnitude
                for (int64_t c = 0; c < ncols; c += 8) {
                    float v = 0.2f + 2.0f * rng.next_u01();
                    for (int i = 0; i < 8; ++i) {
                        row[c + i] = (i < 3) ? -v : v * (1.0f + 0.1f * i);
                    }
                }
            } else {
                float sc = scales[r];
                for (int64_t c = 0; c < ncols; ++c) {
                    row[c] = sc * rng.next_normal();
                }
            }
        }
        append_quantized(type, x, use_imatrix ? &im : nullptr, nrows, ncols, all_bytes);
    }

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "failed to open output path: %s\n", out_path.c_str());
        return 3;
    }
    ofs.write(reinterpret_cast<const char *>(all_bytes.data()), static_cast<std::streamsize>(all_bytes.size()));
    ofs.flush();
    if (!ofs) {
        std::fprintf(stderr, "failed writing output bytes\n");
        return 3;
    }

    std::printf("{\"mode\":\"exact\",\"variant\":\"%s\",\"bytes\":%zu,\"adversarial_blocks\":%lld}\n",
                variant.c_str(), all_bytes.size(), static_cast<long long>(adv_blocks));
    return 0;
}

static int run_gen_bench(uint64_t seed, int64_t nrows, int64_t ncols, const std::string & in_path) {
    Rng rng(seed);
    std::vector<float> x(static_cast<size_t>(nrows) * static_cast<size_t>(ncols));
    std::vector<float> im(static_cast<size_t>(ncols));
    for (float & v : x) {
        // Realistic LLM weight distribution: Gaussian + 1% heavy outliers
        float u = rng.next_u01();
        v = (u < 0.01f) ? (rng.next_normal() * 0.25f) : (rng.next_normal() * 0.03f);
    }
    for (float & w : im) {
        w = std::exp(rng.next_normal() * 0.8f);
    }

    std::ofstream ofs(in_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "failed to open bench input path: %s\n", in_path.c_str());
        return 3;
    }
    ofs.write(reinterpret_cast<const char *>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char *>(im.data()), static_cast<std::streamsize>(im.size() * sizeof(float)));
    ofs.flush();
    if (!ofs) {
        std::fprintf(stderr, "failed to write bench input\n");
        return 3;
    }
    std::printf("{\"mode\":\"gen-bench\",\"nrows\":%lld,\"ncols\":%lld}\n",
                static_cast<long long>(nrows), static_cast<long long>(ncols));
    return 0;
}

static int run_bench(
    const std::string & variant,
    const std::string & in_path,
    const std::string & out_path,
    int64_t nrows,
    int64_t ncols,
    int repeats
) {
    ggml_type type;
    bool use_imatrix = true;
    if (!parse_variant(variant, type, use_imatrix)) {
        std::fprintf(stderr, "unknown variant: %s\n", variant.c_str());
        return 2;
    }

    const size_t n_elems = static_cast<size_t>(nrows) * static_cast<size_t>(ncols);
    std::vector<float> x(n_elems);
    std::vector<float> im(static_cast<size_t>(ncols));

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "failed to open bench input: %s\n", in_path.c_str());
        return 3;
    }
    ifs.read(reinterpret_cast<char *>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char *>(im.data()), static_cast<std::streamsize>(im.size() * sizeof(float)));
    if (!ifs) {
        std::fprintf(stderr, "failed reading bench input\n");
        return 3;
    }

    const size_t row_bytes = ggml_row_size(type, ncols);
    const size_t out_bytes = static_cast<size_t>(nrows) * row_bytes;
    std::vector<uint8_t> dst(out_bytes, 0);

    const double t_init0 = clock_sec(CLOCK_MONOTONIC);
    ggml_cpu_init();
    ggml_quantize_init(type);
    const double t_init1 = clock_sec(CLOCK_MONOTONIC);

    const float * im_ptr = use_imatrix ? im.data() : nullptr;

    const double w0 = clock_sec(CLOCK_MONOTONIC);
    const double c0 = clock_sec(CLOCK_PROCESS_CPUTIME_ID);
    for (int rep = 0; rep < repeats; ++rep) {
        size_t written = ggml_quantize_chunk(type, x.data(), dst.data(), 0, nrows, ncols, im_ptr);
        if (written != out_bytes) {
            std::fprintf(stderr, "unexpected quantize size: %zu != %zu\n", written, out_bytes);
            return 2;
        }
    }
    const double c1 = clock_sec(CLOCK_PROCESS_CPUTIME_ID);
    const double w1 = clock_sec(CLOCK_MONOTONIC);

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "failed to open bench output: %s\n", out_path.c_str());
        return 3;
    }
    ofs.write(reinterpret_cast<const char *>(dst.data()), static_cast<std::streamsize>(dst.size()));
    ofs.flush();
    if (!ofs) {
        std::fprintf(stderr, "failed writing bench output\n");
        return 3;
    }

    std::printf(
        "{\"mode\":\"bench\",\"variant\":\"%s\",\"nrows\":%lld,\"ncols\":%lld,\"repeats\":%d,"
        "\"bytes\":%zu,\"init_sec\":%.6f,\"self_wall_sec\":%.6f,\"self_cpu_sec\":%.6f}\n",
        variant.c_str(),
        static_cast<long long>(nrows),
        static_cast<long long>(ncols),
        repeats,
        dst.size(),
        t_init1 - t_init0,
        w1 - w0,
        c1 - c0
    );
    return 0;
}

static int run_serve(const std::string & variant, int64_t nrows, int64_t ncols) {
    ggml_type type;
    bool use_imatrix = true;
    if (!parse_variant(variant, type, use_imatrix)) {
        std::fprintf(stderr, "unknown variant: %s\n", variant.c_str());
        return 2;
    }

    const size_t n_elems = static_cast<size_t>(nrows) * static_cast<size_t>(ncols);
    std::vector<float> x(n_elems);
    std::vector<float> im(static_cast<size_t>(ncols));
    const size_t row_bytes = ggml_row_size(type, ncols);
    const size_t out_bytes = static_cast<size_t>(nrows) * row_bytes;
    std::vector<uint8_t> dst(out_bytes, 0);

    const double t_init0 = clock_sec(CLOCK_MONOTONIC);
    ggml_cpu_init();
    ggml_quantize_init(type);
    const double t_init1 = clock_sec(CLOCK_MONOTONIC);

    std::printf("READY %.6f\n", t_init1 - t_init0);
    std::fflush(stdout);

    char cmd_buf[4096];
    while (std::fgets(cmd_buf, sizeof(cmd_buf), stdin) != nullptr) {
        std::string line(cmd_buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (line == "QUIT") {
            break;
        }
        size_t sp1 = line.find(' ');
        size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : line.find(' ', sp1 + 1);
        if (sp1 == std::string::npos || sp2 == std::string::npos || line.substr(0, sp1) != "RUN") {
            std::fprintf(stderr, "invalid serve command: %s\n", line.c_str());
            return 2;
        }
        std::string in_path = line.substr(sp1 + 1, sp2 - sp1 - 1);
        std::string out_path = line.substr(sp2 + 1);

        std::ifstream ifs(in_path, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "failed to open bench input: %s\n", in_path.c_str());
            return 3;
        }
        ifs.read(reinterpret_cast<char *>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
        ifs.read(reinterpret_cast<char *>(im.data()), static_cast<std::streamsize>(im.size() * sizeof(float)));
        if (!ifs) {
            std::fprintf(stderr, "failed reading bench input\n");
            return 3;
        }

        const float * im_ptr = use_imatrix ? im.data() : nullptr;
        const double w0 = clock_sec(CLOCK_MONOTONIC);
        const double c0 = clock_sec(CLOCK_PROCESS_CPUTIME_ID);
        size_t written = ggml_quantize_chunk(type, x.data(), dst.data(), 0, nrows, ncols, im_ptr);
        const double c1 = clock_sec(CLOCK_PROCESS_CPUTIME_ID);
        const double w1 = clock_sec(CLOCK_MONOTONIC);
        if (written != out_bytes) {
            std::fprintf(stderr, "unexpected quantize size: %zu != %zu\n", written, out_bytes);
            return 2;
        }

        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            std::fprintf(stderr, "failed to open bench output: %s\n", out_path.c_str());
            return 3;
        }
        ofs.write(reinterpret_cast<const char *>(dst.data()), static_cast<std::streamsize>(dst.size()));
        ofs.flush();
        if (!ofs) {
            std::fprintf(stderr, "failed writing bench output\n");
            return 3;
        }

        std::printf("DONE %.6f %.6f %zu\n", w1 - w0, c1 - c0, dst.size());
        std::fflush(stdout);
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <exact|gen-bench|bench|serve> ...\n", argv[0]);
        return 2;
    }
    std::string mode = argv[1];
    if (mode == "exact") {
        if (argc != 5) {
            std::fprintf(stderr, "usage: %s exact <variant> <seed_hex> <out_path>\n", argv[0]);
            return 2;
        }
        uint64_t seed = std::strtoull(argv[3], nullptr, 16);
        return run_exact(argv[2], seed, argv[4]);
    }
    if (mode == "gen-bench") {
        if (argc != 6) {
            std::fprintf(stderr, "usage: %s gen-bench <seed_hex> <nrows> <ncols> <in_path>\n", argv[0]);
            return 2;
        }
        uint64_t seed = std::strtoull(argv[2], nullptr, 16);
        int64_t nrows = std::strtoll(argv[3], nullptr, 10);
        int64_t ncols = std::strtoll(argv[4], nullptr, 10);
        return run_gen_bench(seed, nrows, ncols, argv[5]);
    }
    if (mode == "bench") {
        if (argc < 7 || argc > 8) {
            std::fprintf(stderr, "usage: %s bench <variant> <in_path> <out_path> <nrows> <ncols> [repeats]\n", argv[0]);
            return 2;
        }
        int64_t nrows = std::strtoll(argv[5], nullptr, 10);
        int64_t ncols = std::strtoll(argv[6], nullptr, 10);
        int repeats = (argc == 8) ? std::atoi(argv[7]) : 1;
        return run_bench(argv[2], argv[3], argv[4], nrows, ncols, repeats);
    }
    if (mode == "serve") {
        if (argc != 5) {
            std::fprintf(stderr, "usage: %s serve <variant> <nrows> <ncols>\n", argv[0]);
            return 2;
        }
        int64_t nrows = std::strtoll(argv[3], nullptr, 10);
        int64_t ncols = std::strtoll(argv[4], nullptr, 10);
        return run_serve(argv[2], nrows, ncols);
    }
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 2;
}
