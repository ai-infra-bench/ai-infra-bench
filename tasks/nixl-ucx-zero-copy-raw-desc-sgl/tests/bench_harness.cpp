// Trusted NIXL + UCX C++20 verification and benchmark worker.
// Speaks newline-delimited commands over parent-owned O_CLOEXEC pipes
// (--cmd-fd / --obs-fd) and returns salted SHA-256 payload digests.
// Never uses or reports worker clocks for scoring; parent owns all timing.

#include "nixl.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <errno.h>
#include <unistd.h>

namespace {

// Minimal self-contained FIPS 180-4 SHA-256 (zero external crypto dependencies).
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        bitlen_ = 0;
        buflen_ = 0;
    }

    void update(const void *data, size_t len) {
        const auto *bytes = static_cast<const uint8_t *>(data);
        size_t i = 0;
        if (buflen_ > 0) {
            while (i < len && buflen_ < 64) {
                buf_[buflen_++] = bytes[i++];
            }
            if (buflen_ == 64) {
                transform(buf_.data());
                bitlen_ += 512;
                buflen_ = 0;
            }
        }
        while (i + 64 <= len) {
            transform(bytes + i);
            bitlen_ += 512;
            i += 64;
        }
        while (i < len) {
            buf_[buflen_++] = bytes[i++];
        }
    }

    void update_u64(uint64_t v) {
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) {
            le[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xffu);
        }
        update(le, 8);
    }

    std::string final_hex() {
        uint64_t total_bits = bitlen_ + static_cast<uint64_t>(buflen_) * 8u;
        buf_[buflen_++] = 0x80u;
        if (buflen_ > 56) {
            while (buflen_ < 64) {
                buf_[buflen_++] = 0;
            }
            transform(buf_.data());
            buflen_ = 0;
        }
        while (buflen_ < 56) {
            buf_[buflen_++] = 0;
        }
        for (int i = 7; i >= 0; --i) {
            buf_[buflen_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffu);
        }
        transform(buf_.data());

        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t w : state_) {
            oss << std::setw(8) << w;
        }
        reset();
        return oss.str();
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) {
        static constexpr std::array<uint32_t, 64> K = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint64_t bitlen_ = 0;
    std::array<uint8_t, 64> buf_{};
    size_t buflen_ = 0;
};

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t s) : state(s) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

uint64_t parse_hex_u64(const std::string &s) {
    return std::stoull(s, nullptr, 16);
}

void fill_bytes(uint8_t *buf, size_t len, uint64_t seed) {
    SplitMix64 rng(seed);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t v = rng.next();
        std::memcpy(buf + i, &v, 8);
    }
    if (i < len) {
        uint64_t v = rng.next();
        std::memcpy(buf + i, &v, len - i);
    }
}

void fold_buffer(const uint8_t *buf, size_t len, uint64_t salt, std::array<uint64_t, 4> &acc) {
    size_t words = len / 8;
    const auto *p = reinterpret_cast<const uint64_t *>(buf);
    uint64_t a0 = acc[0] ^ salt;
    uint64_t a1 = acc[1] ^ (salt * 0x9e3779b97f4a7c15ULL);
    uint64_t a2 = acc[2] ^ (salt * 0xbf58476d1ce4e5b9ULL);
    uint64_t a3 = acc[3] ^ (salt * 0x94d049bb133111ebULL);
    size_t i = 0;
    for (; i + 4 <= words; i += 4) {
        a0 = (a0 ^ p[i]) * 0x100000001b3ULL + 0x9e3779b97f4a7c15ULL;
        a1 = (a1 ^ p[i + 1]) * 0x100000001b3ULL + 0xbf58476d1ce4e5b9ULL;
        a2 = (a2 ^ p[i + 2]) * 0x100000001b3ULL + 0x94d049bb133111ebULL;
        a3 = (a3 ^ p[i + 3]) * 0x100000001b3ULL + 0x517cc1b727220a95ULL;
    }
    for (; i < words; ++i) {
        a0 = (a0 ^ p[i]) * 0x100000001b3ULL;
    }
    for (size_t b = words * 8; b < len; ++b) {
        a1 = (a1 ^ static_cast<uint64_t>(buf[b])) * 0x100000001b3ULL;
    }
    acc = {a0, a1, a2, a3};
}

bool write_all(int fd, const std::string &data) {
    const char *p = data.data();
    size_t rem = data.size();
    while (rem > 0) {
        ssize_t n = ::write(fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        rem -= static_cast<size_t>(n);
    }
    return true;
}

class LineReader {
public:
    explicit LineReader(int fd) : fd_(fd) {}

    bool read_line(std::string &out) {
        out.clear();
        while (true) {
            auto pos = buf_.find('\n');
            if (pos != std::string::npos) {
                out = buf_.substr(0, pos);
                buf_.erase(0, pos + 1);
                return true;
            }
            char tmp[4096];
            ssize_t n = ::read(fd_, tmp, sizeof(tmp));
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) {
                if (!buf_.empty()) {
                    out = std::move(buf_);
                    buf_.clear();
                    return true;
                }
                return false;
            }
            buf_.append(tmp, static_cast<size_t>(n));
        }
    }

private:
    int fd_;
    std::string buf_;
};

std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// Helper: poll transfer until completion with bounded wall-clock timeout.
nixl_status_t wait_xfer(nixlAgent &agent, nixlXferReqH *req, int timeout_sec = 30) {
    nixl_status_t st = agent.postXferReq(req);
    if (st < NIXL_SUCCESS) {
        return st;
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    while (st == NIXL_IN_PROG) {
        st = agent.getXferStatus(req);
        if (st < NIXL_SUCCESS) {
            return st;
        }
        if (st == NIXL_IN_PROG && std::chrono::steady_clock::now() > deadline) {
            return NIXL_ERR_BACKEND;
        }
    }
    return st;
}

bool wait_notif(nixlAgent &peer,
                const std::string &sender,
                const std::string &expected,
                int timeout_sec = 10) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    while (std::chrono::steady_clock::now() <= deadline) {
        nixl_notifs_t notifs;
        nixl_status_t st = peer.getNotifs(notifs);
        if (st != NIXL_SUCCESS) {
            return false;
        }
        auto it = notifs.find(sender);
        if (it != notifs.end() && !it->second.empty()) {
            for (const auto &msg : it->second) {
                if (msg == expected) {
                    return true;
                }
            }
            return false;
        }
    }
    return false;
}

struct LoopbackPair {
    std::string a1_name;
    std::string a2_name;
    std::unique_ptr<nixlAgent> a1;
    std::unique_ptr<nixlAgent> a2;
    nixlBackendH *b1 = nullptr;
    nixlBackendH *b2 = nullptr;
    nixl_opt_args_t opt1;
    nixl_opt_args_t opt2;

    std::vector<std::vector<uint8_t>> src_slabs;
    std::vector<std::vector<uint8_t>> dst_slabs;
    nixl_reg_dlist_t reg1{DRAM_SEG};
    nixl_reg_dlist_t reg2{DRAM_SEG};
    nixlDlistH *local_dlist_h = nullptr;
    nixlDlistH *remote_dlist_h = nullptr;
    bool md_loaded = false;
    bool registered = false;

    LoopbackPair(std::string n1,
                 std::string n2,
                 size_t num_threads,
                 size_t split_batch_size,
                 bool use_prog_thread,
                 bool fast_err_mode = false)
        : a1_name(std::move(n1)), a2_name(std::move(n2)) {
        nixlAgentConfig cfg;
        cfg.useProgThread = use_prog_thread;
        cfg.captureTelemetry = true;
        a1 = std::make_unique<nixlAgent>(a1_name, cfg);
        a2 = std::make_unique<nixlAgent>(a2_name, cfg);

        nixl_b_params_t p1, p2;
        nixl_mem_list_t m1, m2;
        if (a1->getPluginParams("UCX", m1, p1) != NIXL_SUCCESS ||
            a2->getPluginParams("UCX", m2, p2) != NIXL_SUCCESS) {
            throw std::runtime_error("getPluginParams(UCX) failed");
        }
        if (fast_err_mode) {
            p1["ucx_error_handling_mode"] = "none";
            p2["ucx_error_handling_mode"] = "none";
        }
        if (num_threads > 0) {
            p1["num_threads"] = std::to_string(num_threads);
            p1["split_batch_size"] = std::to_string(split_batch_size);
        }
        if (a1->createBackend("UCX", p1, b1) != NIXL_SUCCESS ||
            a2->createBackend("UCX", p2, b2) != NIXL_SUCCESS) {
            throw std::runtime_error("createBackend(UCX) failed");
        }
        opt1.backends.push_back(b1);
        opt2.backends.push_back(b2);
    }

    ~LoopbackPair() { cleanup(); }

    void cleanup() {
        if (local_dlist_h) {
            a1->releasedDlistH(local_dlist_h);
            local_dlist_h = nullptr;
        }
        if (remote_dlist_h) {
            a1->releasedDlistH(remote_dlist_h);
            remote_dlist_h = nullptr;
        }
        if (md_loaded) {
            a1->invalidateRemoteMD(a2_name);
            md_loaded = false;
        }
        if (registered) {
            a1->deregisterMem(reg1, &opt1);
            a2->deregisterMem(reg2, &opt2);
            registered = false;
        }
    }

    void setup_slabs(const std::vector<size_t> &slab_bytes,
                     const nixl_stride_dlist_t *custom_local_runs = nullptr,
                     const nixl_stride_dlist_t *custom_remote_runs = nullptr) {
        src_slabs.resize(slab_bytes.size());
        dst_slabs.resize(slab_bytes.size());
        for (size_t i = 0; i < slab_bytes.size(); ++i) {
            src_slabs[i].assign(slab_bytes[i], 0);
            dst_slabs[i].assign(slab_bytes[i], 0);
            nixlBlobDesc d1, d2;
            d1.addr = reinterpret_cast<uintptr_t>(src_slabs[i].data());
            d1.len = slab_bytes[i];
            d1.devId = 0;
            reg1.addDesc(d1);

            d2.addr = reinterpret_cast<uintptr_t>(dst_slabs[i].data());
            d2.len = slab_bytes[i];
            d2.devId = 0;
            reg2.addDesc(d2);
        }
        if (a1->registerMem(reg1, &opt1) != NIXL_SUCCESS ||
            a2->registerMem(reg2, &opt2) != NIXL_SUCCESS) {
            throw std::runtime_error("registerMem failed");
        }
        registered = true;

        std::string meta2, loaded_name;
        if (a2->getLocalMD(meta2) != NIXL_SUCCESS ||
            a1->loadRemoteMD(meta2, loaded_name) != NIXL_SUCCESS) {
            throw std::runtime_error("metadata exchange failed");
        }
        md_loaded = true;

        if (custom_local_runs && custom_remote_runs) {
            if (a1->prepXferDlist(*custom_local_runs, local_dlist_h, &opt1) != NIXL_SUCCESS ||
                a1->prepXferDlist(a2_name, *custom_remote_runs, remote_dlist_h, &opt1) !=
                    NIXL_SUCCESS) {
                throw std::runtime_error("prepXferDlist(stride) failed");
            }
        }
    }
};

std::string hash_slabs(const std::vector<std::vector<uint8_t>> &slabs,
                       uint64_t salt,
                       const std::string &tag,
                       uint64_t extra1 = 0,
                       uint64_t extra2 = 0) {
    Sha256 h;
    h.update_u64(salt);
    h.update(tag.data(), tag.size());
    h.update_u64(extra1);
    h.update_u64(extra2);
    for (const auto &slab : slabs) {
        h.update_u64(slab.size());
        h.update(slab.data(), slab.size());
    }
    return h.final_hex();
}

std::string run_correctness(const std::string &nonce,
                            uint64_t seed1,
                            uint64_t seed2,
                            uint64_t salt) {
    std::vector<std::pair<std::string, std::string>> digests;
    bool error_checks_ok = true;
    bool cost_checks_ok = true;
    bool telem_checks_ok = true;
    bool notif_checks_ok = true;
    std::string fail_msg;

    auto record_fail = [&](const std::string &msg) {
        if (fail_msg.empty()) fail_msg = msg;
    };

    try {
        // --- 1. Error-handling validation + Single-worker UCX dense/single/repost/create ---
        {
            LoopbackPair lp("A1_err", "A2_err", 0, 256, true);
            const size_t blk = 256;
            const size_t per_slab = 128;
            lp.setup_slabs({per_slab * blk, per_slab * blk, per_slab * blk, per_slab * blk});

            nixl_stride_dlist_t lruns(DRAM_SEG), rruns(DRAM_SEG);
            for (size_t s = 0; s < 4; ++s) {
                lruns.addDesc(nixlStrideDesc(
                    reinterpret_cast<uintptr_t>(lp.src_slabs[s].data()), blk, 0, blk, per_slab));
                rruns.addDesc(nixlStrideDesc(
                    reinterpret_cast<uintptr_t>(lp.dst_slabs[s].data()), blk, 0, blk, per_slab));
            }
            if (lp.a1->prepXferDlist(lruns, lp.local_dlist_h, &lp.opt1) != NIXL_SUCCESS ||
                lp.a1->prepXferDlist(lp.a2_name, rruns, lp.remote_dlist_h, &lp.opt1) !=
                    NIXL_SUCCESS) {
                throw std::runtime_error("prepXferDlist err suite failed");
            }

            // 1a. Empty indices
            nixlXferReqH *bad_req = nullptr;
            std::vector<int> empty_v;
            if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, empty_v, *lp.remote_dlist_h,
                                   empty_v, bad_req, &lp.opt1) != NIXL_ERR_INVALID_PARAM ||
                bad_req != nullptr) {
                error_checks_ok = false;
                record_fail("empty indices did not return NIXL_ERR_INVALID_PARAM");
            }

            // 1b. Mismatched index counts
            std::vector<int> v3{0, 1, 2}, v2{0, 1};
            if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, v3, *lp.remote_dlist_h, v2,
                                   bad_req, &lp.opt1) != NIXL_ERR_INVALID_PARAM ||
                bad_req != nullptr) {
                error_checks_ok = false;
                record_fail("mismatched counts did not return NIXL_ERR_INVALID_PARAM");
            }

            // 1c. Negative index
            std::vector<int> vneg{0, -1}, vok{0, 1};
            if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, vneg, *lp.remote_dlist_h, vok,
                                   bad_req, &lp.opt1) != NIXL_ERR_INVALID_PARAM ||
                bad_req != nullptr) {
                error_checks_ok = false;
                record_fail("negative index did not return NIXL_ERR_INVALID_PARAM");
            }

            // 1d. Out-of-range index
            std::vector<int> voob{0, 512};
            if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, vok, *lp.remote_dlist_h, voob,
                                   bad_req, &lp.opt1) != NIXL_ERR_INVALID_PARAM ||
                bad_req != nullptr) {
                error_checks_ok = false;
                record_fail("oob index did not return NIXL_ERR_INVALID_PARAM");
            }

            // 1e. Length mismatch (local 256 vs remote 512)
            nixl_stride_dlist_t rruns_512(DRAM_SEG);
            rruns_512.addDesc(nixlStrideDesc(
                reinterpret_cast<uintptr_t>(lp.dst_slabs[0].data()), 512, 0, 512, 64));
            nixlDlistH *remote_512_h = nullptr;
            if (lp.a1->prepXferDlist(lp.a2_name, rruns_512, remote_512_h, &lp.opt1) !=
                NIXL_SUCCESS) {
                throw std::runtime_error("prepXferDlist(512) failed");
            }
            if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, vok, *remote_512_h, vok,
                                   bad_req, &lp.opt1) != NIXL_ERR_INVALID_PARAM ||
                bad_req != nullptr) {
                error_checks_ok = false;
                record_fail("length mismatch did not return NIXL_ERR_INVALID_PARAM");
            }
            lp.a1->releasedDlistH(remote_512_h);

            // 2a. Single block write + notif + cost + telemetry
            for (size_t s = 0; s < 4; ++s) {
                fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(), seed1 + s * 17);
                fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(), seed2 + s * 31);
            }
            {
                nixl_opt_args_t opt = lp.opt1;
                opt.notif = "single_ok_" + std::to_string(salt & 0xffffu);
                std::vector<int> lidx{17}, ridx{301};
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, lidx, *lp.remote_dlist_h,
                                       ridx, req, &opt) != NIXL_SUCCESS) {
                    throw std::runtime_error("single makeXferReq failed");
                }
                std::chrono::microseconds dur(0), margin(0);
                nixl_cost_t method = nixl_cost_t::ANALYTICAL_BACKEND;
                if (lp.a1->estimateXferCost(req, dur, margin, method) != NIXL_SUCCESS ||
                    dur.count() < 0) {
                    cost_checks_ok = false;
                    record_fail("single estimateXferCost failed");
                }
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("single wait_xfer failed");
                }
                if (!wait_notif(*lp.a2, lp.a1_name, *opt.notif)) {
                    notif_checks_ok = false;
                    record_fail("single notif mismatch");
                }
                nixl_xfer_telem_t telem{};
                if (lp.a1->getXferTelemetry(req, telem) != NIXL_SUCCESS ||
                    telem.totalBytes != blk || telem.descCount != 1) {
                    telem_checks_ok = false;
                    record_fail("single telemetry mismatch");
                }
                lp.a1->releaseXferReq(req);
                digests.emplace_back("single_write",
                                     hash_slabs(lp.dst_slabs, salt, "single_write",
                                                telem.totalBytes, telem.descCount));
            }

            // 2b. Dense contiguous 512 blocks across 4 slabs: merged vs skipDescMerge
            for (bool skip_merge : {false, true}) {
                for (size_t s = 0; s < 4; ++s) {
                    fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(),
                               seed1 + (skip_merge ? 100 : 200) + s);
                    fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(),
                               seed2 + (skip_merge ? 300 : 400) + s);
                }
                std::vector<int> idx(512);
                std::iota(idx.begin(), idx.end(), 0);
                nixl_opt_args_t opt = lp.opt1;
                opt.skipDescMerge = skip_merge;
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, idx, *lp.remote_dlist_h,
                                       idx, req, &opt) != NIXL_SUCCESS) {
                    throw std::runtime_error("dense makeXferReq failed");
                }
                std::chrono::microseconds dur(0), margin(0);
                nixl_cost_t method = nixl_cost_t::ANALYTICAL_BACKEND;
                if (lp.a1->estimateXferCost(req, dur, margin, method) != NIXL_SUCCESS ||
                    dur.count() < 0) {
                    cost_checks_ok = false;
                    record_fail("dense estimateXferCost failed");
                }
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("dense wait_xfer failed");
                }
                nixl_xfer_telem_t telem{};
                if (lp.a1->getXferTelemetry(req, telem) != NIXL_SUCCESS ||
                    telem.totalBytes != 512 * blk ||
                    telem.descCount != (skip_merge ? 512u : 4u)) {
                    telem_checks_ok = false;
                    record_fail("dense telemetry mismatch");
                }
                lp.a1->releaseXferReq(req);
                std::string tag = skip_merge ? "dense_nomerge_write" : "dense_merge_write";
                digests.emplace_back(
                    tag, hash_slabs(lp.dst_slabs, salt, tag, telem.totalBytes, telem.descCount));
            }

            // 2c. Re-posting the same prepared request twice with fresh payloads & notif
            {
                std::vector<int> lidx(256), ridx(256);
                SplitMix64 rng(seed1 ^ 0xCAFEBABEULL);
                for (int i = 0; i < 256; ++i) {
                    lidx[i] = static_cast<int>(rng.next() % 512);
                    ridx[i] = (i * 2 + 1) % 512;
                }
                nixl_opt_args_t opt = lp.opt1;
                opt.skipDescMerge = true;
                opt.notif = "repost_1";
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, lidx, *lp.remote_dlist_h,
                                       ridx, req, &opt) != NIXL_SUCCESS) {
                    throw std::runtime_error("repost makeXferReq failed");
                }
                for (int pass = 0; pass < 2; ++pass) {
                    for (size_t s = 0; s < 4; ++s) {
                        fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(),
                                   (pass == 0 ? seed1 : seed2) + 900 + s);
                        fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(),
                                   (pass == 0 ? seed2 : seed1) + 1200 + s);
                    }
                    nixl_opt_args_t post_opt;
                    post_opt.notif = (pass == 0) ? "repost_1" : "repost_2";
                    nixl_status_t st = lp.a1->postXferReq(req, &post_opt);
                    if (st < NIXL_SUCCESS) {
                        throw std::runtime_error("repost postXferReq failed");
                    }
                    while (st == NIXL_IN_PROG) {
                        st = lp.a1->getXferStatus(req);
                    }
                    if (st != NIXL_SUCCESS) {
                        throw std::runtime_error("repost getXferStatus failed");
                    }
                    if (!wait_notif(*lp.a2, lp.a1_name, *post_opt.notif)) {
                        notif_checks_ok = false;
                        record_fail("repost notif mismatch");
                    }
                    digests.emplace_back("repost_pass_" + std::to_string(pass),
                                         hash_slabs(lp.dst_slabs, salt, "repost_" + std::to_string(pass)));
                }
                lp.a1->releaseXferReq(req);
            }

            // 2d. createXferReq compatibility check (non-indexed path)
            {
                for (size_t s = 0; s < 4; ++s) {
                    fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(), seed1 + 1500 + s);
                    fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(), seed2 + 1600 + s);
                }
                nixl_xfer_dlist_t sdescs(DRAM_SEG), ddescs(DRAM_SEG);
                for (size_t i = 0; i < 64; ++i) {
                    size_t s = i % 4;
                    size_t off = (i / 4) * blk;
                    sdescs.addDesc(nixlBasicDesc(
                        reinterpret_cast<uintptr_t>(lp.src_slabs[s].data() + off), blk, 0));
                    ddescs.addDesc(nixlBasicDesc(
                        reinterpret_cast<uintptr_t>(lp.dst_slabs[3 - s].data() + off), blk, 0));
                }
                nixlXferReqH *req = nullptr;
                if (lp.a1->createXferReq(NIXL_WRITE, sdescs, ddescs, lp.a2_name, req, &lp.opt1) !=
                    NIXL_SUCCESS) {
                    throw std::runtime_error("createXferReq failed");
                }
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("createXferReq wait_xfer failed");
                }
                lp.a1->releaseXferReq(req);
                digests.emplace_back("create_xfer_write",
                                     hash_slabs(lp.dst_slabs, salt, "create_xfer_write"));
            }
        }

        // --- 3. Non-uniform runs + Scattered / Reversed NIXL_READ ---
        {
            LoopbackPair lp("A1_scat", "A2_scat", 0, 256, true);
            const size_t blk = 256;
            const std::vector<size_t> counts = {32, 64, 96, 48, 80, 64}; // total 384
            std::vector<size_t> slab_sizes;
            for (size_t c : counts) slab_sizes.push_back(c * blk);
            lp.setup_slabs(slab_sizes);

            nixl_stride_dlist_t lruns(DRAM_SEG), rruns(DRAM_SEG);
            for (size_t s = 0; s < counts.size(); ++s) {
                lruns.addDesc(nixlStrideDesc(
                    reinterpret_cast<uintptr_t>(lp.src_slabs[s].data()), blk, 0, blk, counts[s]));
                rruns.addDesc(nixlStrideDesc(
                    reinterpret_cast<uintptr_t>(lp.dst_slabs[s].data()), blk, 0, blk, counts[s]));
            }
            if (lp.a1->prepXferDlist(lruns, lp.local_dlist_h, &lp.opt1) != NIXL_SUCCESS ||
                lp.a1->prepXferDlist(lp.a2_name, rruns, lp.remote_dlist_h, &lp.opt1) !=
                    NIXL_SUCCESS) {
                throw std::runtime_error("prepXferDlist scattered failed");
            }
            for (size_t s = 0; s < counts.size(); ++s) {
                fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(), seed2 + 2100 + s);
                fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(), seed1 + 2200 + s);
            }
            // Non-sorted, backward-jumping permutation across non-uniform runs!
            std::vector<int> lidx(384), ridx(384);
            std::iota(lidx.begin(), lidx.end(), 0);
            std::iota(ridx.begin(), ridx.end(), 0);
            std::reverse(lidx.begin(), lidx.end());
            SplitMix64 rng(seed1 ^ seed2 ^ 0x13579BDFULL);
            for (int i = 383; i > 0; --i) {
                std::swap(ridx[i], ridx[rng.next() % static_cast<uint64_t>(i + 1)]);
            }
            nixlXferReqH *req = nullptr;
            if (lp.a1->makeXferReq(NIXL_READ, *lp.local_dlist_h, lidx, *lp.remote_dlist_h, ridx,
                                   req, &lp.opt1) != NIXL_SUCCESS) {
                throw std::runtime_error("scattered READ makeXferReq failed");
            }
            if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                throw std::runtime_error("scattered READ wait_xfer failed");
            }
            lp.a1->releaseXferReq(req);
            // For NIXL_READ, local (src_slabs) receives data from remote (dst_slabs).
            digests.emplace_back("scattered_read",
                                 hash_slabs(lp.src_slabs, salt, "scattered_read"));
        }

        // --- 4. Strided non-dense runs with odd misaligned len=193, stride=257 + gap canaries ---
        {
            LoopbackPair lp("A1_str", "A2_str", 0, 256, true);
            const size_t len = 193;
            const size_t stride = 257;
            const size_t per_slab = 64;
            const size_t slab_bytes = per_slab * stride;
            lp.setup_slabs({slab_bytes, slab_bytes, slab_bytes, slab_bytes});

            nixl_stride_dlist_t lruns(DRAM_SEG), rruns(DRAM_SEG);
            for (size_t s = 0; s < 4; ++s) {
                lruns.addDesc(nixlStrideDesc(
                    reinterpret_cast<uintptr_t>(lp.src_slabs[s].data()), len, 0, stride, per_slab));
                rruns.addDesc(nixlStrideDesc(
                    reinterpret_cast<uintptr_t>(lp.dst_slabs[s].data()), len, 0, stride, per_slab));
            }
            if (lp.a1->prepXferDlist(lruns, lp.local_dlist_h, &lp.opt1) != NIXL_SUCCESS ||
                lp.a1->prepXferDlist(lp.a2_name, rruns, lp.remote_dlist_h, &lp.opt1) !=
                    NIXL_SUCCESS) {
                throw std::runtime_error("prepXferDlist strided failed");
            }

            for (bool skip_merge : {false, true}) {
                for (size_t s = 0; s < 4; ++s) {
                    fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(),
                               seed1 + (skip_merge ? 3100 : 3200) + s);
                    fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(),
                               seed2 + (skip_merge ? 3300 : 3400) + s);
                }
                std::vector<int> idx(256);
                std::iota(idx.begin(), idx.end(), 0);
                nixl_opt_args_t opt = lp.opt1;
                opt.skipDescMerge = skip_merge;
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, idx, *lp.remote_dlist_h,
                                       idx, req, &opt) != NIXL_SUCCESS) {
                    throw std::runtime_error("strided makeXferReq failed");
                }
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("strided wait_xfer failed");
                }
                nixl_xfer_telem_t telem{};
                if (lp.a1->getXferTelemetry(req, telem) != NIXL_SUCCESS ||
                    telem.totalBytes != 256 * len || telem.descCount != 256) {
                    telem_checks_ok = false;
                    record_fail("strided telemetry mismatch (non-dense should never merge)");
                }
                lp.a1->releaseXferReq(req);
                std::string tag = skip_merge ? "strided_gaps_nomerge" : "strided_gaps_merge";
                digests.emplace_back(
                    tag, hash_slabs(lp.dst_slabs, salt, tag, telem.totalBytes, telem.descCount));
            }
        }

        // --- 5. Multi-worker UCX ThreadPool (num_threads=4, split_batch_size=256) ---
        {
            LoopbackPair lp("A1_tp", "A2_tp", 4, 256, true);
            const size_t blk = 256;
            const size_t num_slabs = 8;
            const size_t per_slab = 128; // 1024 blocks total
            std::vector<size_t> slab_sizes(num_slabs, per_slab * blk);
            lp.setup_slabs(slab_sizes);

            nixl_stride_dlist_t lruns(DRAM_SEG), rruns(DRAM_SEG);
            for (size_t s = 0; s < num_slabs; ++s) {
                lruns.addDesc(nixlStrideDesc(
                    reinterpret_cast<uintptr_t>(lp.src_slabs[s].data()), blk, 0, blk, per_slab));
                rruns.addDesc(nixlStrideDesc(
                    reinterpret_cast<uintptr_t>(lp.dst_slabs[s].data()), blk, 0, blk, per_slab));
            }
            if (lp.a1->prepXferDlist(lruns, lp.local_dlist_h, &lp.opt1) != NIXL_SUCCESS ||
                lp.a1->prepXferDlist(lp.a2_name, rruns, lp.remote_dlist_h, &lp.opt1) !=
                    NIXL_SUCCESS) {
                throw std::runtime_error("prepXferDlist threadpool failed");
            }

            // 5a. Below split_batch_size (128 blocks)
            {
                for (size_t s = 0; s < num_slabs; ++s) {
                    fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(), seed1 + 4100 + s);
                    fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(), seed2 + 4200 + s);
                }
                std::vector<int> lidx(128), ridx(128);
                for (int i = 0; i < 128; ++i) {
                    lidx[i] = (i * 7) % 1024;
                    ridx[i] = (1023 - i * 5) % 1024;
                }
                nixl_opt_args_t opt = lp.opt1;
                opt.skipDescMerge = true;
                opt.notif = "tp_small";
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, lidx, *lp.remote_dlist_h,
                                       ridx, req, &opt) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_below_split makeXferReq failed");
                }
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_below_split wait_xfer failed");
                }
                if (!wait_notif(*lp.a2, lp.a1_name, *opt.notif)) {
                    notif_checks_ok = false;
                    record_fail("tp_below_split notif mismatch");
                }
                lp.a1->releaseXferReq(req);
                digests.emplace_back("tp_below_split",
                                     hash_slabs(lp.dst_slabs, salt, "tp_below_split"));
            }

            // 5b. Dense 512 blocks merged down to 4 descs (< split_batch_size 256!)
            {
                for (size_t s = 0; s < num_slabs; ++s) {
                    fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(), seed1 + 4300 + s);
                    fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(), seed2 + 4400 + s);
                }
                std::vector<int> idx(512);
                std::iota(idx.begin(), idx.end(), 0);
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, idx, *lp.remote_dlist_h,
                                       idx, req, &lp.opt1) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_merged_below_split makeXferReq failed");
                }
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_merged_below_split wait_xfer failed");
                }
                lp.a1->releaseXferReq(req);
                digests.emplace_back("tp_merged_below_split",
                                     hash_slabs(lp.dst_slabs, salt, "tp_merged_below_split"));
            }

            // 5c. Above split_batch_size (1024 scattered non-merged blocks), reposted twice + cost + notif
            {
                std::vector<int> lidx(1024), ridx(1024);
                std::iota(lidx.begin(), lidx.end(), 0);
                std::iota(ridx.begin(), ridx.end(), 0);
                SplitMix64 rng(seed1 ^ 0x55AA55AAULL);
                for (int i = 1023; i > 0; --i) {
                    std::swap(lidx[i], lidx[rng.next() % static_cast<uint64_t>(i + 1)]);
                    std::swap(ridx[i], ridx[rng.next() % static_cast<uint64_t>(i + 1)]);
                }
                nixl_opt_args_t opt = lp.opt1;
                opt.skipDescMerge = true;
                opt.notif = "tp_big_0";
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, lidx, *lp.remote_dlist_h,
                                       ridx, req, &opt) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_above_split makeXferReq failed");
                }
                std::chrono::microseconds dur(0), margin(0);
                nixl_cost_t method = nixl_cost_t::ANALYTICAL_BACKEND;
                if (lp.a1->estimateXferCost(req, dur, margin, method) != NIXL_SUCCESS ||
                    dur.count() < 0) {
                    cost_checks_ok = false;
                    record_fail("tp_above_split estimateXferCost failed");
                }
                for (int pass = 0; pass < 2; ++pass) {
                    for (size_t s = 0; s < num_slabs; ++s) {
                        fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(),
                                   (pass == 0 ? seed1 : seed2) + 4500 + s);
                        fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(),
                                   (pass == 0 ? seed2 : seed1) + 4600 + s);
                    }
                    nixl_opt_args_t post_opt;
                    post_opt.notif = (pass == 0) ? "tp_big_0" : "tp_big_1";
                    nixl_status_t st = lp.a1->postXferReq(req, &post_opt);
                    if (st < NIXL_SUCCESS) throw std::runtime_error("tp_above_split post failed");
                    while (st == NIXL_IN_PROG) st = lp.a1->getXferStatus(req);
                    if (st != NIXL_SUCCESS) throw std::runtime_error("tp_above_split status failed");
                    if (!wait_notif(*lp.a2, lp.a1_name, *post_opt.notif)) {
                        notif_checks_ok = false;
                        record_fail("tp_above_split notif mismatch");
                    }
                    digests.emplace_back(
                        "tp_above_split_pass_" + std::to_string(pass),
                        hash_slabs(lp.dst_slabs, salt, "tp_big_" + std::to_string(pass)));
                }
                nixl_xfer_telem_t telem{};
                if (lp.a1->getXferTelemetry(req, telem) != NIXL_SUCCESS ||
                    telem.totalBytes != 1024 * blk || telem.descCount != 1024) {
                    telem_checks_ok = false;
                    record_fail("tp_above_split telemetry mismatch");
                }
                lp.a1->releaseXferReq(req);
            }

            // 5d. Above split_batch_size NIXL_READ
            {
                for (size_t s = 0; s < num_slabs; ++s) {
                    fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(), seed2 + 4700 + s);
                    fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(), seed1 + 4800 + s);
                }
                std::vector<int> lidx(1024), ridx(1024);
                for (int i = 0; i < 1024; ++i) {
                    lidx[i] = i;
                    ridx[i] = (i * 13 + 7) % 1024;
                }
                nixl_opt_args_t opt = lp.opt1;
                opt.skipDescMerge = true;
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_READ, *lp.local_dlist_h, lidx, *lp.remote_dlist_h,
                                       ridx, req, &opt) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_above_split_read makeXferReq failed");
                }
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_above_split_read wait_xfer failed");
                }
                lp.a1->releaseXferReq(req);
                digests.emplace_back("tp_above_split_read",
                                     hash_slabs(lp.src_slabs, salt, "tp_above_split_read"));
            }
        }
    } catch (const std::exception &ex) {
        record_fail(ex.what());
    }

    bool all_ok = fail_msg.empty() && error_checks_ok && cost_checks_ok && telem_checks_ok &&
                  notif_checks_ok;
    std::ostringstream oss;
    oss << "{\"nonce\":\"" << nonce << "\",\"ok\":" << (all_ok ? "true" : "false")
        << ",\"error_checks_ok\":" << (error_checks_ok ? "true" : "false")
        << ",\"cost_checks_ok\":" << (cost_checks_ok ? "true" : "false")
        << ",\"telem_checks_ok\":" << (telem_checks_ok ? "true" : "false")
        << ",\"notif_checks_ok\":" << (notif_checks_ok ? "true" : "false")
        << ",\"fail_msg\":\"" << json_escape(fail_msg) << "\",\"digests\":{";
    for (size_t i = 0; i < digests.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << digests[i].first << "\":\"" << digests[i].second << "\"";
    }
    oss << "}}\n";
    return oss.str();
}

struct BenchState {
    std::unique_ptr<LoopbackPair> lp;
    size_t total_blocks = 0;
    size_t block_bytes = 256;
    std::vector<nixlXferReqH *> prepared_handles;

    void release_prepared() {
        if (lp && lp->a1) {
            for (auto *h : prepared_handles) {
                if (h) lp->a1->releaseXferReq(h);
            }
        }
        prepared_handles.clear();
    }

    ~BenchState() { release_prepared(); }
};

void build_index_pair(size_t total_blocks,
                      size_t num_blocks,
                      const std::string &pattern,
                      uint64_t seed,
                      std::vector<int> &local_idx,
                      std::vector<int> &remote_idx) {
    local_idx.resize(num_blocks);
    remote_idx.resize(num_blocks);
    SplitMix64 rng(seed);
    if (pattern == "seq_runs") {
        // Monotonically advancing across runs with non-adjacent offsets so find() sequential hint
        // fires on run boundaries while skipDescMerge=true or gaps prevent trivial 1-desc collapse.
        size_t start_l = rng.next() % (total_blocks - num_blocks + 1);
        size_t start_r = rng.next() % (total_blocks - num_blocks + 1);
        for (size_t i = 0; i < num_blocks; ++i) {
            local_idx[i] = static_cast<int>((start_l + i) % total_blocks);
            remote_idx[i] = static_cast<int>((start_r + i) % total_blocks);
        }
    } else {
        // Fast coprime affine bijection across all slabs/runs (O(num_blocks), zero temp alloc).
        // total_blocks is a power of two (4096), so any odd stride is coprime to total_blocks.
        size_t off_l = rng.next() % total_blocks;
        size_t off_r = rng.next() % total_blocks;
        size_t step_l = ((rng.next() % (total_blocks / 2)) * 2 + 1) % total_blocks;
        size_t step_r = ((rng.next() % (total_blocks / 2)) * 2 + 1) % total_blocks;
        for (size_t i = 0; i < num_blocks; ++i) {
            local_idx[i] = static_cast<int>((off_l + i * step_l) % total_blocks);
            remote_idx[i] = static_cast<int>((off_r + i * step_r) % total_blocks);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    int cmd_fd = -1;
    int obs_fd = -1;
    std::string nonce;

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string flag = argv[i];
        std::string val = argv[i + 1];
        if (flag == "--cmd-fd") {
            cmd_fd = std::stoi(val);
        } else if (flag == "--obs-fd") {
            obs_fd = std::stoi(val);
        } else if (flag == "--nonce") {
            nonce = val;
        }
    }
    if (cmd_fd < 0 || obs_fd < 0 || nonce.empty()) {
        std::cerr << "Usage: nixl_bench_worker --cmd-fd <fd> --obs-fd <fd> --nonce <hex>\n";
        return 2;
    }

    LineReader reader(cmd_fd);
    BenchState bench_1t, bench_4t;
    std::string line;
    while (reader.read_line(line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string op;
        iss >> op;

        if (op == "PING") {
            std::string resp = "{\"nonce\":\"" + nonce + "\",\"ok\":true,\"op\":\"PING\"}\n";
            if (!write_all(obs_fd, resp)) return 1;
        } else if (op == "SHUTDOWN") {
            bench_1t.release_prepared();
            bench_4t.release_prepared();
            bench_1t.lp.reset();
            bench_4t.lp.reset();
            std::string resp = "{\"nonce\":\"" + nonce + "\",\"ok\":true,\"op\":\"SHUTDOWN\"}\n";
            write_all(obs_fd, resp);
            return 0;
        } else if (op == "CORRECTNESS") {
            std::string s1, s2, salt_s;
            iss >> s1 >> s2 >> salt_s;
            std::string resp =
                run_correctness(nonce, parse_hex_u64(s1), parse_hex_u64(s2), parse_hex_u64(salt_s));
            if (!write_all(obs_fd, resp)) return 1;
        } else if (op == "CLOSE_BENCH") {
            std::string mode;
            iss >> mode;
            auto &st = (mode == "1t") ? bench_1t : bench_4t;
            st.release_prepared();
            st.lp.reset();
            std::string resp = "{\"nonce\":\"" + nonce + "\",\"ok\":true,\"op\":\"CLOSE_BENCH\"}\n";
            if (!write_all(obs_fd, resp)) return 1;
        } else if (op == "INIT_BENCH") {
            std::string mode;
            size_t num_slabs = 8, runs_per_slab = 8, blocks_per_run = 64, blk_bytes = 256,
                   split_bs = 512, num_threads = 0;
            iss >> mode >> num_slabs >> runs_per_slab >> blocks_per_run >> blk_bytes >> split_bs >>
                num_threads;
            try {
                auto &st = (mode == "1t") ? bench_1t : bench_4t;
                st.release_prepared();
                st.lp.reset();
                st.lp = std::make_unique<LoopbackPair>(
                    "B1_" + mode, "B2_" + mode, num_threads, split_bs, true, true);
                st.block_bytes = blk_bytes;
                st.total_blocks = num_slabs * runs_per_slab * blocks_per_run;
                // Add an 8-byte gap between runs inside a slab so runs stay distinct in prepXferDlist!
                const size_t run_span = blocks_per_run * blk_bytes + 64;
                const size_t slab_bytes = runs_per_slab * run_span;
                std::vector<size_t> sizes(num_slabs, slab_bytes);
                st.lp->setup_slabs(sizes);

                nixl_stride_dlist_t lruns(DRAM_SEG), rruns(DRAM_SEG);
                for (size_t s = 0; s < num_slabs; ++s) {
                    for (size_t r = 0; r < runs_per_slab; ++r) {
                        uintptr_t la =
                            reinterpret_cast<uintptr_t>(st.lp->src_slabs[s].data() + r * run_span);
                        uintptr_t ra =
                            reinterpret_cast<uintptr_t>(st.lp->dst_slabs[s].data() + r * run_span);
                        lruns.addDesc(nixlStrideDesc(la, blk_bytes, 0, blk_bytes, blocks_per_run));
                        rruns.addDesc(nixlStrideDesc(ra, blk_bytes, 0, blk_bytes, blocks_per_run));
                    }
                }
                if (st.lp->a1->prepXferDlist(lruns, st.lp->local_dlist_h, &st.lp->opt1) !=
                        NIXL_SUCCESS ||
                    st.lp->a1->prepXferDlist(
                        st.lp->a2_name, rruns, st.lp->remote_dlist_h, &st.lp->opt1) !=
                        NIXL_SUCCESS) {
                    throw std::runtime_error("INIT_BENCH prepXferDlist failed");
                }
                std::string resp = "{\"nonce\":\"" + nonce +
                                   "\",\"ok\":true,\"total_blocks\":" +
                                   std::to_string(st.total_blocks) + "}\n";
                if (!write_all(obs_fd, resp)) return 1;
            } catch (const std::exception &ex) {
                std::string resp = "{\"nonce\":\"" + nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(ex.what()) + "\"}\n";
                if (!write_all(obs_fd, resp)) return 1;
            }
        } else if (op == "BENCH_E2E") {
            std::string mode, pattern, seed_s, salt_s;
            size_t num_blocks = 0, iters = 0;
            int skip_merge_i = 1;
            iss >> mode >> num_blocks >> iters >> skip_merge_i >> pattern >> seed_s >> salt_s;
            try {
                auto &st = (mode == "1t") ? bench_1t : bench_4t;
                if (!st.lp) throw std::runtime_error("BENCH_E2E before INIT_BENCH");
                uint64_t seed = parse_hex_u64(seed_s);
                uint64_t salt = parse_hex_u64(salt_s);
                bool skip_merge = (skip_merge_i != 0);

                // Fresh source payload and destination wipe per round
                for (size_t s = 0; s < st.lp->src_slabs.size(); ++s) {
                    fill_bytes(st.lp->src_slabs[s].data(), st.lp->src_slabs[s].size(),
                               seed + s * 131 + 1);
                    fill_bytes(st.lp->dst_slabs[s].data(), st.lp->dst_slabs[s].size(),
                               salt + s * 257 + 7);
                }

                // Pre-generate index pairs for all iterations deterministically from seed
                std::vector<std::vector<int>> all_l(iters), all_r(iters);
                for (size_t it = 0; it < iters; ++it) {
                    build_index_pair(st.total_blocks, num_blocks, pattern,
                                     seed ^ (it * 0x9e3779b97f4a7c15ULL + 0x12345678ULL),
                                     all_l[it], all_r[it]);
                }

                std::array<uint64_t, 4> rolling_acc = {salt, salt ^ 1ULL, salt ^ 2ULL, salt ^ 3ULL};
                uint64_t total_bytes_sum = 0;
                uint64_t total_descs_sum = 0;

                nixl_opt_args_t opt = st.lp->opt1;
                opt.skipDescMerge = skip_merge;

                for (size_t it = 0; it < iters; ++it) {
                    // Stamp iteration-unique tag into first 8 bytes of each slab so every iter
                    // transfers distinct bytes even on repeated blocks.
                    for (size_t s = 0; s < st.lp->src_slabs.size(); ++s) {
                        uint64_t tag = seed ^ (it * 0x517cc1b727220a95ULL) ^ (s * 0x9e3779b97f4a7c15ULL);
                        std::memcpy(st.lp->src_slabs[s].data(), &tag, 8);
                    }
                    nixlXferReqH *req = nullptr;
                    nixl_status_t rc = st.lp->a1->makeXferReq(
                        NIXL_WRITE, *st.lp->local_dlist_h, all_l[it], *st.lp->remote_dlist_h,
                        all_r[it], req, &opt);
                    if (rc != NIXL_SUCCESS || req == nullptr) {
                        throw std::runtime_error("BENCH_E2E makeXferReq failed");
                    }
                    rc = wait_xfer(*st.lp->a1, req);
                    if (rc != NIXL_SUCCESS) {
                        st.lp->a1->releaseXferReq(req);
                        throw std::runtime_error("BENCH_E2E wait_xfer failed");
                    }
                    nixl_xfer_telem_t telem{};
                    if (st.lp->a1->getXferTelemetry(req, telem) != NIXL_SUCCESS) {
                        st.lp->a1->releaseXferReq(req);
                        throw std::runtime_error("BENCH_E2E telemetry failed");
                    }
                    total_bytes_sum += telem.totalBytes;
                    total_descs_sum += telem.descCount;
                    st.lp->a1->releaseXferReq(req);

                    // Fold sampled 64-bit words across every slab on EVERY iteration (lightweight
                    // ~15us check so no iteration can be skipped), followed by full 100%-byte
                    // SHA-256 of all destination slabs after the loop.
                    for (size_t s = 0; s < st.lp->dst_slabs.size(); ++s) {
                        const auto &slab = st.lp->dst_slabs[s];
                        const size_t nwords = slab.size() / 8;
                        const auto *wp = reinterpret_cast<const uint64_t *>(slab.data());
                        uint64_t h0 = rolling_acc[0] ^ (salt + it * 31ULL + s * 7ULL);
                        uint64_t h1 = rolling_acc[1] ^ (salt * 0x9e3779b97f4a7c15ULL + it);
                        for (size_t w = 0; w < nwords; w += 8) {
                            h0 = (h0 ^ wp[w]) * 0x100000001b3ULL;
                            if (w + 4 < nwords) {
                                h1 = (h1 ^ wp[w + 4]) * 0x100000001b3ULL;
                            }
                        }
                        rolling_acc[0] = h0;
                        rolling_acc[1] = h1;
                    }
                }

                Sha256 h;
                h.update_u64(salt);
                for (uint64_t a : rolling_acc) h.update_u64(a);
                h.update_u64(total_bytes_sum);
                h.update_u64(total_descs_sum);
                for (const auto &slab : st.lp->dst_slabs) {
                    h.update(slab.data(), slab.size());
                }
                std::string digest = h.final_hex();
                std::ostringstream oss;
                oss << "{\"nonce\":\"" << nonce << "\",\"ok\":true,\"digest\":\"" << digest
                    << "\",\"total_bytes\":" << total_bytes_sum
                    << ",\"total_descs\":" << total_descs_sum << "}\n";
                if (!write_all(obs_fd, oss.str())) return 1;
            } catch (const std::exception &ex) {
                std::string resp = "{\"nonce\":\"" + nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(ex.what()) + "\"}\n";
                if (!write_all(obs_fd, resp)) return 1;
            }
        } else if (op == "BENCH_PREP_BEGIN") {
            std::string mode, pattern, seed_s;
            size_t num_blocks = 0, batch_size = 0;
            int skip_merge_i = 1;
            iss >> mode >> num_blocks >> batch_size >> skip_merge_i >> pattern >> seed_s;
            try {
                auto &st = (mode == "1t") ? bench_1t : bench_4t;
                if (!st.lp) throw std::runtime_error("BENCH_PREP_BEGIN before INIT_BENCH");
                st.release_prepared();
                uint64_t seed = parse_hex_u64(seed_s);
                bool skip_merge = (skip_merge_i != 0);

                std::vector<std::vector<int>> all_l(batch_size), all_r(batch_size);
                for (size_t b = 0; b < batch_size; ++b) {
                    build_index_pair(st.total_blocks, num_blocks, pattern,
                                     seed ^ (b * 0x9e3779b97f4a7c15ULL + 0xABCDEF01ULL),
                                     all_l[b], all_r[b]);
                }

                nixl_opt_args_t opt = st.lp->opt1;
                opt.skipDescMerge = skip_merge;
                st.prepared_handles.reserve(batch_size);

                for (size_t b = 0; b < batch_size; ++b) {
                    nixlXferReqH *req = nullptr;
                    nixl_status_t rc = st.lp->a1->makeXferReq(
                        NIXL_WRITE, *st.lp->local_dlist_h, all_l[b], *st.lp->remote_dlist_h,
                        all_r[b], req, &opt);
                    if (rc != NIXL_SUCCESS || req == nullptr) {
                        st.release_prepared();
                        throw std::runtime_error("BENCH_PREP_BEGIN makeXferReq failed");
                    }
                    st.prepared_handles.push_back(req);
                }

                std::ostringstream oss;
                oss << "{\"nonce\":\"" << nonce << "\",\"ok\":true,\"prepared\":"
                    << st.prepared_handles.size() << "}\n";
                if (!write_all(obs_fd, oss.str())) return 1;
            } catch (const std::exception &ex) {
                std::string resp = "{\"nonce\":\"" + nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(ex.what()) + "\"}\n";
                if (!write_all(obs_fd, resp)) return 1;
            }
        } else if (op == "BENCH_PREP_VERIFY") {
            std::string mode, idx_csv, salt_s;
            iss >> mode >> idx_csv >> salt_s;
            try {
                auto &st = (mode == "1t") ? bench_1t : bench_4t;
                if (!st.lp) throw std::runtime_error("BENCH_PREP_VERIFY before INIT_BENCH");
                uint64_t salt = parse_hex_u64(salt_s);

                std::vector<size_t> picks;
                std::istringstream css(idx_csv);
                std::string tok;
                while (std::getline(css, tok, ',')) {
                    if (!tok.empty()) picks.push_back(std::stoull(tok));
                }

                Sha256 h;
                h.update_u64(salt);
                uint64_t total_bytes = 0;
                uint64_t total_descs = 0;
                for (size_t idx : picks) {
                    if (idx >= st.prepared_handles.size()) {
                        throw std::runtime_error("BENCH_PREP_VERIFY index out of bounds");
                    }
                    std::chrono::microseconds dur(0), margin(0);
                    nixl_cost_t method = nixl_cost_t::ANALYTICAL_BACKEND;
                    if (st.lp->a1->estimateXferCost(st.prepared_handles[idx], dur, margin, method) !=
                            NIXL_SUCCESS ||
                        dur.count() < 0) {
                        throw std::runtime_error("BENCH_PREP_VERIFY estimateXferCost failed");
                    }
                    for (size_t s = 0; s < st.lp->src_slabs.size(); ++s) {
                        fill_bytes(st.lp->src_slabs[s].data(), st.lp->src_slabs[s].size(),
                                   salt + idx * 97 + s * 13);
                        fill_bytes(st.lp->dst_slabs[s].data(), st.lp->dst_slabs[s].size(),
                                   (salt ^ 0x5A5A5A5A5A5A5A5AULL) + idx * 41 + s * 19);
                    }
                    nixl_status_t rc = wait_xfer(*st.lp->a1, st.prepared_handles[idx]);
                    if (rc != NIXL_SUCCESS) {
                        throw std::runtime_error("BENCH_PREP_VERIFY wait_xfer failed");
                    }
                    nixl_xfer_telem_t telem{};
                    if (st.lp->a1->getXferTelemetry(st.prepared_handles[idx], telem) !=
                        NIXL_SUCCESS) {
                        throw std::runtime_error("BENCH_PREP_VERIFY telemetry failed");
                    }
                    total_bytes += telem.totalBytes;
                    total_descs += telem.descCount;
                    h.update_u64(idx);
                    h.update_u64(telem.totalBytes);
                    h.update_u64(telem.descCount);
                    for (const auto &slab : st.lp->dst_slabs) {
                        h.update(slab.data(), slab.size());
                    }
                }
                st.release_prepared();
                std::ostringstream oss;
                oss << "{\"nonce\":\"" << nonce << "\",\"ok\":true,\"digest\":\"" << h.final_hex()
                    << "\",\"total_bytes\":" << total_bytes << ",\"total_descs\":" << total_descs
                    << "}\n";
                if (!write_all(obs_fd, oss.str())) return 1;
            } catch (const std::exception &ex) {
                auto &st = (mode == "4t") ? bench_4t : bench_1t;
                st.release_prepared();
                std::string resp = "{\"nonce\":\"" + nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(ex.what()) + "\"}\n";
                if (!write_all(obs_fd, resp)) return 1;
            }
        } else {
            std::string resp = "{\"nonce\":\"" + nonce + "\",\"ok\":false,\"fail_msg\":\"unknown op\"}\n";
            if (!write_all(obs_fd, resp)) return 1;
        }
    }
    return 0;
}
