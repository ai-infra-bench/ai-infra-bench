// Root-compiled NIXL + UCX C++20 adapter shared library.
// Compiled strictly against read-only /opt/nixl-base/include and loaded by
// nixl_bench_worker via dlopen(..., RTLD_NOW | RTLD_LOCAL) so candidate symbols
// never enter the worker's global symbol scope.
// Writes raw transfer outputs, raw return codes, raw telemetry, and raw
// received notifications directly into a parent-owned shared memory buffer so
// the root verifier performs 100% of digest and assertion checks out-of-process.

#include "nixl.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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

class ShmWriter {
public:
    ShmWriter(void *base, size_t cap)
        : base_(static_cast<uint8_t *>(base)), cap_(cap), pos_(0) {}

    void write_raw(const void *data, size_t len) {
        if (pos_ + len > cap_) {
            throw std::runtime_error("shm_fd capacity exceeded");
        }
        if (len > 0) {
            std::memcpy(base_ + pos_, data, len);
            pos_ += len;
        }
    }

    void write_record(const std::string &tag, const void *val, size_t val_len) {
        uint32_t tlen = static_cast<uint32_t>(tag.size());
        uint32_t vlen = static_cast<uint32_t>(val_len);
        write_raw(&tlen, sizeof(tlen));
        write_raw(&vlen, sizeof(vlen));
        write_raw(tag.data(), tlen);
        write_raw(val, val_len);
    }

    void write_i64(const std::string &tag, int64_t v) {
        write_record(tag, &v, sizeof(v));
    }

    void write_u64(const std::string &tag, uint64_t v) {
        write_record(tag, &v, sizeof(v));
    }

    void write_str(const std::string &tag, const std::string &s) {
        write_record(tag, s.data(), s.size());
    }

    void write_slabs(const std::string &tag, const std::vector<std::vector<uint8_t>> &slabs) {
        size_t total = 0;
        for (const auto &s : slabs) total += s.size();
        uint32_t tlen = static_cast<uint32_t>(tag.size());
        uint32_t vlen = static_cast<uint32_t>(total);
        write_raw(&tlen, sizeof(tlen));
        write_raw(&vlen, sizeof(vlen));
        write_raw(tag.data(), tlen);
        for (const auto &s : slabs) {
            write_raw(s.data(), s.size());
        }
    }

    size_t written() const noexcept { return pos_; }

private:
    uint8_t *base_;
    size_t cap_;
    size_t pos_;
};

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

std::string wait_notif_raw(nixlAgent &peer,
                           const std::string &sender,
                           int timeout_sec = 10) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    while (std::chrono::steady_clock::now() <= deadline) {
        nixl_notifs_t notifs;
        nixl_status_t st = peer.getNotifs(notifs);
        if (st != NIXL_SUCCESS) {
            return std::string("<ERR:") + std::to_string(static_cast<int>(st)) + ">";
        }
        auto it = notifs.find(sender);
        if (it != notifs.end() && !it->second.empty()) {
            return it->second.front();
        }
    }
    return "<TIMEOUT>";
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
                 bool fast_err_mode = false,
                 bool self_loopback = false)
        : a1_name(std::move(n1)), a2_name(self_loopback ? a1_name : std::move(n2)),
          is_self(self_loopback) {
        nixlAgentConfig cfg;
        cfg.useProgThread = use_prog_thread;
        cfg.captureTelemetry = true;
        a1 = std::make_unique<nixlAgent>(a1_name, cfg);
        if (!is_self) {
            a2 = std::make_unique<nixlAgent>(a2_name, cfg);
        }

        nixl_b_params_t p1;
        nixl_mem_list_t m1;
        if (a1->getPluginParams("UCX", m1, p1) != NIXL_SUCCESS) {
            throw std::runtime_error("getPluginParams(UCX) failed");
        }
        if (fast_err_mode) {
            p1["ucx_error_handling_mode"] = "none";
        }
        if (num_threads > 0) {
            p1["num_threads"] = std::to_string(num_threads);
            p1["split_batch_size"] = std::to_string(split_batch_size);
        }
        if (a1->createBackend("UCX", p1, b1) != NIXL_SUCCESS) {
            throw std::runtime_error("createBackend(UCX) a1 failed");
        }
        opt1.backends.push_back(b1);

        if (!is_self) {
            nixl_b_params_t p2;
            nixl_mem_list_t m2;
            if (a2->getPluginParams("UCX", m2, p2) != NIXL_SUCCESS) {
                throw std::runtime_error("getPluginParams(UCX) a2 failed");
            }
            if (fast_err_mode) {
                p2["ucx_error_handling_mode"] = "none";
            }
            if (a2->createBackend("UCX", p2, b2) != NIXL_SUCCESS) {
                throw std::runtime_error("createBackend(UCX) a2 failed");
            }
            opt2.backends.push_back(b2);
        }
    }

    bool is_self = false;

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
        if (md_loaded && !is_self) {
            a1->invalidateRemoteMD(a2_name);
            md_loaded = false;
        }
        if (registered) {
            a1->deregisterMem(reg1, &opt1);
            if (!is_self) {
                a2->deregisterMem(reg2, &opt2);
            }
            registered = false;
        }
    }

    void setup_slabs(const std::vector<size_t> &slab_bytes) {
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
            if (is_self) {
                reg1.addDesc(d2);
            } else {
                reg2.addDesc(d2);
            }
        }
        if (a1->registerMem(reg1, &opt1) != NIXL_SUCCESS) {
            throw std::runtime_error("registerMem a1 failed");
        }
        if (!is_self && a2->registerMem(reg2, &opt2) != NIXL_SUCCESS) {
            throw std::runtime_error("registerMem a2 failed");
        }
        registered = true;

        if (!is_self) {
            std::string meta2, loaded_name;
            if (a2->getLocalMD(meta2) != NIXL_SUCCESS ||
                a1->loadRemoteMD(meta2, loaded_name) != NIXL_SUCCESS) {
                throw std::runtime_error("metadata exchange failed");
            }
            md_loaded = true;
        }
    }
};

struct BenchState {
    std::unique_ptr<LoopbackPair> lp;
    size_t total_blocks = 0;
    size_t block_bytes = 64;
    size_t runs_per_slab = 16;
    size_t run_span = 0;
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

BenchState g_bench_1t;
BenchState g_bench_tp;

BenchState &state_for(const char *mode) {
    return (mode && std::strcmp(mode, "1t") == 0) ? g_bench_1t : g_bench_tp;
}

void build_index_pair(size_t total_blocks,
                      size_t num_blocks,
                      const char *pattern,
                      uint64_t seed,
                      std::vector<int> &local_idx,
                      std::vector<int> &remote_idx) {
    local_idx.resize(num_blocks);
    remote_idx.resize(num_blocks);
    SplitMix64 rng(seed);
    if (pattern && std::strcmp(pattern, "seq_runs") == 0) {
        size_t start_l = rng.next() % (total_blocks - num_blocks + 1);
        size_t start_r = rng.next() % (total_blocks - num_blocks + 1);
        for (size_t i = 0; i < num_blocks; ++i) {
            local_idx[i] = static_cast<int>((start_l + i) % total_blocks);
            remote_idx[i] = static_cast<int>((start_r + i) % total_blocks);
        }
    } else {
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

void set_err(char *err_buf, size_t err_cap, const std::string &msg) {
    if (!err_buf || err_cap == 0) return;
    size_t n = std::min(msg.size(), err_cap - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

} // namespace

extern "C" {

__attribute__((visibility("default"))) int
adapter_run_correctness(uint64_t seed1,
                        uint64_t seed2,
                        uint64_t salt,
                        void *shm_base,
                        size_t shm_cap,
                        uint64_t *out_written,
                        char *err_buf,
                        size_t err_cap) {
    try {
        ShmWriter shm(shm_base, shm_cap);

        // --- 1. Error-handling + Single-worker dense/single/repost/create ---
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
            {
                nixlXferReqH *bad_req = nullptr;
                std::vector<int> empty_v;
                nixl_status_t rc = lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, empty_v,
                                                      *lp.remote_dlist_h, empty_v, bad_req,
                                                      &lp.opt1);
                shm.write_i64("err_empty_rc", static_cast<int64_t>(rc));
                shm.write_u64("err_empty_ptr", reinterpret_cast<uintptr_t>(bad_req));
                if (bad_req) lp.a1->releaseXferReq(bad_req);
            }

            // 1b. Mismatched index counts
            {
                nixlXferReqH *bad_req = nullptr;
                std::vector<int> v3{0, 1, 2}, v2{0, 1};
                nixl_status_t rc = lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, v3,
                                                      *lp.remote_dlist_h, v2, bad_req, &lp.opt1);
                shm.write_i64("err_mismatch_rc", static_cast<int64_t>(rc));
                shm.write_u64("err_mismatch_ptr", reinterpret_cast<uintptr_t>(bad_req));
                if (bad_req) lp.a1->releaseXferReq(bad_req);
            }

            // 1c. Negative index
            {
                nixlXferReqH *bad_req = nullptr;
                std::vector<int> vneg{0, -1}, vok{0, 1};
                nixl_status_t rc = lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, vneg,
                                                      *lp.remote_dlist_h, vok, bad_req, &lp.opt1);
                shm.write_i64("err_neg_rc", static_cast<int64_t>(rc));
                shm.write_u64("err_neg_ptr", reinterpret_cast<uintptr_t>(bad_req));
                if (bad_req) lp.a1->releaseXferReq(bad_req);
            }

            // 1d. Out-of-range index
            {
                nixlXferReqH *bad_req = nullptr;
                std::vector<int> vok{0, 1}, voob{0, 512};
                nixl_status_t rc = lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, vok,
                                                      *lp.remote_dlist_h, voob, bad_req, &lp.opt1);
                shm.write_i64("err_oob_rc", static_cast<int64_t>(rc));
                shm.write_u64("err_oob_ptr", reinterpret_cast<uintptr_t>(bad_req));
                if (bad_req) lp.a1->releaseXferReq(bad_req);
            }

            // 1e. Length mismatch
            {
                nixl_stride_dlist_t rruns_512(DRAM_SEG);
                rruns_512.addDesc(nixlStrideDesc(
                    reinterpret_cast<uintptr_t>(lp.dst_slabs[0].data()), 512, 0, 512, 64));
                nixlDlistH *remote_512_h = nullptr;
                if (lp.a1->prepXferDlist(lp.a2_name, rruns_512, remote_512_h, &lp.opt1) !=
                    NIXL_SUCCESS) {
                    throw std::runtime_error("prepXferDlist(512) failed");
                }
                nixlXferReqH *bad_req = nullptr;
                std::vector<int> vok{0, 1};
                nixl_status_t rc = lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, vok,
                                                      *remote_512_h, vok, bad_req, &lp.opt1);
                shm.write_i64("err_len_rc", static_cast<int64_t>(rc));
                shm.write_u64("err_len_ptr", reinterpret_cast<uintptr_t>(bad_req));
                if (bad_req) lp.a1->releaseXferReq(bad_req);
                lp.a1->releasedDlistH(remote_512_h);
            }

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
                nixl_status_t crc = lp.a1->estimateXferCost(req, dur, margin, method);
                shm.write_i64("single_cost_rc", static_cast<int64_t>(crc));
                shm.write_i64("single_cost_dur", static_cast<int64_t>(dur.count()));
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("single wait_xfer failed");
                }
                shm.write_str("single_notif", wait_notif_raw(*lp.a2, lp.a1_name));
                nixl_xfer_telem_t telem{};
                nixl_status_t trc = lp.a1->getXferTelemetry(req, telem);
                shm.write_i64("single_telem_rc", static_cast<int64_t>(trc));
                shm.write_u64("single_telem_bytes", telem.totalBytes);
                shm.write_u64("single_telem_descs", telem.descCount);
                lp.a1->releaseXferReq(req);
                shm.write_slabs("slab_single_write", lp.dst_slabs);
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
                nixl_status_t crc = lp.a1->estimateXferCost(req, dur, margin, method);
                std::string pfx = skip_merge ? "dense_nomerge" : "dense_merge";
                shm.write_i64(pfx + "_cost_rc", static_cast<int64_t>(crc));
                shm.write_i64(pfx + "_cost_dur", static_cast<int64_t>(dur.count()));
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("dense wait_xfer failed");
                }
                nixl_xfer_telem_t telem{};
                nixl_status_t trc = lp.a1->getXferTelemetry(req, telem);
                shm.write_i64(pfx + "_telem_rc", static_cast<int64_t>(trc));
                shm.write_u64(pfx + "_telem_bytes", telem.totalBytes);
                shm.write_u64(pfx + "_telem_descs", telem.descCount);
                lp.a1->releaseXferReq(req);
                shm.write_slabs("slab_" + pfx + "_write", lp.dst_slabs);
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
                opt.notif = "repost_0_" + std::to_string(salt & 0xffffu);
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
                    post_opt.notif = "repost_" + std::to_string(pass) + "_" +
                                     std::to_string(salt & 0xffffu);
                    nixl_status_t st = lp.a1->postXferReq(req, &post_opt);
                    if (st < NIXL_SUCCESS) throw std::runtime_error("repost postXferReq failed");
                    while (st == NIXL_IN_PROG) st = lp.a1->getXferStatus(req);
                    if (st != NIXL_SUCCESS) throw std::runtime_error("repost getXferStatus failed");
                    shm.write_str("repost_notif_" + std::to_string(pass),
                                  wait_notif_raw(*lp.a2, lp.a1_name));
                    shm.write_slabs("slab_repost_pass_" + std::to_string(pass), lp.dst_slabs);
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
                shm.write_slabs("slab_create_xfer_write", lp.dst_slabs);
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
            shm.write_slabs("slab_scattered_read", lp.src_slabs);
        }

        // --- 4. Strided non-dense runs with odd misaligned len=193, stride=257 ---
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
                nixl_status_t trc = lp.a1->getXferTelemetry(req, telem);
                std::string pfx = skip_merge ? "strided_gaps_nomerge" : "strided_gaps_merge";
                shm.write_i64(pfx + "_telem_rc", static_cast<int64_t>(trc));
                shm.write_u64(pfx + "_telem_bytes", telem.totalBytes);
                shm.write_u64(pfx + "_telem_descs", telem.descCount);
                lp.a1->releaseXferReq(req);
                shm.write_slabs("slab_" + pfx, lp.dst_slabs);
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
                opt.notif = "tp_small_" + std::to_string(salt & 0xffffu);
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, lidx, *lp.remote_dlist_h,
                                       ridx, req, &opt) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_below_split makeXferReq failed");
                }
                if (wait_xfer(*lp.a1, req) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_below_split wait_xfer failed");
                }
                shm.write_str("tp_below_split_notif", wait_notif_raw(*lp.a2, lp.a1_name));
                lp.a1->releaseXferReq(req);
                shm.write_slabs("slab_tp_below_split", lp.dst_slabs);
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
                shm.write_slabs("slab_tp_merged_below_split", lp.dst_slabs);
            }

            // 5c. Above split_batch_size (1024 scattered non-merged blocks), reposted twice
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
                opt.notif = "tp_big_0_" + std::to_string(salt & 0xffffu);
                nixlXferReqH *req = nullptr;
                if (lp.a1->makeXferReq(NIXL_WRITE, *lp.local_dlist_h, lidx, *lp.remote_dlist_h,
                                       ridx, req, &opt) != NIXL_SUCCESS) {
                    throw std::runtime_error("tp_above_split makeXferReq failed");
                }
                std::chrono::microseconds dur(0), margin(0);
                nixl_cost_t method = nixl_cost_t::ANALYTICAL_BACKEND;
                nixl_status_t crc = lp.a1->estimateXferCost(req, dur, margin, method);
                shm.write_i64("tp_above_cost_rc", static_cast<int64_t>(crc));
                shm.write_i64("tp_above_cost_dur", static_cast<int64_t>(dur.count()));
                for (int pass = 0; pass < 2; ++pass) {
                    for (size_t s = 0; s < num_slabs; ++s) {
                        fill_bytes(lp.src_slabs[s].data(), lp.src_slabs[s].size(),
                                   (pass == 0 ? seed1 : seed2) + 4500 + s);
                        fill_bytes(lp.dst_slabs[s].data(), lp.dst_slabs[s].size(),
                                   (pass == 0 ? seed2 : seed1) + 4600 + s);
                    }
                    nixl_opt_args_t post_opt;
                    post_opt.notif = "tp_big_" + std::to_string(pass) + "_" +
                                     std::to_string(salt & 0xffffu);
                    nixl_status_t st = lp.a1->postXferReq(req, &post_opt);
                    if (st < NIXL_SUCCESS) throw std::runtime_error("tp_above_split post failed");
                    while (st == NIXL_IN_PROG) st = lp.a1->getXferStatus(req);
                    if (st != NIXL_SUCCESS) throw std::runtime_error("tp_above_split status failed");
                    shm.write_str("tp_above_notif_" + std::to_string(pass),
                                  wait_notif_raw(*lp.a2, lp.a1_name));
                    shm.write_slabs("slab_tp_above_split_pass_" + std::to_string(pass),
                                    lp.dst_slabs);
                }
                nixl_xfer_telem_t telem{};
                nixl_status_t trc = lp.a1->getXferTelemetry(req, telem);
                shm.write_i64("tp_above_telem_rc", static_cast<int64_t>(trc));
                shm.write_u64("tp_above_telem_bytes", telem.totalBytes);
                shm.write_u64("tp_above_telem_descs", telem.descCount);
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
                shm.write_slabs("slab_tp_above_split_read", lp.src_slabs);
            }
        }

        *out_written = shm.written();
        return 0;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_cap, ex.what());
        return 1;
    }
}

__attribute__((visibility("default"))) int
adapter_init_bench(const char *mode,
                   size_t num_slabs,
                   size_t runs_per_slab,
                   size_t blocks_per_run,
                   size_t blk_bytes,
                   size_t split_bs,
                   size_t num_threads,
                   int use_prog_thread,
                   int self_loopback,
                   uint64_t *out_total_blocks,
                   char *err_buf,
                   size_t err_cap) {
    try {
        auto &st = state_for(mode);
        st.release_prepared();
        st.lp.reset();
        st.lp = std::make_unique<LoopbackPair>(
            std::string("B1_") + mode, std::string("B2_") + mode, num_threads, split_bs,
            use_prog_thread != 0, true, self_loopback != 0);
        st.block_bytes = blk_bytes;
        st.runs_per_slab = runs_per_slab;
        st.total_blocks = num_slabs * runs_per_slab * blocks_per_run;
        // 64-byte gap between runs inside a slab keeps runs distinct in prepXferDlist.
        st.run_span = blocks_per_run * blk_bytes + 64;
        const size_t slab_bytes = runs_per_slab * st.run_span;
        std::vector<size_t> sizes(num_slabs, slab_bytes);
        st.lp->setup_slabs(sizes);

        nixl_stride_dlist_t lruns(DRAM_SEG), rruns(DRAM_SEG);
        for (size_t s = 0; s < num_slabs; ++s) {
            for (size_t r = 0; r < runs_per_slab; ++r) {
                uintptr_t la =
                    reinterpret_cast<uintptr_t>(st.lp->src_slabs[s].data() + r * st.run_span);
                uintptr_t ra =
                    reinterpret_cast<uintptr_t>(st.lp->dst_slabs[s].data() + r * st.run_span);
                lruns.addDesc(nixlStrideDesc(la, blk_bytes, 0, blk_bytes, blocks_per_run));
                rruns.addDesc(nixlStrideDesc(ra, blk_bytes, 0, blk_bytes, blocks_per_run));
            }
        }
        if (st.lp->a1->prepXferDlist(lruns, st.lp->local_dlist_h, &st.lp->opt1) != NIXL_SUCCESS ||
            st.lp->a1->prepXferDlist(
                st.lp->a2_name, rruns, st.lp->remote_dlist_h, &st.lp->opt1) != NIXL_SUCCESS) {
            throw std::runtime_error("INIT_BENCH prepXferDlist failed");
        }
        *out_total_blocks = st.total_blocks;
        return 0;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_cap, ex.what());
        return 1;
    }
}

__attribute__((visibility("default"))) int
adapter_close_bench(const char *mode, char *err_buf, size_t err_cap) {
    try {
        auto &st = state_for(mode);
        st.release_prepared();
        st.lp.reset();
        return 0;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_cap, ex.what());
        return 1;
    }
}

__attribute__((visibility("default"))) int
adapter_bench_prep_begin(const char *mode,
                         size_t num_blocks,
                         size_t batch_size,
                         int skip_merge,
                         const char *pattern,
                         uint64_t seed,
                         uint64_t *out_prepared,
                         char *err_buf,
                         size_t err_cap) {
    try {
        auto &st = state_for(mode);
        if (!st.lp) throw std::runtime_error("BENCH_PREP_BEGIN before INIT_BENCH");
        st.release_prepared();

        std::vector<std::vector<int>> all_l(batch_size), all_r(batch_size);
        for (size_t b = 0; b < batch_size; ++b) {
            build_index_pair(st.total_blocks, num_blocks, pattern,
                             seed ^ (b * 0x9e3779b97f4a7c15ULL + 0xABCDEF01ULL),
                             all_l[b], all_r[b]);
        }

        nixl_opt_args_t opt = st.lp->opt1;
        opt.skipDescMerge = (skip_merge != 0);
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

        *out_prepared = st.prepared_handles.size();
        return 0;
    } catch (const std::exception &ex) {
        auto &st = state_for(mode);
        st.release_prepared();
        set_err(err_buf, err_cap, ex.what());
        return 1;
    }
}

__attribute__((visibility("default"))) int
adapter_bench_prep_post_all(const char *mode,
                            uint64_t salt,
                            void *shm_base,
                            size_t shm_cap,
                            uint64_t *out_written,
                            uint64_t *out_total_bytes,
                            uint64_t *out_total_descs,
                            char *err_buf,
                            size_t err_cap) {
    try {
        auto &st = state_for(mode);
        if (!st.lp) throw std::runtime_error("BENCH_PREP_POST_ALL before INIT_BENCH");
        const size_t batch_size = st.prepared_handles.size();
        if (batch_size == 0) throw std::runtime_error("BENCH_PREP_POST_ALL with zero handles");

        // Fill source slabs once and wipe destination slabs once before posting ALL handles.
        for (size_t s = 0; s < st.lp->src_slabs.size(); ++s) {
            fill_bytes(st.lp->src_slabs[s].data(), st.lp->src_slabs[s].size(),
                       salt + s * 131 + 17);
            fill_bytes(st.lp->dst_slabs[s].data(), st.lp->dst_slabs[s].size(),
                       (salt ^ 0x5A5A5A5A5A5A5A5AULL) + s * 257 + 29);
        }

        // Verify estimateXferCost on first and last prepared handles.
        for (size_t check_idx : {size_t{0}, batch_size - 1}) {
            std::chrono::microseconds dur(0), margin(0);
            nixl_cost_t method = nixl_cost_t::ANALYTICAL_BACKEND;
            if (st.lp->a1->estimateXferCost(st.prepared_handles[check_idx], dur, margin, method) !=
                    NIXL_SUCCESS ||
                dur.count() < 0) {
                throw std::runtime_error("BENCH_PREP_POST_ALL estimateXferCost failed");
            }
        }

        ShmWriter shm(shm_base, shm_cap);
        uint64_t total_bytes = 0;
        uint64_t total_descs = 0;
        const size_t num_slabs = st.lp->dst_slabs.size();
        std::vector<uint8_t> per_handle_samples;
        per_handle_samples.reserve(batch_size * num_slabs * 16);

        // Post ALL 100% of prepared handles sequentially so deferred prep cannot hide.
        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t s = 0; s < num_slabs; ++s) {
                uint64_t tag = salt ^ (b * 0x517cc1b727220a95ULL) ^ (s * 0x9e3779b97f4a7c15ULL);
                size_t run_off = (b % st.runs_per_slab) * st.run_span;
                std::memcpy(st.lp->src_slabs[s].data() + run_off, &tag, sizeof(tag));
            }
            nixl_status_t rc = wait_xfer(*st.lp->a1, st.prepared_handles[b]);
            if (rc != NIXL_SUCCESS) {
                throw std::runtime_error("BENCH_PREP_POST_ALL wait_xfer failed");
            }
            nixl_xfer_telem_t telem{};
            if (st.lp->a1->getXferTelemetry(st.prepared_handles[b], telem) != NIXL_SUCCESS) {
                throw std::runtime_error("BENCH_PREP_POST_ALL telemetry failed");
            }
            total_bytes += telem.totalBytes;
            total_descs += telem.descCount;

            // Capture raw destination slice per handle so every handle must transfer data.
            for (size_t s = 0; s < num_slabs; ++s) {
                const auto &slab = st.lp->dst_slabs[s];
                size_t off = ((b * 97 + s * 31) * 16) % (slab.size() - 16);
                per_handle_samples.insert(per_handle_samples.end(), slab.data() + off,
                                          slab.data() + off + 16);
            }
        }

        shm.write_u64("total_bytes", total_bytes);
        shm.write_u64("total_descs", total_descs);
        shm.write_record("handle_samples", per_handle_samples.data(), per_handle_samples.size());
        shm.write_slabs("final_dst_slabs", st.lp->dst_slabs);

        st.release_prepared();
        *out_written = shm.written();
        *out_total_bytes = total_bytes;
        *out_total_descs = total_descs;
        return 0;
    } catch (const std::exception &ex) {
        auto &st = state_for(mode);
        st.release_prepared();
        set_err(err_buf, err_cap, ex.what());
        return 1;
    }
}

__attribute__((visibility("default"))) int
adapter_bench_e2e(const char *mode,
                  size_t num_blocks,
                  size_t iters,
                  int skip_merge,
                  const char *pattern,
                  uint64_t seed,
                  uint64_t salt,
                  void *shm_base,
                  size_t shm_cap,
                  uint64_t *out_written,
                  uint64_t *out_total_bytes,
                  uint64_t *out_total_descs,
                  char *err_buf,
                  size_t err_cap) {
    try {
        auto &st = state_for(mode);
        if (!st.lp) throw std::runtime_error("BENCH_E2E before INIT_BENCH");

        for (size_t s = 0; s < st.lp->src_slabs.size(); ++s) {
            fill_bytes(st.lp->src_slabs[s].data(), st.lp->src_slabs[s].size(),
                       seed + s * 131 + 1);
            fill_bytes(st.lp->dst_slabs[s].data(), st.lp->dst_slabs[s].size(),
                       salt + s * 257 + 7);
        }

        const size_t num_slabs = st.lp->dst_slabs.size();
        std::vector<uint8_t> iter_samples;
        iter_samples.reserve(iters * num_slabs * 16);

        uint64_t total_bytes = 0;
        uint64_t total_descs = 0;
        nixl_opt_args_t opt = st.lp->opt1;
        opt.skipDescMerge = (skip_merge != 0);

        std::vector<int> local_idx, remote_idx;
        for (size_t it = 0; it < iters; ++it) {
            build_index_pair(st.total_blocks, num_blocks, pattern,
                             seed ^ (it * 0x9e3779b97f4a7c15ULL + 0x12345678ULL),
                             local_idx, remote_idx);
            for (size_t s = 0; s < num_slabs; ++s) {
                uint64_t tag = seed ^ (it * 0x517cc1b727220a95ULL) ^ (s * 0x9e3779b97f4a7c15ULL);
                size_t run_off = (it % st.runs_per_slab) * st.run_span;
                std::memcpy(st.lp->src_slabs[s].data() + run_off, &tag, sizeof(tag));
            }
            nixlXferReqH *req = nullptr;
            nixl_status_t rc = st.lp->a1->makeXferReq(
                NIXL_WRITE, *st.lp->local_dlist_h, local_idx, *st.lp->remote_dlist_h,
                remote_idx, req, &opt);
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
            total_bytes += telem.totalBytes;
            total_descs += telem.descCount;
            st.lp->a1->releaseXferReq(req);

            for (size_t s = 0; s < num_slabs; ++s) {
                const auto &slab = st.lp->dst_slabs[s];
                size_t off = ((it * 83 + s * 29) * 16) % (slab.size() - 16);
                iter_samples.insert(iter_samples.end(), slab.data() + off,
                                    slab.data() + off + 16);
            }
        }

        ShmWriter shm(shm_base, shm_cap);
        shm.write_u64("total_bytes", total_bytes);
        shm.write_u64("total_descs", total_descs);
        shm.write_record("iter_samples", iter_samples.data(), iter_samples.size());
        shm.write_slabs("final_dst_slabs", st.lp->dst_slabs);

        *out_written = shm.written();
        *out_total_bytes = total_bytes;
        *out_total_descs = total_descs;
        return 0;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_cap, ex.what());
        return 1;
    }
}

} // extern "C"
