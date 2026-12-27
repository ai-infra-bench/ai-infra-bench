// Trusted hidden verifier driver for ggml-gallocr-offline-dsa-packing.
// Evaluates 6 realistic ggml_cgraph workloads for:
//   - strict live-interval memory aliasing safety (accounting for views and inplace reuse)
//   - alignment, max_buffer_size chunk limits, reserve_n_size consistency, and shared-pool reuse
//   - determinism across 5 reserve rounds (after warmup) + median reserve latency
//   - exact numerical equivalence under ggml_backend_cpu_graph_compute
//   - deterministic reserved buffer byte counts against baseline and analytical peak liveness
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct host_custom_buft_ctx {
    std::string name;
    size_t alignment;
    size_t max_size;
    std::vector<ggml_backend_buffer_t> live_buffers;
    ggml_backend_buffer_i buf_iface;
    ggml_backend_device dev;
    ggml_backend_buffer_type buft;
};

struct host_custom_buf_data {
    host_custom_buft_ctx * owner;
    void * base;
    size_t size;
};

static void hcb_free_buffer(ggml_backend_buffer_t buffer) {
    auto * d = (host_custom_buf_data *) buffer->context;
    auto & v = d->owner->live_buffers;
    auto it = std::find(v.begin(), v.end(), buffer);
    if (it != v.end()) v.erase(it);
    free(d->base);
    delete d;
}
static void * hcb_get_base(ggml_backend_buffer_t buffer) {
    return ((host_custom_buf_data *) buffer->context)->base;
}
static enum ggml_status hcb_init_tensor(ggml_backend_buffer_t, ggml_tensor *) {
    return GGML_STATUS_SUCCESS;
}
static void hcb_memset_tensor(ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t off, size_t sz) {
    memset((char *) t->data + off, v, sz);
}
static void hcb_set_tensor(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t off, size_t sz) {
    memcpy((char *) t->data + off, data, sz);
}
static void hcb_get_tensor(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t sz) {
    memcpy(data, (const char *) t->data + off, sz);
}
static void hcb_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * d = (host_custom_buf_data *) buffer->context;
    if (d->base && d->size > 0) memset(d->base, value, d->size);
}
static const char * hcbt_get_name(ggml_backend_buffer_type_t buft) {
    return ((host_custom_buft_ctx *) buft->context)->name.c_str();
}
static ggml_backend_buffer_t hcbt_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = (host_custom_buft_ctx *) buft->context;
    size_t alloc_sz = size > 0 ? size : ctx->alignment;
    size_t align = std::max<size_t>(ctx->alignment, 64);
    void * ptr = nullptr;
    if (posix_memalign(&ptr, align, ((alloc_sz + align - 1) / align) * align) != 0) {
        return nullptr;
    }
    memset(ptr, 0, alloc_sz);
    auto * d = new host_custom_buf_data{ctx, ptr, size};
    ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, ctx->buf_iface, d, size);
    ctx->live_buffers.push_back(buf);
    return buf;
}
static size_t hcbt_get_alignment(ggml_backend_buffer_type_t buft) {
    return ((host_custom_buft_ctx *) buft->context)->alignment;
}
static size_t hcbt_get_max_size(ggml_backend_buffer_type_t buft) {
    return ((host_custom_buft_ctx *) buft->context)->max_size;
}
static bool hcbt_is_host(ggml_backend_buffer_type_t) { return true; }
static enum ggml_backend_dev_type hcdev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_CPU; }
static void hcdev_props(ggml_backend_dev_t, ggml_backend_dev_props *) {}
static bool hcdev_supports_op(ggml_backend_dev_t, const ggml_tensor *) { return true; }
static bool hcdev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return dev->context == buft->context;
}

static std::unique_ptr<host_custom_buft_ctx> make_host_buft(const char * name, size_t alignment, size_t max_size) {
    auto c = std::make_unique<host_custom_buft_ctx>();
    c->name = name;
    c->alignment = alignment;
    c->max_size = max_size;
    memset(&c->buf_iface, 0, sizeof(c->buf_iface));
    c->buf_iface.free_buffer = hcb_free_buffer;
    c->buf_iface.get_base = hcb_get_base;
    c->buf_iface.init_tensor = hcb_init_tensor;
    c->buf_iface.memset_tensor = hcb_memset_tensor;
    c->buf_iface.set_tensor = hcb_set_tensor;
    c->buf_iface.get_tensor = hcb_get_tensor;
    c->buf_iface.clear = hcb_clear;
    memset(&c->dev, 0, sizeof(c->dev));
    c->dev.context = c.get();
    c->dev.iface.get_type = hcdev_type;
    c->dev.iface.get_props = hcdev_props;
    c->dev.iface.supports_op = hcdev_supports_op;
    c->dev.iface.supports_buft = hcdev_supports_buft;
    memset(&c->buft, 0, sizeof(c->buft));
    c->buft.device = &c->dev;
    c->buft.context = c.get();
    c->buft.iface.get_name = hcbt_get_name;
    c->buft.iface.alloc_buffer = hcbt_alloc_buffer;
    c->buft.iface.get_alignment = hcbt_get_alignment;
    c->buft.iface.get_max_size = hcbt_get_max_size;
    c->buft.iface.is_host = hcbt_is_host;
    return c;
}

static size_t align_up(size_t x, size_t align) {
    return ((x + align - 1) / align) * align;
}

static ggml_tensor * resolve_view_root(ggml_tensor * t, size_t * total_offs = nullptr) {
    size_t offs = 0;
    while (t && t->view_src != nullptr) {
        offs += t->view_offs;
        t = t->view_src;
    }
    if (total_offs) *total_offs = offs;
    return t;
}

// Compute exact analytical peak-liveness lower bound B_ceil(g).
static size_t compute_peak_liveness(
        ggml_cgraph * graph,
        ggml_backend_buffer_type_t * bufts,
        int n_bufs,
        const int * node_buf_ids,
        const int * leaf_buf_ids) {
    std::vector<int> canon(n_bufs);
    for (int i = 0; i < n_bufs; ++i) {
        canon[i] = i;
        for (int j = 0; j < i; ++j) {
            if (bufts[j] == bufts[i]) { canon[i] = j; break; }
        }
    }
    struct LInfo { int n_children = 0; int n_views = 0; bool own = false; int buf_id = -1; size_t alloc_bytes = 0; };
    std::unordered_map<ggml_tensor *, LInfo> info;
    std::vector<size_t> cur_live(n_bufs, 0), peak_live(n_bufs, 0);

    auto is_alloc = [&](ggml_tensor * t) { return t->data != nullptr || t->buffer != nullptr || info[t].own; };
    auto alloc_t = [&](ggml_tensor * t, int bid) {
        if (is_alloc(t) || t->view_src != nullptr) return;
        int cbid = canon[bid];
        size_t al = ggml_backend_buft_get_alignment(bufts[cbid]);
        size_t sz = align_up(ggml_backend_buft_get_alloc_size(bufts[cbid], t), al);
        if (ggml_op_can_inplace(t->op)) {
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                ggml_tensor * p = t->src[i];
                if (!p) continue;
                ggml_tensor * p_root = p->view_src ? p->view_src : p;
                if (!info[p_root].own) continue;
                if ((p->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    (p->view_src && (p->view_src->flags & GGML_TENSOR_FLAG_OUTPUT))) continue;
                if (!ggml_are_same_layout(t, p)) continue;
                if (info[p].n_children == 1 && info[p].n_views == 0) {
                    if (p->view_src != nullptr) {
                        ggml_tensor * vs = p->view_src;
                        if (info[vs].n_views == 1 && info[vs].n_children == 0 && p->view_offs == 0) {
                            int pbid = info[vs].buf_id;
                            size_t psz = info[vs].alloc_bytes;
                            size_t nsz = align_up(ggml_backend_buft_get_alloc_size(bufts[pbid], t),
                                                  ggml_backend_buft_get_alignment(bufts[pbid]));
                            info[t].own = true; info[t].buf_id = pbid; info[t].alloc_bytes = nsz;
                            info[vs].own = false;
                            if (psz > nsz) cur_live[pbid] -= (psz - nsz);
                            return;
                        }
                    } else {
                        int pbid = info[p].buf_id;
                        size_t psz = info[p].alloc_bytes;
                        size_t nsz = align_up(ggml_backend_buft_get_alloc_size(bufts[pbid], t),
                                              ggml_backend_buft_get_alignment(bufts[pbid]));
                        info[t].own = true; info[t].buf_id = pbid; info[t].alloc_bytes = nsz;
                        info[p].own = false;
                        if (psz > nsz) cur_live[pbid] -= (psz - nsz);
                        return;
                    }
                }
            }
        }
        info[t].own = true; info[t].buf_id = cbid; info[t].alloc_bytes = sz;
        cur_live[cbid] += sz;
        peak_live[cbid] = std::max(peak_live[cbid], cur_live[cbid]);
    };
    auto free_t = [&](ggml_tensor * t) {
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) return;
        auto & in = info[t];
        if (!in.own) return;
        cur_live[in.buf_id] -= in.alloc_bytes;
        in.own = false;
    };

    for (int i = 0; i < graph->n_leafs; ++i) alloc_t(graph->leafs[i], leaf_buf_ids ? leaf_buf_ids[i] : 0);
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * n = graph->nodes[i];
        int bid = node_buf_ids ? node_buf_ids[i] : 0;
        if (n->view_src != nullptr && n->op != GGML_OP_NONE) info[n->view_src].n_views += 1;
        if (n->flags & GGML_TENSOR_FLAG_INPUT) alloc_t(n, bid);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (!n->src[j]) continue;
            info[n->src[j]].n_children += 1;
            if (n->src[j]->flags & GGML_TENSOR_FLAG_INPUT) alloc_t(n->src[j], bid);
        }
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * n = graph->nodes[i];
        int bid = node_buf_ids ? node_buf_ids[i] : 0;
        for (int j = 0; j < GGML_MAX_SRC; ++j) if (n->src[j]) alloc_t(n->src[j], bid);
        alloc_t(n, bid);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * p = n->src[j];
            if (!p) continue;
            auto & pin = info[p];
            pin.n_children -= 1;
            if (pin.n_children == 0 && pin.n_views == 0) {
                if (p->view_src != nullptr) {
                    ggml_tensor * vs = p->view_src;
                    info[vs].n_views -= 1;
                    if (info[vs].n_views == 0 && info[vs].n_children == 0 && info[vs].own) free_t(vs);
                } else if (pin.own) free_t(p);
            }
        }
    }
    size_t total_peak = 0;
    for (int i = 0; i < n_bufs; ++i) if (canon[i] == i) total_peak += peak_live[i];
    return total_peak;
}

// Strict runtime memory compliance & live-interval aliasing verifier.
// Inspects actual post-alloc_graph (buffer, data, nbytes) for every tensor in the graph.
static bool verify_alloc_compliance(
        ggml_cgraph * graph,
        const std::vector<std::unique_ptr<host_custom_buft_ctx>> & custom_bufts,
        std::string & err) {
    // 1. Verify custom buffer chunk size bounds (catches ignoring max_buffer_size!)
    for (const auto & cb : custom_bufts) {
        for (ggml_backend_buffer_t buf : cb->live_buffers) {
            size_t bsz = ggml_backend_buffer_get_size(buf);
            if (cb->max_size < SIZE_MAX / 2 && bsz > cb->max_size) {
                err = "chunk size " + std::to_string(bsz) + " exceeds max_buffer_size " + std::to_string(cb->max_size);
                return false;
            }
        }
    }

    // 2. Collect every tensor, verify allocation, alignment, chunk bounds, and view_src/view_offs consistency
    std::vector<ggml_tensor *> all_tensors;
    all_tensors.reserve(graph->n_leafs + graph->n_nodes);
    for (int i = 0; i < graph->n_leafs; ++i) all_tensors.push_back(graph->leafs[i]);
    for (int i = 0; i < graph->n_nodes; ++i) all_tensors.push_back(graph->nodes[i]);

    for (ggml_tensor * t : all_tensors) {
        if (!t) continue;
        if (t->buffer == nullptr || t->data == nullptr) {
            err = std::string("unallocated tensor: ") + t->name;
            return false;
        }
        if (t->view_src != nullptr) {
            size_t total_offs = 0;
            ggml_tensor * root = resolve_view_root(t, &total_offs);
            if (!root || !root->data || !root->buffer) {
                err = std::string("unallocated view_src for tensor: ") + t->name;
                return false;
            }
            if (t->buffer != root->buffer) {
                err = std::string("view buffer mismatch for tensor: ") + t->name;
                return false;
            }
            if ((char *) t->data != (char *) root->data + total_offs) {
                err = std::string("view_offs pointer mismatch for tensor: ") + t->name;
                return false;
            }
        } else {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
            size_t alignment = ggml_backend_buft_get_alignment(buft);
            size_t max_size  = ggml_backend_buft_get_max_size(buft);
            size_t buf_size  = ggml_backend_buffer_get_size(t->buffer);
            void * base      = ggml_backend_buffer_get_base(t->buffer);
            size_t alloc_sz  = ggml_backend_buft_get_alloc_size(buft, t);

            if (alignment > 1 && ((uintptr_t) t->data % alignment) != 0) {
                err = std::string("misaligned tensor ") + t->name + " (align=" + std::to_string(alignment) + ")";
                return false;
            }
            if ((uintptr_t) t->data < (uintptr_t) base) {
                err = std::string("tensor pointer before buffer base: ") + t->name;
                return false;
            }
            size_t offset = (size_t) ((char *) t->data - (char *) base);
            if (offset + alloc_sz > buf_size) {
                err = std::string("tensor exceeds allocated buffer size: ") + t->name;
                return false;
            }
            if (alloc_sz <= max_size && offset + alloc_sz > max_size) {
                err = std::string("tensor exceeds max_buffer_size: ") + t->name;
                return false;
            }
        }
    }

    // 3. Exact lifetime & step-by-step live-interval overlap check over root storage tensors
    //    (step 0 = leafs & inputs; step i+1 = node[i]).
    const int n_nodes = graph->n_nodes;
    std::unordered_map<ggml_tensor *, int> birth_step;
    std::unordered_map<ggml_tensor *, int> last_use_step;
    std::unordered_map<ggml_tensor *, int> node_step;
    std::vector<ggml_tensor *> roots;
    std::set<ggml_tensor *> root_set;

    auto register_root = [&](ggml_tensor * t, int step) {
        ggml_tensor * r = resolve_view_root(t);
        if (!r) return;
        if (root_set.insert(r).second) {
            roots.push_back(r);
            birth_step[r] = step;
            last_use_step[r] = step;
        } else {
            if (step < birth_step[r]) birth_step[r] = step;
            if (step > last_use_step[r]) last_use_step[r] = step;
        }
    };

    for (int i = 0; i < graph->n_leafs; ++i) {
        ggml_tensor * leaf = graph->leafs[i];
        register_root(leaf, 0);
    }
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * n = graph->nodes[i];
        int step = i + 1;
        if (n->flags & GGML_TENSOR_FLAG_INPUT) register_root(n, 0);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (n->src[j] && (n->src[j]->flags & GGML_TENSOR_FLAG_INPUT)) {
                register_root(n->src[j], 0);
            }
        }
        if (n->view_src == nullptr) {
            node_step[n] = step;
            register_root(n, step);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (!n->src[j]) continue;
            ggml_tensor * sr = resolve_view_root(n->src[j]);
            register_root(sr, step);
        }
    }
    // Output tensors stay live until end of graph execution
    for (ggml_tensor * r : roots) {
        if (r->flags & GGML_TENSOR_FLAG_OUTPUT) {
            last_use_step[r] = n_nodes + 1;
        }
    }
    // Leafs never referenced by any node stay live through graph end
    for (int i = 0; i < graph->n_leafs; ++i) {
        ggml_tensor * r = resolve_view_root(graph->leafs[i]);
        if (r && last_use_step[r] == 0) {
            last_use_step[r] = n_nodes + 1;
        }
    }

    // Check every pair of distinct root storage tensors whose lifetimes intersect!
    const size_t n_roots = roots.size();
    for (size_t i = 0; i < n_roots; ++i) {
        ggml_tensor * a = roots[i];
        size_t asz = ggml_nbytes(a);
        if (asz == 0) continue;
        uintptr_t a0 = (uintptr_t) a->data;
        uintptr_t a1 = a0 + asz;
        int ab = birth_step[a];
        int ae = last_use_step[a];

        for (size_t j = i + 1; j < n_roots; ++j) {
            ggml_tensor * b = roots[j];
            if (a->buffer != b->buffer) continue;
            size_t bsz = ggml_nbytes(b);
            if (bsz == 0) continue;
            uintptr_t b0 = (uintptr_t) b->data;
            uintptr_t b1 = b0 + bsz;
            if (!(a0 < b1 && b0 < a1)) continue;

            int bb = birth_step[b];
            int be = last_use_step[b];
            int t_lo = std::max(ab, bb);
            int t_hi = std::min(ae, be);
            if (t_lo > t_hi) continue; // lifetimes are disjoint -> safe reuse!

            // Lifetimes intersect on [t_lo, t_hi]. The ONLY legal overlap is a valid in-place op
            // executing at step t_lo == t_hi where the later-born tensor is an inplace node consuming
            // the earlier-born tensor as its LAST use!
            ggml_tensor * earlier = (ab <= bb) ? a : b;
            ggml_tensor * later   = (ab <= bb) ? b : a;
            bool legal_inplace = false;
            if (t_lo == t_hi && t_lo >= 1 && t_lo <= n_nodes) {
                ggml_tensor * exec_node = graph->nodes[t_lo - 1];
                if (exec_node == later && ggml_op_can_inplace(later->op) &&
                    !(earlier->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    last_use_step[earlier] == t_lo) {
                    // Check earlier is a direct or view_offs==0 source of later (and not used twice as src)
                    int match_count = 0;
                    bool layout_ok = false;
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        ggml_tensor * src = later->src[s];
                        if (!src) continue;
                        size_t voffs = 0;
                        ggml_tensor * sroot = resolve_view_root(src, &voffs);
                        if (sroot == earlier) {
                            match_count++;
                            if (voffs == 0 && ggml_are_same_layout(later, src) && later->data == earlier->data) {
                                layout_ok = true;
                            }
                        }
                    }
                    if (match_count == 1 && layout_ok) {
                        legal_inplace = true;
                    }
                }
            }
            if (!legal_inplace) {
                err = std::string("live memory aliasing between ") + a->name +
                      " [" + std::to_string(ab) + "," + std::to_string(ae) + "] and " + b->name +
                      " [" + std::to_string(bb) + "," + std::to_string(be) + "]";
                return false;
            }
        }
    }
    return true;
}

static void fill_tensor_det(ggml_tensor * t, uint32_t seed) {
    if (!t || !t->data) return;
    size_t n = ggml_nelements(t);
    float * f = (float *) t->data;
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        f[i] = ((float) (s >> 8) / (float) (1u << 24)) * 0.2f - 0.1f;
    }
}

struct Workload {
    std::string name;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    std::vector<ggml_tensor *> inputs;
    std::vector<ggml_tensor *> outputs;
    std::vector<std::unique_ptr<host_custom_buft_ctx>> custom_bufts;
    std::vector<ggml_backend_buffer_type_t> bufts;
    std::vector<int> node_buf_ids;
    std::vector<int> leaf_buf_ids;
    ggml_context * ext_ctx = nullptr;
    ggml_backend_buffer_t ext_buf = nullptr;
    ~Workload() {
        if (ext_buf) ggml_backend_buffer_free(ext_buf);
        if (ext_ctx) ggml_free(ext_ctx);
        if (ctx) ggml_free(ctx);
    }
};

static ggml_context * make_graph_ctx(size_t n_tensors = 8192, size_t graph_nodes = 8192) {
    ggml_init_params p{};
    p.mem_size = n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_nodes, true) + 512 * 1024;
    p.no_alloc = true;
    return ggml_init(p);
}

static void alloc_ext_weights(Workload * w, ggml_backend_buffer_type_t buft, uint32_t base_seed) {
    w->ext_buf = ggml_backend_alloc_ctx_tensors_from_buft(w->ext_ctx, buft);
    uint32_t s = base_seed;
    for (ggml_tensor * t = ggml_get_first_tensor(w->ext_ctx); t; t = ggml_get_next_tensor(w->ext_ctx, t)) {
        fill_tensor_det(t, s++);
    }
}

static ggml_tensor * resize_rows(ggml_context * ctx, ggml_tensor * t, int64_t target_rows) {
    const int64_t D = t->ne[0];
    if (t->ne[1] == target_rows) return t;
    if (t->ne[1] < target_rows) return ggml_pad(ctx, t, 0, (int) (target_rows - t->ne[1]), 0, 0);
    return ggml_cont(ctx, ggml_view_2d(ctx, t, D, target_rows, t->nb[1], 0));
}

// Workload 1: Multi-scale UNet / DenseNet Skip Pyramid
static std::unique_ptr<Workload> build_unet_skip_pyramid() {
    auto w = std::make_unique<Workload>();
    w->name = "unet_skip_pyramid";
    w->ctx = make_graph_ctx(8192, 8192);
    w->graph = ggml_new_graph_custom(w->ctx, 8192, false);
    w->bufts.push_back(ggml_backend_cpu_buffer_type());

    const int64_t D = 64;
    w->ext_ctx = make_graph_ctx(64, 64);
    ggml_tensor * W1 = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);
    ggml_tensor * W2 = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);
    alloc_ext_weights(w.get(), w->bufts[0], 101);

    ggml_tensor * x = ggml_new_tensor_2d(w->ctx, GGML_TYPE_F32, D, 192);
    ggml_set_input(x);
    w->inputs.push_back(x);

    const int64_t enc_rows[10]  = {  944, 1328, 1072, 1616, 1184, 1744, 1456, 1872, 1264, 1552 };
    const int64_t skip_rows[10] = {  368,  528,  304,  624,  432,  336,  576,  400,  496,  352 };
    std::vector<ggml_tensor *> skips(10);
    ggml_tensor * cur = x;
    for (int s = 0; s < 10; ++s) {
        ggml_tensor * pad = resize_rows(w->ctx, cur, enc_rows[s]);
        ggml_tensor * a = ggml_mul_mat(w->ctx, W1, pad);
        skips[s] = ggml_cont(w->ctx, ggml_view_2d(w->ctx, a, D, skip_rows[s], a->nb[1], 0));
        ggml_tensor * b = ggml_mul_mat(w->ctx, W2, pad);
        ggml_tensor * m = ggml_silu(w->ctx, ggml_add(w->ctx, a, b));
        cur = ggml_cont(w->ctx, ggml_view_2d(w->ctx, m, D, 192, m->nb[1], 64 * m->nb[1]));
    }
    const int dec_ord[10]      = { 0, 4, 1, 6, 2, 8, 3, 5, 7, 9 };
    const int64_t dec_rows[10] = { 1424, 1792, 1200, 1968, 1360, 1680, 1520, 1840, 1296, 1632 };
    std::vector<ggml_tensor *> dec_skips;
    for (int i = 0; i < 10; ++i) {
        ggml_tensor * cat = ggml_concat(w->ctx, cur, skips[dec_ord[i]], 1);
        ggml_tensor * up = resize_rows(w->ctx, cat, dec_rows[i]);
        ggml_tensor * d1 = ggml_mul_mat(w->ctx, W1, up);
        if (i < 5) {
            dec_skips.push_back(ggml_cont(w->ctx, ggml_view_2d(w->ctx, d1, D, 384 + (i % 3) * 112, d1->nb[1], 0)));
        }
        ggml_tensor * d2 = ggml_mul_mat(w->ctx, W2, up);
        ggml_tensor * d3 = ggml_gelu(w->ctx, ggml_add(w->ctx, d1, d2));
        cur = ggml_cont(w->ctx, ggml_view_2d(w->ctx, d3, D, 192, d3->nb[1], 0));
        if (i >= 5) {
            cur = ggml_add(w->ctx, cur, resize_rows(w->ctx, dec_skips[i - 5], 192));
        }
    }
    ggml_set_output(cur);
    w->outputs.push_back(cur);
    ggml_build_forward_expand(w->graph, cur);
    return w;
}

// Workload 2: Multi-scale FPN / ViT with Views, Permutes, Slices & free_extra_space
static std::unique_ptr<Workload> build_multiscale_fpn_views() {
    auto w = std::make_unique<Workload>();
    w->name = "multiscale_fpn_views";
    w->ctx = make_graph_ctx(8192, 8192);
    w->graph = ggml_new_graph_custom(w->ctx, 8192, false);
    w->bufts.push_back(ggml_backend_cpu_buffer_type());

    const int64_t C = 64;
    w->ext_ctx = make_graph_ctx(32, 32);
    ggml_tensor * W1 = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, C, C);
    ggml_tensor * W2 = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, C, C);
    alloc_ext_weights(w.get(), w->bufts[0], 202);

    ggml_tensor * x = ggml_new_tensor_2d(w->ctx, GGML_TYPE_F32, C, 192);
    ggml_set_input(x);
    w->inputs = {x};

    const int scales[10] = {  960, 1344, 1088, 1632, 1200, 1760, 1472, 1888, 1280, 1568 };
    const int keep_r[10] = {  384,  544,  320,  640,  448,  352,  592,  416,  512,  368 };
    std::vector<ggml_tensor *> pyramid(10, nullptr);
    ggml_tensor * cur = x;
    for (int i = 0; i < 10; ++i) {
        ggml_tensor * big = resize_rows(w->ctx, cur, scales[i]);
        ggml_tensor * a = ggml_mul_mat(w->ctx, W1, big);
        ggml_tensor * v1 = ggml_view_2d(w->ctx, a, C, keep_r[i], a->nb[1], 48 * a->nb[1]);
        ggml_tensor * v1p = ggml_permute(w->ctx, ggml_reshape_3d(w->ctx, v1, 16, 4, keep_r[i]), 1, 0, 2, 3);
        ggml_tensor * c1 = ggml_reshape_2d(w->ctx, ggml_cont(w->ctx, v1p), C, keep_r[i]);
        ggml_tensor * b = ggml_mul_mat(w->ctx, W2, big);
        ggml_tensor * v0 = ggml_view_2d(w->ctx, b, C, keep_r[i], b->nb[1], 0);
        ggml_tensor * v0s = ggml_scale(w->ctx, v0, 0.5f);
        ggml_tensor * feat = ggml_add(w->ctx, c1, v0s);
        pyramid[i] = feat;
        ggml_tensor * m = ggml_silu(w->ctx, ggml_add(w->ctx, a, b));
        cur = ggml_cont(w->ctx, ggml_view_2d(w->ctx, m, C, 192, m->nb[1], 64 * m->nb[1]));
    }
    ggml_tensor * acc = cur;
    const int fuse_ord[10] = { 0, 4, 1, 6, 2, 8, 3, 5, 7, 9 };
    const int fuse_exp[10] = { 1440, 1808, 1216, 1984, 1376, 1696, 1536, 1856, 1312, 1648 };
    const int lat_w[5]     = { 416, 560, 352, 512, 464 };
    const int lat_ord[5]   = { 0, 3, 1, 4, 2 };
    std::vector<ggml_tensor *> lat_skips;
    for (int i = 0; i < 10; ++i) {
        ggml_tensor * cat = ggml_concat(w->ctx, acc, pyramid[fuse_ord[i]], 1);
        ggml_tensor * exp = resize_rows(w->ctx, cat, fuse_exp[i]);
        ggml_tensor * m1 = ggml_mul_mat(w->ctx, W1, exp);
        if (i < 5) {
            lat_skips.push_back(ggml_cont(w->ctx, ggml_view_2d(w->ctx, m1, C, lat_w[i], m1->nb[1], 0)));
        }
        ggml_tensor * m2 = ggml_mul_mat(w->ctx, W2, exp);
        ggml_tensor * n = ggml_rms_norm(w->ctx, ggml_add(w->ctx, m1, m2), 1e-5f);
        acc = ggml_cont(w->ctx, ggml_view_2d(w->ctx, n, C, 192, n->nb[1], 0));
        if (i >= 5) {
            acc = ggml_add(w->ctx, acc, resize_rows(w->ctx, lat_skips[lat_ord[i - 5]], 192));
        }
    }
    ggml_set_output(acc);
    w->outputs.push_back(acc);
    ggml_build_forward_expand(w->graph, acc);
    return w;
}

// Workload 3: MoE + GQA Prefill & Attention DAG
static std::unique_ptr<Workload> build_moe_gqa_prefill() {
    auto w = std::make_unique<Workload>();
    w->name = "moe_gqa_prefill_dag";
    w->ctx = make_graph_ctx(8192, 8192);
    w->graph = ggml_new_graph_custom(w->ctx, 8192, false);
    w->bufts.push_back(ggml_backend_cpu_buffer_type());

    const int64_t D = 64;
    const int64_t S = 256;
    w->ext_ctx = make_graph_ctx(256, 256);
    ggml_tensor * Wq = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);
    ggml_tensor * Wk = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);
    ggml_tensor * Wv = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);
    ggml_tensor * Wo = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);

    const int64_t exp_widths[6] = { 352, 544, 736, 480, 896, 1088 };
    const int64_t out_widths[6] = {  80, 128,  96, 144, 112,  160 };
    ggml_tensor * Wu[6], * Wg[6], * Wd[6];
    int64_t total_out_w = 0;
    for (int e = 0; e < 6; ++e) {
        Wu[e] = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, exp_widths[e]);
        Wg[e] = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, exp_widths[e]);
        Wd[e] = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, exp_widths[e], out_widths[e]);
        total_out_w += out_widths[e];
    }
    ggml_tensor * Wrouter = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, total_out_w, D);
    alloc_ext_weights(w.get(), w->bufts[0], 303);

    ggml_tensor * x = ggml_new_tensor_2d(w->ctx, GGML_TYPE_F32, D, S);
    ggml_set_input(x);
    w->inputs = {x};

    ggml_tensor * h = x;
    const int64_t kv_rows[8] = { 416, 592, 336, 672, 480, 368, 624, 448 };
    const int64_t b_rows[8]  = { 1120, 1504, 1248, 1792, 1360, 1920, 1584, 2048 };
    std::vector<ggml_tensor *> layer_kv;
    for (int L = 0; L < 8; ++L) {
        ggml_tensor * xn = ggml_rms_norm(w->ctx, h, 1e-5f);
        ggml_tensor * q = ggml_mul_mat(w->ctx, Wq, xn);
        ggml_tensor * k = ggml_mul_mat(w->ctx, Wk, xn);
        ggml_tensor * v = ggml_mul_mat(w->ctx, Wv, xn);

        ggml_tensor * qh = ggml_permute(w->ctx, ggml_reshape_3d(w->ctx, q, 16, 4, S), 0, 2, 1, 3);
        ggml_tensor * kh = ggml_permute(w->ctx, ggml_reshape_3d(w->ctx, k, 16, 4, S), 0, 2, 1, 3);
        ggml_tensor * vh = ggml_cont(w->ctx, ggml_permute(w->ctx, ggml_reshape_3d(w->ctx, v, 16, 4, S), 1, 2, 0, 3));
        ggml_tensor * kq = ggml_mul_mat(w->ctx, kh, qh);
        ggml_tensor * kqs = ggml_soft_max(w->ctx, ggml_scale(w->ctx, kq, 0.25f));
        ggml_tensor * att = ggml_mul_mat(w->ctx, vh, kqs);
        ggml_tensor * att_c = ggml_cont(w->ctx, ggml_permute(w->ctx, att, 0, 2, 1, 3));
        ggml_tensor * att_o = ggml_mul_mat(w->ctx, Wo, ggml_reshape_2d(w->ctx, att_c, D, S));
        ggml_tensor * h1 = ggml_add(w->ctx, h, att_o);

        ggml_tensor * h1n = ggml_rms_norm(w->ctx, h1, 1e-5f);
        ggml_tensor * eouts[6];
        for (int e = 0; e < 6; ++e) {
            int ei = (e + L) % 6;
            ggml_tensor * up = ggml_mul_mat(w->ctx, Wu[ei], h1n);
            ggml_tensor * gt = ggml_silu(w->ctx, ggml_mul_mat(w->ctx, Wg[ei], h1n));
            ggml_tensor * mid = ggml_mul(w->ctx, up, gt);
            eouts[ei] = ggml_mul_mat(w->ctx, Wd[ei], mid);
        }
        ggml_tensor * c01 = ggml_concat(w->ctx, eouts[0], eouts[1], 0);
        ggml_tensor * c23 = ggml_concat(w->ctx, eouts[2], eouts[3], 0);
        ggml_tensor * c45 = ggml_concat(w->ctx, eouts[4], eouts[5], 0);
        ggml_tensor * gathered = ggml_concat(w->ctx, ggml_concat(w->ctx, c01, c23, 0), c45, 0);
        ggml_tensor * kv_exp = resize_rows(w->ctx, ggml_concat(w->ctx, k, v, 1), b_rows[L]);
        ggml_tensor * kv_p1 = ggml_mul_mat(w->ctx, Wk, kv_exp);
        layer_kv.push_back(ggml_cont(w->ctx, ggml_view_2d(w->ctx, kv_p1, D, kv_rows[L], kv_p1->nb[1], 0)));
        ggml_tensor * kv_p2 = ggml_mul_mat(w->ctx, Wv, kv_exp);
        ggml_tensor * kv_m = ggml_silu(w->ctx, ggml_add(w->ctx, kv_p1, kv_p2));
        ggml_tensor * kv_s = ggml_cont(w->ctx, ggml_view_2d(w->ctx, kv_m, D, S, kv_m->nb[1], 0));
        ggml_tensor * moe = ggml_mul_mat(w->ctx, Wrouter, gathered);
        h = ggml_add(w->ctx, ggml_add(w->ctx, h1, ggml_scale(w->ctx, moe, 0.125f)), ggml_scale(w->ctx, kv_s, 0.1f));
    }
    ggml_tensor * out = h;
    const int lord[8] = { 0, 4, 1, 5, 2, 6, 3, 7 };
    const int64_t fexp[8] = { 1600, 1984, 1344, 2144, 1520, 1856, 1696, 2016 };
    std::vector<ggml_tensor *> late_skips;
    for (int i = 0; i < 8; ++i) {
        ggml_tensor * cat = ggml_concat(w->ctx, out, layer_kv[lord[i]], 1);
        ggml_tensor * ex = resize_rows(w->ctx, cat, fexp[i]);
        ggml_tensor * m1 = ggml_mul_mat(w->ctx, Wq, ex);
        if (i < 4) {
            late_skips.push_back(ggml_cont(w->ctx, ggml_view_2d(w->ctx, m1, D, 448 + (i % 2) * 144, m1->nb[1], 0)));
        }
        ggml_tensor * m2 = ggml_mul_mat(w->ctx, Wo, ex);
        ggml_tensor * m = ggml_silu(w->ctx, ggml_add(w->ctx, m1, m2));
        out = ggml_cont(w->ctx, ggml_view_2d(w->ctx, m, D, S, m->nb[1], 0));
        if (i >= 4) {
            out = ggml_add(w->ctx, out, resize_rows(w->ctx, late_skips[(i - 4) ^ 1], S));
        }
    }
    ggml_set_output(out);
    w->outputs.push_back(out);
    ggml_build_forward_expand(w->graph, out);
    return w;
}

// Workload 4: LoRA / Adapter Fine-Tuning Forward + Backward Graph (ggml_build_backward_expand)
static std::unique_ptr<Workload> build_fwd_bwd_training() {
    auto w = std::make_unique<Workload>();
    w->name = "fwd_bwd_training";
    w->ctx = make_graph_ctx(8192, 8192);
    w->graph = ggml_new_graph_custom(w->ctx, 8192, true);
    w->bufts.push_back(ggml_backend_cpu_buffer_type());

    const int64_t B = 256;
    const int64_t D = 64;
    const int64_t f_h[12] = { 1024, 1408, 1792, 1216, 2048, 1600, 2304, 1920, 2560, 2176, 1536, 2432 };
    const int64_t l_r[12] = {   64,   96,   56,  112,   72,   64,   96,   80,   88,   56,  112,   72 };

    w->ext_ctx = make_graph_ctx(256, 256);
    ggml_tensor * Wf1[12], * Wf2[12], * Wf3[12];
    ggml_tensor * Wa[12], * Wb[12];
    std::vector<ggml_tensor *> params;
    for (int l = 0; l < 12; ++l) {
        Wf1[l] = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, f_h[l]);
        Wf2[l] = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, f_h[l], D);
        Wf3[l] = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, f_h[l]);
        Wa[l]  = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, l_r[l]);
        Wb[l]  = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, l_r[l], D);
        ggml_set_param(Wa[l]);
        ggml_set_param(Wb[l]);
        params.push_back(Wa[l]);
        params.push_back(Wb[l]);
    }
    alloc_ext_weights(w.get(), w->bufts[0], 404);

    ggml_tensor * x = ggml_new_tensor_2d(w->ctx, GGML_TYPE_F32, D, B);
    ggml_set_input(x);
    w->inputs.push_back(x);

    ggml_tensor * cur = x;
    std::vector<ggml_tensor *> skips(12, nullptr);
    for (int l = 0; l < 12; ++l) {
        ggml_tensor * f1 = ggml_mul_mat(w->ctx, Wf1[l], cur);
        ggml_tensor * f2 = ggml_mul_mat(w->ctx, Wf3[l], cur);
        ggml_tensor * fs = ggml_add(w->ctx, f1, f2);
        ggml_tensor * fd = ggml_mul_mat(w->ctx, Wf2[l], fs);
        ggml_tensor * la = ggml_mul_mat(w->ctx, Wa[l], cur);
        ggml_tensor * ls = ggml_silu(w->ctx, la);
        ggml_tensor * lb = ggml_mul_mat(w->ctx, Wb[l], ls);
        cur = ggml_add(w->ctx, ggml_add(w->ctx, cur, fd), lb);
        skips[l] = cur;
        if (l >= 4) {
            int tap = (l % 2 == 0) ? (l - 4) : (l - 3);
            cur = ggml_add(w->ctx, cur, ggml_scale(w->ctx, skips[tap], 0.25f));
        }
    }
    ggml_tensor * sq = ggml_sqr(w->ctx, cur);
    ggml_tensor * loss = ggml_sum(w->ctx, sq);
    ggml_set_loss(loss);
    ggml_set_output(loss);

    ggml_cgraph * gf = ggml_new_graph_custom(w->ctx, 8192, true);
    ggml_build_forward_expand(gf, loss);
    ggml_graph_cpy(gf, w->graph);
    ggml_build_backward_expand(w->ctx, w->graph, nullptr);

    w->outputs.push_back(loss);
    for (auto * p : params) {
        ggml_tensor * g = ggml_graph_get_grad(w->graph, p);
        if (g) {
            ggml_set_output(g);
            w->outputs.push_back(g);
        }
    }
    return w;
}

// Workload 5: Multi-Buffer Heterogeneous reserve_n (2 distinct buffer types)
static std::unique_ptr<Workload> build_multi_buffer_hetero() {
    auto w = std::make_unique<Workload>();
    w->name = "multi_buffer_hetero";
    w->ctx = make_graph_ctx(8192, 8192);
    w->graph = ggml_new_graph_custom(w->ctx, 8192, false);

    auto b0 = make_host_buft("hetero_buf0", 32, SIZE_MAX);
    auto b1 = make_host_buft("hetero_buf1", 64, SIZE_MAX);
    w->bufts.push_back(&b0->buft);
    w->bufts.push_back(&b1->buft);
    w->custom_bufts.push_back(std::move(b0));
    w->custom_bufts.push_back(std::move(b1));

    const int64_t D = 64;
    w->ext_ctx = make_graph_ctx(32, 32);
    ggml_tensor * W1 = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);
    ggml_tensor * W2 = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);
    alloc_ext_weights(w.get(), w->bufts[0], 505);

    ggml_tensor * x = ggml_new_tensor_2d(w->ctx, GGML_TYPE_F32, D, 192);
    ggml_set_input(x);
    w->inputs.push_back(x);

    std::unordered_map<ggml_tensor *, int> assign;
    auto mark = [&](ggml_tensor * t, int b) { if (t) assign[t] = b; };
    mark(x, 0);

    std::vector<ggml_tensor *> shelf0, shelf1;
    ggml_tensor * cur = x;
    const int64_t spikes[12] = { 912, 1072, 1424, 1296, 1776, 1648, 1168, 1904, 1520, 2128, 1280, 1808 };
    const int64_t sh_r[12]   = { 336,  400,  272,  464,  320,  384,  528,  288,  416,  352,  480,  304 };
    for (int s = 0; s < 12; ++s) {
        int b = s % 2;
        ggml_tensor * pad = ggml_pad(w->ctx, cur, 0, (int) (spikes[s] - cur->ne[1]), 0, 0);
        ggml_tensor * m1 = ggml_mul_mat(w->ctx, W1, pad);
        ggml_tensor * sv = ggml_view_2d(w->ctx, m1, D, sh_r[s], m1->nb[1], 0);
        ggml_tensor * sk = ggml_cont(w->ctx, sv);
        ggml_tensor * m2 = ggml_mul_mat(w->ctx, W2, pad);
        ggml_tensor * m3 = ggml_add(w->ctx, m1, m2);
        ggml_tensor * m4 = ggml_silu(w->ctx, m3);
        ggml_tensor * nv = ggml_view_2d(w->ctx, m4, D, 192, m4->nb[1], 64 * m4->nb[1]);
        cur = ggml_cont(w->ctx, nv);
        for (auto * t : {pad, m1, sv, sk, m2, m3, m4, nv, cur}) mark(t, b);
        if (b == 0) shelf0.push_back(sk); else shelf1.push_back(sk);
    }
    const int ord[6] = { 0, 3, 1, 4, 2, 5 };
    for (int i = 0; i < 6; ++i) {
        ggml_tensor * c0 = ggml_concat(w->ctx, cur, shelf0[ord[i]], 1);
        ggml_tensor * p0 = ggml_pad(w->ctx, c0, 0, 1152 + (i % 3) * 448, 0, 0);
        ggml_tensor * r0 = ggml_mul_mat(w->ctx, W1, p0);
        ggml_tensor * v0 = ggml_view_2d(w->ctx, r0, D, 192, r0->nb[1], 0);
        ggml_tensor * k0 = ggml_cont(w->ctx, v0);
        for (auto * t : {c0, p0, r0, v0, k0}) mark(t, 0);

        ggml_tensor * c1 = ggml_concat(w->ctx, k0, shelf1[ord[i]], 1);
        ggml_tensor * p1 = ggml_pad(w->ctx, c1, 0, 1280 + ((i + 1) % 3) * 448, 0, 0);
        ggml_tensor * r1 = ggml_mul_mat(w->ctx, W2, p1);
        ggml_tensor * v1 = ggml_view_2d(w->ctx, r1, D, 192, r1->nb[1], 0);
        cur = ggml_cont(w->ctx, v1);
        for (auto * t : {c1, p1, r1, v1, cur}) mark(t, 1);
    }
    ggml_set_output(cur);
    w->outputs.push_back(cur);
    ggml_build_forward_expand(w->graph, cur);

    w->leaf_buf_ids.resize(w->graph->n_leafs, 0);
    for (int i = 0; i < w->graph->n_leafs; ++i) {
        auto it = assign.find(w->graph->leafs[i]);
        w->leaf_buf_ids[i] = (it != assign.end()) ? it->second : 0;
    }
    w->node_buf_ids.resize(w->graph->n_nodes, 0);
    for (int i = 0; i < w->graph->n_nodes; ++i) {
        auto it = assign.find(w->graph->nodes[i]);
        w->node_buf_ids[i] = (it != assign.end()) ? it->second : 0;
    }
    return w;
}

// Workload 6: max_buffer_size-Constrained Multi-Chunk Graph (1.5 MiB chunk cap)
static std::unique_ptr<Workload> build_chunked_max_buf_dag() {
    auto w = std::make_unique<Workload>();
    w->name = "chunked_max_buf_dag";
    w->ctx = make_graph_ctx(8192, 8192);
    w->graph = ggml_new_graph_custom(w->ctx, 8192, false);

    auto cb = make_host_buft("chunked_1536k", 64, 1536 * 1024);
    w->bufts.push_back(&cb->buft);
    w->custom_bufts.push_back(std::move(cb));

    const int64_t D = 64;
    w->ext_ctx = make_graph_ctx(32, 32);
    ggml_tensor * W1 = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);
    ggml_tensor * W2 = ggml_new_tensor_2d(w->ext_ctx, GGML_TYPE_F32, D, D);
    alloc_ext_weights(w.get(), ggml_backend_cpu_buffer_type(), 606);

    ggml_tensor * x = ggml_new_tensor_2d(w->ctx, GGML_TYPE_F32, D, 256);
    ggml_set_input(x);
    w->inputs = {x};

    const int64_t rows[14]  = { 1792, 2304, 2816, 2048, 3072, 2432, 3328, 2688, 3456, 2176, 3200, 2560, 2944, 3456 };
    const int64_t krows[14] = {  576,  704,  448,  768,  512,  640,  480,  736,  544,  672,  448,  704,  576,  512 };
    std::vector<ggml_tensor *> kept(14, nullptr);
    ggml_tensor * cur = x;
    for (int i = 0; i < 14; ++i) {
        if (i >= 4) {
            cur = ggml_add(w->ctx, cur, resize_rows(w->ctx, kept[i - 4], cur->ne[1]));
            kept[i - 4] = nullptr;
        }
        ggml_tensor * p = resize_rows(w->ctx, cur, rows[i]);
        ggml_tensor * a = ggml_mul_mat(w->ctx, W1, p);
        kept[i] = ggml_cont(w->ctx, ggml_view_2d(w->ctx, a, D, krows[i], a->nb[1], 0));
        ggml_tensor * b = ggml_mul_mat(w->ctx, W2, p);
        ggml_tensor * m = ggml_silu(w->ctx, ggml_add(w->ctx, a, b));
        cur = ggml_cont(w->ctx, ggml_view_2d(w->ctx, m, D, 256, m->nb[1], 128 * m->nb[1]));
    }
    ggml_tensor * acc = cur;
    const int tail[4] = { 10, 12, 11, 13 };
    for (int i = 0; i < 4; ++i) {
        ggml_tensor * cat = ggml_concat(w->ctx, acc, kept[tail[i]], 1);
        ggml_tensor * p = resize_rows(w->ctx, cat, 2304 + (i % 3) * 384);
        ggml_tensor * m = ggml_mul_mat(w->ctx, W1, p);
        acc = ggml_cont(w->ctx, ggml_view_2d(w->ctx, m, D, 256, m->nb[1], 0));
    }
    ggml_set_output(acc);
    w->outputs.push_back(acc);
    ggml_build_forward_expand(w->graph, acc);
    return w;
}

// Verify ggml_gallocr_new_child + ggml_gallocr_can_reuse shared pool semantics
static bool check_shared_pool_contract(std::string & err) {
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    ggml_gallocr_t parent = ggml_gallocr_new(buft);
    ggml_gallocr_t child  = ggml_gallocr_new_child(parent);

    ggml_context * c1 = make_graph_ctx(64, 64);
    ggml_cgraph * g1  = ggml_new_graph_custom(c1, 64, false);
    ggml_tensor * x1  = ggml_new_tensor_1d(c1, GGML_TYPE_F32, 4096);
    ggml_set_input(x1);
    ggml_tensor * y1  = ggml_scale(c1, x1, 2.0f);
    ggml_set_output(y1);
    ggml_build_forward_expand(g1, y1);

    if (!ggml_gallocr_alloc_graph(parent, g1)) { err = "parent alloc_graph failed"; return false; }
    size_t sz1 = ggml_gallocr_get_buffer_size(parent, 0);
    if (!ggml_gallocr_can_reuse(parent) || ggml_gallocr_can_reuse(child)) {
        err = "can_reuse state wrong after parent alloc";
        return false;
    }

    ggml_context * c2 = make_graph_ctx(64, 64);
    ggml_cgraph * g2  = ggml_new_graph_custom(c2, 64, false);
    ggml_tensor * x2  = ggml_new_tensor_1d(c2, GGML_TYPE_F32, 1024);
    ggml_set_input(x2);
    ggml_tensor * y2  = ggml_scale(c2, x2, 3.0f);
    ggml_set_output(y2);
    ggml_build_forward_expand(g2, y2);

    if (!ggml_gallocr_alloc_graph(child, g2)) { err = "child alloc_graph failed"; return false; }
    if (ggml_gallocr_get_buffer_size(child, 0) != sz1 || y2->buffer != y1->buffer) {
        err = "child did not share parent buffer";
        return false;
    }
    if (!ggml_gallocr_can_reuse(parent) || !ggml_gallocr_can_reuse(child)) {
        err = "can_reuse state wrong after small child alloc";
        return false;
    }

    // Grow via child -> invalidates parent reuse
    ggml_context * c3 = make_graph_ctx(64, 64);
    ggml_cgraph * g3  = ggml_new_graph_custom(c3, 64, false);
    ggml_tensor * x3  = ggml_new_tensor_1d(c3, GGML_TYPE_F32, 16384);
    ggml_set_input(x3);
    ggml_tensor * y3  = ggml_scale(c3, x3, 4.0f);
    ggml_set_output(y3);
    ggml_build_forward_expand(g3, y3);

    if (!ggml_gallocr_alloc_graph(child, g3)) { err = "child grow alloc_graph failed"; return false; }
    if (ggml_gallocr_can_reuse(parent) || !ggml_gallocr_can_reuse(child)) {
        err = "can_reuse state wrong after child growth";
        return false;
    }

    ggml_free(c3); ggml_free(c2); ggml_free(c1);
    ggml_gallocr_free(parent);
    ggml_gallocr_free(child);
    return true;
}

static bool write_outputs_binary(const std::string & path, const std::vector<ggml_tensor *> & outputs) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    uint32_t count = (uint32_t) outputs.size();
    out.write((const char *) &count, sizeof(count));
    for (ggml_tensor * t : outputs) {
        uint64_t nbytes = (uint64_t) ggml_nbytes(t);
        out.write((const char *) &nbytes, sizeof(nbytes));
        out.write((const char *) t->data, (std::streamsize) nbytes);
    }
    return (bool) out;
}

static bool compare_outputs_binary(const std::string & path, const std::vector<ggml_tensor *> & outputs, std::string & err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "missing reference output file: " + path; return false; }
    uint32_t count = 0;
    in.read((char *) &count, sizeof(count));
    if (!in || count != outputs.size()) { err = "output count mismatch"; return false; }
    for (size_t idx = 0; idx < outputs.size(); ++idx) {
        uint64_t ref_nbytes = 0;
        in.read((char *) &ref_nbytes, sizeof(ref_nbytes));
        uint64_t got_nbytes = (uint64_t) ggml_nbytes(outputs[idx]);
        if (!in || ref_nbytes != got_nbytes) {
            err = "output nbytes mismatch at index " + std::to_string(idx);
            return false;
        }
        std::vector<float> ref(ref_nbytes / sizeof(float));
        in.read((char *) ref.data(), (std::streamsize) ref_nbytes);
        if (!in) { err = "truncated reference output file"; return false; }
        const float * got = (const float *) outputs[idx]->data;
        const size_t n = ref.size();
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(got[i])) {
                err = "non-finite output value at tensor " + std::to_string(idx) + " elem " + std::to_string(i);
                return false;
            }
            float diff = std::fabs(got[i] - ref[i]);
            float tol  = 1e-5f + 1e-5f * std::fabs(ref[i]);
            if (diff > tol) {
                err = "numerical mismatch at tensor " + std::to_string(idx) + " elem " + std::to_string(i) +
                      " got=" + std::to_string(got[i]) + " ref=" + std::to_string(ref[i]);
                return false;
            }
        }
    }
    return true;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') { out += "\\n"; }
        else if (c == '\r') { out += "\\r"; }
        else { out.push_back(c); }
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string dump_ref_dir;
    std::string check_ref_dir;
    std::string out_json_path;
    std::string nonce;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dump-ref" && i + 1 < argc) dump_ref_dir = argv[++i];
        else if (arg == "--check-ref" && i + 1 < argc) check_ref_dir = argv[++i];
        else if (arg == "--out-json" && i + 1 < argc) out_json_path = argv[++i];
        else if (arg == "--nonce" && i + 1 < argc) nonce = argv[++i];
    }

    std::string pool_err;
    bool pool_ok = check_shared_pool_contract(pool_err);

    std::vector<std::unique_ptr<Workload>> suite;
    suite.push_back(build_unet_skip_pyramid());
    suite.push_back(build_multiscale_fpn_views());
    suite.push_back(build_moe_gqa_prefill());
    suite.push_back(build_fwd_bwd_training());
    suite.push_back(build_multi_buffer_hetero());
    suite.push_back(build_chunked_max_buf_dag());

    struct CaseResult {
        std::string name;
        size_t reserved_bytes = 0;
        size_t peak_liveness_bytes = 0;
        double median_reserve_ms = 0.0;
        bool ok = true;
        std::string error;
    };
    std::vector<CaseResult> results;
    bool all_ok = pool_ok;

    constexpr int TIMING_ROUNDS = 5;

    for (auto & w : suite) {
        CaseResult cr;
        cr.name = w->name;
        const int * nb = w->node_buf_ids.empty() ? nullptr : w->node_buf_ids.data();
        const int * lb = w->leaf_buf_ids.empty() ? nullptr : w->leaf_buf_ids.data();
        const int n_bufs = (int) w->bufts.size();

        cr.peak_liveness_bytes = compute_peak_liveness(w->graph, w->bufts.data(), n_bufs, nb, lb);

        // Warmup reserve + verify reserve_n_size consistency
        {
            ggml_gallocr_t ga_w = ggml_gallocr_new_n(w->bufts.data(), n_bufs);
            std::vector<size_t> pred_sizes(n_bufs, 0);
            ggml_gallocr_reserve_n_size(ga_w, w->graph, nb, lb, pred_sizes.data());
            size_t pred_total = 0;
            for (int b = 0; b < n_bufs; ++b) pred_total += pred_sizes[b];

            if (!ggml_gallocr_reserve_n(ga_w, w->graph, nb, lb)) {
                cr.ok = false; cr.error = "warmup ggml_gallocr_reserve_n failed";
            } else {
                size_t got_total = 0;
                for (int b = 0; b < n_bufs; ++b) got_total += ggml_gallocr_get_buffer_size(ga_w, b);
                if (got_total != pred_total) {
                    cr.ok = false;
                    cr.error = "reserve_n_size mismatch: pred=" + std::to_string(pred_total) +
                               " actual=" + std::to_string(got_total);
                }
            }
            ggml_gallocr_free(ga_w);
        }

        // 5 timed deterministic rounds
        std::vector<double> round_ms;
        round_ms.reserve(TIMING_ROUNDS);
        size_t first_bytes = 0;
        for (int r = 0; cr.ok && r < TIMING_ROUNDS; ++r) {
            ggml_gallocr_t ga = ggml_gallocr_new_n(w->bufts.data(), n_bufs);
            auto t0 = std::chrono::steady_clock::now();
            bool rok = ggml_gallocr_reserve_n(ga, w->graph, nb, lb);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            round_ms.push_back(ms);
            if (!rok) {
                cr.ok = false; cr.error = "ggml_gallocr_reserve_n failed on round " + std::to_string(r);
                ggml_gallocr_free(ga);
                break;
            }
            size_t tot = 0;
            for (int b = 0; b < n_bufs; ++b) tot += ggml_gallocr_get_buffer_size(ga, b);
            if (r == 0) {
                first_bytes = tot;
            } else if (tot != first_bytes) {
                cr.ok = false;
                cr.error = "non-deterministic reserve size: round0=" + std::to_string(first_bytes) +
                           " round" + std::to_string(r) + "=" + std::to_string(tot);
                ggml_gallocr_free(ga);
                break;
            }
            // On final round, allocate, verify compliance, execute CPU compute, and check/dump outputs
            if (r == TIMING_ROUNDS - 1) {
                if (!ggml_gallocr_alloc_graph(ga, w->graph)) {
                    cr.ok = false; cr.error = "ggml_gallocr_alloc_graph failed";
                } else {
                    std::string comp_err;
                    if (!verify_alloc_compliance(w->graph, w->custom_bufts, comp_err)) {
                        cr.ok = false; cr.error = "compliance failure: " + comp_err;
                    } else {
                        if (w->graph->grads != nullptr) {
                            ggml_graph_reset(w->graph);
                        }
                        for (size_t i = 0; i < w->inputs.size(); ++i) {
                            fill_tensor_det(w->inputs[i], (uint32_t) (100 + i));
                        }
                        ggml_backend_t cpu = ggml_backend_cpu_init();
                        ggml_backend_cpu_set_n_threads(cpu, 2);
                        enum ggml_status st = ggml_backend_graph_compute(cpu, w->graph);
                        ggml_backend_free(cpu);
                        if (st != GGML_STATUS_SUCCESS) {
                            cr.ok = false; cr.error = "ggml_backend_graph_compute failed";
                        } else if (!dump_ref_dir.empty()) {
                            std::string ref_path = dump_ref_dir + "/" + w->name + ".bin";
                            if (!write_outputs_binary(ref_path, w->outputs)) {
                                cr.ok = false; cr.error = "failed writing reference outputs";
                            }
                        } else if (!check_ref_dir.empty()) {
                            std::string ref_path = check_ref_dir + "/" + w->name + ".bin";
                            std::string num_err;
                            if (!compare_outputs_binary(ref_path, w->outputs, num_err)) {
                                cr.ok = false; cr.error = num_err;
                            }
                        }
                    }
                }
            }
            ggml_gallocr_free(ga);
        }

        if (!round_ms.empty()) {
            std::sort(round_ms.begin(), round_ms.end());
            cr.median_reserve_ms = round_ms[round_ms.size() / 2];
        }
        cr.reserved_bytes = first_bytes;
        if (!cr.ok) all_ok = false;
        results.push_back(std::move(cr));
    }

    // Serialize JSON result
    std::string json;
    json += "{\n";
    json += "  \"nonce\": \"" + json_escape(nonce) + "\",\n";
    json += "  \"shared_pool_ok\": " + std::string(pool_ok ? "true" : "false") + ",\n";
    json += "  \"shared_pool_error\": \"" + json_escape(pool_err) + "\",\n";
    json += "  \"all_ok\": " + std::string(all_ok ? "true" : "false") + ",\n";
    json += "  \"workloads\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto & cr = results[i];
        char buf[512];
        snprintf(buf, sizeof(buf),
                 "    {\"name\": \"%s\", \"reserved_bytes\": %zu, \"peak_liveness_bytes\": %zu, "
                 "\"median_reserve_ms\": %.4f, \"ok\": %s, \"error\": \"%s\"}%s\n",
                 json_escape(cr.name).c_str(),
                 cr.reserved_bytes,
                 cr.peak_liveness_bytes,
                 cr.median_reserve_ms,
                 cr.ok ? "true" : "false",
                 json_escape(cr.error).c_str(),
                 (i + 1 < results.size()) ? "," : "");
        json += buf;
    }
    json += "  ]\n";
    json += "}\n";

    if (!out_json_path.empty()) {
        std::ofstream jf(out_json_path);
        if (!jf) {
            fprintf(stderr, "failed to write %s\n", out_json_path.c_str());
            return 2;
        }
        jf << json;
        jf.close();
    } else {
        fputs(json.c_str(), stdout);
    }
    return all_ok ? 0 : 1;
}
