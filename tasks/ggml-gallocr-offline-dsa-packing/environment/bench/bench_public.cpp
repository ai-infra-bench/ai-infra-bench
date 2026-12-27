// Small public sanity benchmark for local iteration (distinct from the hidden evaluation suite).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cstdio>
#include <vector>

static ggml_tensor * resize_rows(ggml_context * ctx, ggml_tensor * t, int64_t target) {
    if (t->ne[1] == target) return t;
    if (t->ne[1] < target) return ggml_pad(ctx, t, 0, (int) (target - t->ne[1]), 0, 0);
    return ggml_cont(ctx, ggml_view_2d(ctx, t, t->ne[0], target, t->nb[1], 0));
}

int main() {
    ggml_init_params ep{64 * ggml_tensor_overhead() + 4096, nullptr, true};
    ggml_context * ectx = ggml_init(ep);
    const int64_t D = 64;
    ggml_tensor * W = ggml_new_tensor_2d(ectx, GGML_TYPE_F32, D, D);
    ggml_backend_buffer_t ebuf = ggml_backend_alloc_ctx_tensors_from_buft(ectx, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_clear(ebuf, 0);

    ggml_init_params gp{1024 * ggml_tensor_overhead() + ggml_graph_overhead_custom(1024, false) + 65536, nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, false);

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 128);
    ggml_set_input(x);

    const int64_t widths[6] = { 768, 1152, 960, 1408, 1088, 1536 };
    const int64_t skips_r[6] = { 256, 384, 224, 416, 288, 352 };
    std::vector<ggml_tensor *> skips;
    ggml_tensor * cur = x;
    for (int i = 0; i < 6; ++i) {
        ggml_tensor * p = resize_rows(ctx, cur, widths[i]);
        ggml_tensor * a = ggml_mul_mat(ctx, W, p);
        skips.push_back(ggml_cont(ctx, ggml_view_2d(ctx, a, D, skips_r[i], a->nb[1], 0)));
        ggml_tensor * b = ggml_silu(ctx, a);
        cur = ggml_cont(ctx, ggml_view_2d(ctx, b, D, 128, b->nb[1], 64 * b->nb[1]));
    }
    const int ord[6] = { 0, 3, 1, 4, 2, 5 };
    for (int i = 0; i < 6; ++i) {
        ggml_tensor * c = ggml_concat(ctx, cur, skips[ord[i]], 1);
        ggml_tensor * p = resize_rows(ctx, c, 1024 + (i % 3) * 256);
        ggml_tensor * m = ggml_mul_mat(ctx, W, p);
        cur = ggml_cont(ctx, ggml_view_2d(ctx, m, D, 128, m->nb[1], 0));
    }
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    auto t0 = std::chrono::steady_clock::now();
    bool ok = ggml_gallocr_reserve(ga, gf);
    auto t1 = std::chrono::steady_clock::now();
    if (!ok) {
        fprintf(stderr, "reserve failed\n");
        return 1;
    }
    size_t sz = ggml_gallocr_get_buffer_size(ga, 0);
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("public_skip_dag: reserved=%zu bytes (%.3f ms)\n", sz, ms);

    ggml_gallocr_free(ga);
    ggml_free(ctx);
    ggml_backend_buffer_free(ebuf);
    ggml_free(ectx);
    return 0;
}
