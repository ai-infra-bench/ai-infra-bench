// iqrun: runs work on the llama.cpp / ggml build it is linked with; the parent process checks the results and keeps
// the time. Output on stdout, in frames: 1 byte kind, 4 bytes length (little endian), payload.
//   R  ready (no payload)   L  float32 logits rows   Y  float32 results   J  JSON text   E  error text (then exit 1)
// Commands on stdin, in the same framing.
// Modes:
//   make  <out file> <seed>                 random weights of every type in the task, quantized by this build, with
//                                           this build's float32 decoding of them (written by the original build only)
//   mm    <weights file> <threads>          per command X: one matrix multiplication (or MUL_MAT_ID), answer Y
//   model <model> <threads>                 per command P: a fresh prompt (all tokens in one batch), answer L with the
//                                           logits of its last 4 tokens; per command G: the tokens one at a time,
//                                           answer L with the logits of the last token
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

static void frame(char kind, const void * data, size_t n) {
    uint32_t len = (uint32_t) n;
    unsigned char h[5] = {(unsigned char) kind, (unsigned char) len, (unsigned char) (len >> 8), (unsigned char) (len >> 16), (unsigned char) (len >> 24)};
    if (fwrite(h, 1, 5, stdout) != 5 || (n && fwrite(data, 1, n, stdout) != n)) _Exit(3);
    fflush(stdout);
}
static void text(char kind, const std::string & s) { frame(kind, s.data(), s.size()); }
[[noreturn]] static void die(const std::string & m) { text('E', m); _Exit(1); }

static bool read_all(int fd, void * p, size_t n) {
    char * c = (char *) p;
    while (n) { ssize_t r = read(fd, c, n); if (r <= 0) return false; c += r; n -= (size_t) r; }
    return true;
}
// one command: kind and payload; false at the end of input
static bool command(char & kind, std::vector<char> & data) {
    unsigned char h[5];
    if (!read_all(0, h, 5)) return false;
    kind = (char) h[0];
    uint32_t n = h[1] | (h[2] << 8) | (h[3] << 16) | ((uint32_t) h[4] << 24);
    data.resize(n);
    if (n && !read_all(0, data.data(), n)) die("short command");
    return true;
}

// the weight types of the task
static const ggml_type TYPES[] = {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                                  GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS};
// shapes: K (row length), R (rows), E (experts; 1 = a plain matrix)
struct shape { int64_t k, r, e; };
static const shape SHAPES[] = {{2048, 256, 1}, {5632, 128, 1}, {1536, 24, 1}, {2048, 21, 1}, {2048, 64, 4}};

// weights file: "IQW1", int32 count, then per tensor: int32 type, int64 k, r, e, uint64 bytes, the bytes, k*r*e float32
struct weights { ggml_type type; int64_t k, r, e; std::vector<uint8_t> q; std::vector<float> f; };

static void make(const char * out, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.2f, 2.0f);
    FILE * f = fopen(out, "wb");
    if (!f) die("cannot write the weights file");
    int32_t count = 0;
    for (auto t : TYPES) { (void) t; count += (int32_t) (sizeof SHAPES / sizeof SHAPES[0]); }
    fwrite("IQW1", 1, 4, f);
    fwrite(&count, 4, 1, f);
    for (auto type : TYPES) {
        ggml_quantize_init(type);
        const auto * tt = ggml_get_type_traits(type);
        for (const auto & s : SHAPES) {
            const int64_t rows = s.r * s.e;
            std::vector<float> src((size_t) (s.k * rows)), imat((size_t) s.k), deq(src.size());
            for (auto & x : imat) x = ud(rng) * ud(rng);
            for (int64_t i = 0; i < rows; i++) {
                const float rs = 0.02f * ud(rng);
                for (int64_t j = 0; j < s.k; j++) src[(size_t) (i * s.k + j)] = rs * nd(rng) * (j % 97 == 0 ? 4.0f : 1.0f);
            }
            const size_t row_bytes = ggml_row_size(type, s.k);
            std::vector<uint8_t> q(row_bytes * (size_t) rows);
            ggml_quantize_chunk(type, src.data(), q.data(), 0, rows, s.k, imat.data());
            for (int64_t i = 0; i < rows; i++) tt->to_float(q.data() + i * row_bytes, deq.data() + i * s.k, s.k);
            int32_t ty = (int32_t) type;
            uint64_t nb = q.size();
            fwrite(&ty, 4, 1, f); fwrite(&s.k, 8, 1, f); fwrite(&s.r, 8, 1, f); fwrite(&s.e, 8, 1, f); fwrite(&nb, 8, 1, f);
            fwrite(q.data(), 1, q.size(), f);
            fwrite(deq.data(), 4, deq.size(), f);
        }
    }
    if (fclose(f) != 0) die("cannot write the weights file");
    text('J', "{\"tensors\": " + std::to_string(count) + "}");
}

static std::vector<weights> load_weights(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) die("cannot read the weights file");
    char magic[4]; int32_t count = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "IQW1", 4) || fread(&count, 4, 1, f) != 1) die("bad weights file");
    std::vector<weights> w((size_t) count);
    for (auto & x : w) {
        int32_t ty; uint64_t nb;
        if (fread(&ty, 4, 1, f) != 1 || fread(&x.k, 8, 1, f) != 1 || fread(&x.r, 8, 1, f) != 1 || fread(&x.e, 8, 1, f) != 1 || fread(&nb, 8, 1, f) != 1) die("bad weights file");
        x.type = (ggml_type) ty;
        x.q.resize(nb);
        if (fread(x.q.data(), 1, nb, f) != nb) die("bad weights file");
        if (fseek(f, (long) (4 * x.k * x.r * x.e), SEEK_CUR) != 0) die("bad weights file");
    }
    fclose(f);
    return w;
}

// a CPU buffer type for the weight: an extra buffer type of the CPU device that takes the operation (as llama.cpp
// places model weights), or the plain CPU buffer type
static ggml_backend_buffer_type_t weight_buft(ggml_backend_dev_t dev, ggml_tensor * op, bool extra) {
    if (extra) {
        auto * reg = ggml_backend_dev_backend_reg(dev);
        auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        if (get) {
            for (auto * b = get(dev); b && *b; b++) {
                ggml_backend_buffer_t probe = ggml_backend_buft_alloc_buffer(*b, 0);
                ggml_backend_buffer_t saved = op->src[0]->buffer;
                op->src[0]->buffer = probe;
                bool ok = ggml_backend_dev_supports_op(dev, op);
                op->src[0]->buffer = saved;
                ggml_backend_buffer_free(probe);
                if (ok) return *b;
            }
        }
    }
    return ggml_backend_cpu_buffer_type();
}

// X payload: int32 tensor index, int32 n (columns / tokens), int32 used (experts per token, 0 = plain matrix),
// int32 extra (1: try the extra buffer types), then used*n int32 expert ids, then k*n float32 activations
static void mm(const char * path, int threads) {
    auto w = load_weights(path);
    ggml_backend_t be = ggml_backend_cpu_init();
    if (!be) die("no CPU backend");
    ggml_backend_cpu_set_n_threads(be, threads);
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    frame('R', nullptr, 0);
    char kind; std::vector<char> d;
    while (command(kind, d)) {
        if (kind != 'X' || d.size() < 16) die("bad command");
        int32_t hdr[4]; memcpy(hdr, d.data(), 16);
        const int32_t idx = hdr[0], n = hdr[1], used = hdr[2], extra = hdr[3];
        if (idx < 0 || idx >= (int32_t) w.size() || n <= 0) die("bad command");
        const auto & x = w[(size_t) idx];
        const size_t nid = (size_t) (used > 0 ? used * n : 0);
        if (d.size() != 16 + 4 * nid + 4 * (size_t) (x.k * n)) die("bad command size");
        ggml_init_params ip = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = used > 0 ? ggml_new_tensor_3d(ctx, x.type, x.k, x.r, x.e) : ggml_new_tensor_2d(ctx, x.type, x.k, x.r * x.e);
        ggml_tensor * b = used > 0 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, x.k, 1, n) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, x.k, n);
        ggml_tensor * ids = used > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, n) : nullptr;
        ggml_tensor * y = used > 0 ? ggml_mul_mat_id(ctx, a, b, ids) : ggml_mul_mat(ctx, a, b);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, y);
        ggml_backend_buffer_type_t wb = weight_buft(dev, y, extra != 0);
        // the weight in its own buffer, the rest in a plain CPU buffer
        ggml_backend_buffer_t wbuf = ggml_backend_buft_alloc_buffer(wb, ggml_backend_buft_get_alloc_size(wb, a) + ggml_backend_buft_get_alignment(wb));
        if (!wbuf) die("cannot allocate the weight");
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_tallocr ta = ggml_tallocr_new(wbuf);
        if (ggml_tallocr_alloc(&ta, a) != GGML_STATUS_SUCCESS) die("cannot place the weight");
        ggml_backend_tensor_set(a, x.q.data(), 0, x.q.size());
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        if (!ggml_gallocr_alloc_graph(ga, g)) die("cannot allocate the graph");
        if (ids) ggml_backend_tensor_set(ids, d.data() + 16, 0, 4 * nid);
        ggml_backend_tensor_set(b, d.data() + 16 + 4 * nid, 0, 4 * (size_t) (x.k * n));
        if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) die("compute failed");
        std::vector<float> out((size_t) ggml_nelements(y));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * 4);
        frame('Y', out.data(), out.size() * 4);
        ggml_gallocr_free(ga);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
}

static void model(const char * path, int threads) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(path, mp);
    if (!m) die("cannot load the model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = threads; cp.n_seq_max = 1;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) die("cannot create the context");
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    frame('R', nullptr, 0);
    char kind; std::vector<char> d;
    std::vector<float> rows;
    while (command(kind, d)) {
        const int n = (int) (d.size() / 4);
        if ((kind != 'P' && kind != 'G') || n < 17 || n > 512 || d.size() % 4) die("bad command");
        const int32_t * t = (const int32_t *) d.data();
        for (int i = 0; i < n; i++) if (t[i] < 0 || t[i] >= nv) die("bad token");
        llama_memory_clear(llama_get_memory(c), true);
        const int first = kind == 'P' ? n : 1, keep = kind == 'P' ? 4 : 1;
        llama_batch b = llama_batch_init(first, 0, 1);
        b.n_tokens = first;
        for (int i = 0; i < first; i++) { b.token[i] = t[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i >= n - keep; }
        if (llama_decode(c, b)) die("llama_decode failed");
        llama_batch_free(b);
        for (int i = first; i < n; i++) {
            llama_batch s = llama_batch_init(1, 0, 1);
            s.n_tokens = 1; s.token[0] = t[i]; s.pos[0] = i; s.n_seq_id[0] = 1; s.seq_id[0][0] = 0; s.logits[0] = i == n - 1;
            if (llama_decode(c, s)) die("llama_decode failed");
            llama_batch_free(s);
        }
        rows.clear();
        for (int j = 0; j < keep; j++) {
            const float * l = llama_get_logits_ith(c, kind == 'P' ? n - keep + j : 0);
            if (!l) die("no logits");
            rows.insert(rows.end(), l, l + nv);
        }
        frame('L', rows.data(), rows.size() * 4);
    }
    llama_free(c);
    llama_model_free(m);
}

int main(int argc, char ** argv) {
    if (argc < 4) die("usage: iqrun make|mm|model <file> <seed|threads>");
    const std::string mode = argv[1];
    if (mode == "make") make(argv[2], (unsigned) strtoul(argv[3], nullptr, 10));
    else if (mode == "mm") mm(argv[2], atoi(argv[3]));
    else if (mode == "model") model(argv[2], atoi(argv[3]));
    else die("unknown mode");
    fflush(stdout);
    _Exit(0);
}
