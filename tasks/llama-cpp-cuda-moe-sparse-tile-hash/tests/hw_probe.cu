// Trusted GPU hardware roofline & drift probe for llama-cpp-cuda-moe-sparse-tile-hash.
// Compiled and executed as root with zero candidate code.
// Performs zero self-timing: parent measures wall-clock latency of BW and COMPUTE RPCs
// using time.perf_counter() over stdin/stdout pipes.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

__global__ void fma_probe_kernel(float * out, int n, int iters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float a = 1.0001f + (float)(idx & 255) * 1e-5f;
    float b = 0.9999f;
    float c = 0.5f;
    #pragma unroll 4
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, c);
        b = fmaf(b, 0.99999f, 1e-6f);
    }
    out[idx] = a + b;
}

static bool check_cuda(cudaError_t err, const char * msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "hw_probe CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
        return false;
    }
    return true;
}

int main() {
    int count = 0;
    if (!check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount") || count <= 0) {
        return 2;
    }
    if (!check_cuda(cudaSetDevice(0), "cudaSetDevice")) return 2;

    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties")) return 2;

    const size_t copy_bytes = 64ULL * 1024ULL * 1024ULL;
    const int bw_iters = 64;
    const int comp_n = 256 * 256;
    const int comp_inner_iters = 2048;
    const int comp_iters = 64;

    void * d_src = nullptr;
    void * d_dst = nullptr;
    float * d_comp = nullptr;
    if (!check_cuda(cudaMalloc(&d_src, copy_bytes), "malloc src")) return 3;
    if (!check_cuda(cudaMalloc(&d_dst, copy_bytes), "malloc dst")) return 3;
    if (!check_cuda(cudaMalloc(&d_comp, comp_n * sizeof(float)), "malloc comp")) return 3;
    if (!check_cuda(cudaMemset(d_src, 0x5a, copy_bytes), "memset src")) return 3;
    if (!check_cuda(cudaMemset(d_dst, 0x00, copy_bytes), "memset dst")) return 3;
    if (!check_cuda(cudaMemset(d_comp, 0x00, comp_n * sizeof(float)), "memset comp")) return 3;

    // Warmup GPU clocks solidly into P0 steady state before parent starts timing
    for (int i = 0; i < 400; ++i) {
        if (!check_cuda(cudaMemcpyAsync(d_dst, d_src, copy_bytes, cudaMemcpyDeviceToDevice, 0), "warmup bw")) return 4;
    }
    for (int i = 0; i < 80; ++i) {
        fma_probe_kernel<<<256, 256>>>(d_comp, comp_n, comp_inner_iters);
    }
    if (!check_cuda(cudaDeviceSynchronize(), "warmup sync")) return 4;

    printf(
        "{\"ok\":true,\"device\":\"%s\",\"major\":%d,\"minor\":%d,\"sm\":\"sm_%d%d\","
        "\"smpb\":%zu,\"copy_bytes\":%zu,\"bw_iters\":%d,\"compute_iters\":%d}\n",
        prop.name,
        prop.major,
        prop.minor,
        prop.major,
        prop.minor,
        (size_t)prop.sharedMemPerBlock,
        copy_bytes,
        bw_iters,
        comp_iters
    );
    fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "BW") {
            for (int i = 0; i < bw_iters; ++i) {
                if (!check_cuda(cudaMemcpyAsync(d_dst, d_src, copy_bytes, cudaMemcpyDeviceToDevice, 0), "bw")) return 5;
            }
            if (!check_cuda(cudaDeviceSynchronize(), "bw sync")) return 5;
            printf("{\"ok\":true}\n");
            fflush(stdout);
        } else if (line == "COMPUTE") {
            for (int i = 0; i < comp_iters; ++i) {
                fma_probe_kernel<<<256, 256>>>(d_comp, comp_n, comp_inner_iters);
            }
            if (!check_cuda(cudaDeviceSynchronize(), "compute sync")) return 6;
            printf("{\"ok\":true}\n");
            fflush(stdout);
        } else if (line == "QUIT") {
            printf("{\"ok\":true}\n");
            fflush(stdout);
            break;
        } else {
            printf("{\"ok\":false,\"error\":\"unknown_cmd\"}\n");
            fflush(stdout);
            break;
        }
    }

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_comp);
    return 0;
}
