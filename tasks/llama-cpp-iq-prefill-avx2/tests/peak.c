// peak: int8 multiply-accumulate rate of AVX2 on the CPUs this process may use (one thread per CPU of its affinity).
// Counts vpmaddubsw (32 u8 x s8 products per instruction) issued from 12 independent chains; prints GMAC/s.
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static long iters = 50000000L;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cpus[256];
static void *run(void *arg) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[(long) arg], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    __asm__ volatile("vpcmpeqb %%ymm14, %%ymm14, %%ymm14\n\tvpabsb %%ymm14, %%ymm15\n\t" ::: "xmm14", "xmm15");
    for (long i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmaddubsw %%ymm14, %%ymm15, %%ymm0\n\t" "vpmaddubsw %%ymm14, %%ymm15, %%ymm1\n\t"
            "vpmaddubsw %%ymm14, %%ymm15, %%ymm2\n\t" "vpmaddubsw %%ymm14, %%ymm15, %%ymm3\n\t"
            "vpmaddubsw %%ymm14, %%ymm15, %%ymm4\n\t" "vpmaddubsw %%ymm14, %%ymm15, %%ymm5\n\t"
            "vpmaddubsw %%ymm14, %%ymm15, %%ymm6\n\t" "vpmaddubsw %%ymm14, %%ymm15, %%ymm7\n\t"
            "vpmaddubsw %%ymm14, %%ymm15, %%ymm8\n\t" "vpmaddubsw %%ymm14, %%ymm15, %%ymm9\n\t"
            "vpmaddubsw %%ymm14, %%ymm15, %%ymm10\n\t" "vpmaddubsw %%ymm14, %%ymm15, %%ymm11\n\t"
            ::: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11");
    }
    return 0;
}
int main(void) {
    cpu_set_t s; sched_getaffinity(0, sizeof s, &s);
    int n = 0; for (int c = 0; c < 256; c++) if (CPU_ISSET(c, &s)) cpus[n++] = c;
    pthread_t t[256];
    double t0 = now();
    for (long i = 0; i < n; i++) pthread_create(&t[i], 0, run, (void *) i);
    for (int i = 0; i < n; i++) pthread_join(t[i], 0);
    double dt = now() - t0;
    printf("%.3f\n", (double) n * iters * 12 * 32 / dt / 1e9);
    return 0;
}
