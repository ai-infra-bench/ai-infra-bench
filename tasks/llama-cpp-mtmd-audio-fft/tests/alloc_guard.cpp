#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

extern "C" {

static thread_local int      g_enabled    = 0;
static thread_local uint64_t g_count      = 0;
static thread_local uint64_t g_bytes      = 0;
static thread_local uint64_t g_max_single = 0;

void fft_alloc_guard_reset(void) {
    g_count      = 0;
    g_bytes      = 0;
    g_max_single = 0;
}

void fft_alloc_guard_enable(int enabled) {
    g_enabled = enabled;
}

uint64_t fft_alloc_guard_count(void) {
    return g_count;
}

uint64_t fft_alloc_guard_bytes(void) {
    return g_bytes;
}

uint64_t fft_alloc_guard_max_single(void) {
    return g_max_single;
}

static inline void record_alloc(size_t sz) {
    if (g_enabled) {
        g_count += 1;
        g_bytes += (uint64_t) sz;
        if ((uint64_t) sz > g_max_single) {
            g_max_single = (uint64_t) sz;
        }
    }
}

void * __real_malloc(size_t size);
void * __real_calloc(size_t nmemb, size_t size);
void * __real_realloc(void * ptr, size_t size);
int    __real_posix_memalign(void ** memptr, size_t alignment, size_t size);
void * __real_aligned_alloc(size_t alignment, size_t size);
void * __real_mmap(void * addr, size_t length, int prot, int flags, int fd, long offset);

void * __wrap_malloc(size_t size) {
    record_alloc(size);
    return __real_malloc(size);
}

void * __wrap_calloc(size_t nmemb, size_t size) {
    record_alloc(nmemb * size);
    return __real_calloc(nmemb, size);
}

void * __wrap_realloc(void * ptr, size_t size) {
    record_alloc(size);
    return __real_realloc(ptr, size);
}

int __wrap_posix_memalign(void ** memptr, size_t alignment, size_t size) {
    record_alloc(size);
    return __real_posix_memalign(memptr, alignment, size);
}

void * __wrap_aligned_alloc(size_t alignment, size_t size) {
    record_alloc(size);
    return __real_aligned_alloc(alignment, size);
}

void * __wrap_mmap(void * addr, size_t length, int prot, int flags, int fd, long offset) {
    record_alloc(length);
    return __real_mmap(addr, length, prot, flags, fd, offset);
}

} // extern "C"

// Replaceable global C++ allocation operators so std::vector / operator new calls
// (even through shared libstdc++.so) are always counted deterministically.
void * operator new(std::size_t size) {
    record_alloc(size);
    void * p = __real_malloc(size ? size : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void * operator new[](std::size_t size) {
    record_alloc(size);
    void * p = __real_malloc(size ? size : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void * operator new(std::size_t size, const std::nothrow_t &) noexcept {
    record_alloc(size);
    return __real_malloc(size ? size : 1);
}

void * operator new[](std::size_t size, const std::nothrow_t &) noexcept {
    record_alloc(size);
    return __real_malloc(size ? size : 1);
}

void * operator new(std::size_t size, std::align_val_t al) {
    record_alloc(size);
    void * p = nullptr;
    if (__real_posix_memalign(&p, (std::size_t) al, size ? size : 1) != 0 || !p) {
        throw std::bad_alloc();
    }
    return p;
}

void * operator new[](std::size_t size, std::align_val_t al) {
    record_alloc(size);
    void * p = nullptr;
    if (__real_posix_memalign(&p, (std::size_t) al, size ? size : 1) != 0 || !p) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, std::size_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t) noexcept { std::free(p); }
void operator delete(void * p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void * p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void * p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t, std::align_val_t) noexcept { std::free(p); }
