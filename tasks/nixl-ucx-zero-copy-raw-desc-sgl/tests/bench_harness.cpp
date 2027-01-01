// Trusted C++20 verification and benchmark worker host.
// Compiled WITHOUT linking libnixl.so; loads the root-compiled NIXL adapter via
// dlopen(..., RTLD_NOW | RTLD_LOCAL) so candidate libraries cannot interpose
// libc or syscall wrappers in the trusted worker scope.
// All pipe IPC, CPU affinity pinning, and seccomp-BPF thread/fork locking use
// direct x86_64 inline syscalls, and per-RPC nonces are delivered exclusively
// over inherited O_CLOEXEC pipes (never on argv).

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

#include <dlfcn.h>
#include <errno.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

#if defined(__x86_64__)
long raw_syscall6(long nr, long a1, long a2, long a3, long a4, long a5, long a6) noexcept {
    long ret;
    register long r10 __asm__("r10") = a4;
    register long r8 __asm__("r8") = a5;
    register long r9 __asm__("r9") = a6;
    __asm__ volatile("syscall"
                     : "=a"(ret)
                     : "a"(nr), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8), "r"(r9)
                     : "rcx", "r11", "memory");
    return ret;
}

ssize_t raw_read(int fd, void *buf, size_t count) noexcept {
    return static_cast<ssize_t>(
        raw_syscall6(SYS_read, fd, reinterpret_cast<long>(buf), static_cast<long>(count), 0, 0, 0));
}

ssize_t raw_write(int fd, const void *buf, size_t count) noexcept {
    return static_cast<ssize_t>(raw_syscall6(
        SYS_write, fd, reinterpret_cast<long>(buf), static_cast<long>(count), 0, 0, 0));
}

long raw_prctl(int opt, unsigned long a2, unsigned long a3, unsigned long a4, unsigned long a5)
    noexcept {
    return raw_syscall6(SYS_prctl, opt, static_cast<long>(a2), static_cast<long>(a3),
                        static_cast<long>(a4), static_cast<long>(a5), 0);
}

long raw_sched_setaffinity(pid_t pid, size_t cpusetsize, const void *mask) noexcept {
    return raw_syscall6(SYS_sched_setaffinity, pid, static_cast<long>(cpusetsize),
                        reinterpret_cast<long>(mask), 0, 0, 0);
}

[[noreturn]] void raw_exit_group(int code) noexcept {
    raw_syscall6(SYS_exit_group, code, 0, 0, 0, 0, 0);
    __builtin_unreachable();
}
#else
ssize_t raw_read(int fd, void *buf, size_t count) noexcept {
    ssize_t r = ::syscall(SYS_read, fd, buf, count);
    return r < 0 ? -errno : r;
}
ssize_t raw_write(int fd, const void *buf, size_t count) noexcept {
    ssize_t r = ::syscall(SYS_write, fd, buf, count);
    return r < 0 ? -errno : r;
}
long raw_prctl(int opt, unsigned long a2, unsigned long a3, unsigned long a4, unsigned long a5)
    noexcept {
    long r = ::syscall(SYS_prctl, opt, a2, a3, a4, a5);
    return r < 0 ? -errno : r;
}
long raw_sched_setaffinity(pid_t pid, size_t cpusetsize, const void *mask) noexcept {
    long r = ::syscall(SYS_sched_setaffinity, pid, cpusetsize, mask);
    return r < 0 ? -errno : r;
}
[[noreturn]] void raw_exit_group(int code) noexcept {
    ::syscall(SYS_exit_group, code);
    __builtin_unreachable();
}
#endif

bool write_all_raw(int fd, const std::string &data) noexcept {
    const char *p = data.data();
    size_t rem = data.size();
    while (rem > 0) {
        ssize_t n = raw_write(fd, p, rem);
        if (n < 0) {
            if (-n == EINTR) continue;
            return false;
        }
        p += n;
        rem -= static_cast<size_t>(n);
    }
    return true;
}

class RawLineReader {
public:
    explicit RawLineReader(int fd) : fd_(fd) {}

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
            ssize_t n = raw_read(fd_, tmp, sizeof(tmp));
            if (n < 0) {
                if (-n == EINTR) continue;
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
        } else if (c == '\r') {
            out += "\\r";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

uint64_t parse_hex_u64(const std::string &s) {
    return std::stoull(s, nullptr, 16);
}

int install_thread_clamp_seccomp() noexcept {
#if defined(__x86_64__)
    // Block clone, fork, vfork, clone3, and sched_setaffinity with EPERM across ALL threads
    // (TSYNC). Reject non-x86_64 arch (32-bit int 0x80) and x32 syscall bit (nr >= 0x40000000).
    struct sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),

        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000u, 6, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone, 5, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_fork, 4, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_vfork, 3, 0),
#ifdef SYS_clone3
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone3, 2, 0),
#else
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, 435, 2, 0),
#endif
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_sched_setaffinity, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
    };
    struct sock_fprog prog = {
        .len = static_cast<unsigned short>(sizeof(filter) / sizeof(filter[0])),
        .filter = filter,
    };
    long r0 = raw_prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    if (r0 < 0) return static_cast<int>(r0);
#if defined(SYS_seccomp) && defined(SECCOMP_SET_MODE_FILTER) && defined(SECCOMP_FILTER_FLAG_TSYNC)
    long r1 = raw_syscall6(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC,
                           reinterpret_cast<long>(&prog), 0, 0, 0);
    if (r1 != -ENOSYS) return static_cast<int>(r1);
#endif
    long r2 = raw_prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER,
                        reinterpret_cast<unsigned long>(&prog), 0, 0);
    return static_cast<int>(r2);
#else
    return 0;
#endif
}

using fn_run_correctness_t = int (*)(uint64_t, uint64_t, uint64_t, void *, size_t, uint64_t *,
                                     char *, size_t);
using fn_init_bench_t = int (*)(const char *, size_t, size_t, size_t, size_t, size_t, size_t, int,
                                int, uint64_t *, char *, size_t);
using fn_close_bench_t = int (*)(const char *, char *, size_t);
using fn_bench_prep_begin_t = int (*)(const char *, size_t, size_t, int, const char *, uint64_t,
                                      uint64_t *, char *, size_t);
using fn_bench_prep_post_all_t = int (*)(const char *, uint64_t, void *, size_t, uint64_t *,
                                         uint64_t *, uint64_t *, char *, size_t);
using fn_bench_e2e_t = int (*)(const char *, size_t, size_t, int, const char *, uint64_t, uint64_t,
                               void *, size_t, uint64_t *, uint64_t *, uint64_t *, char *, size_t);

struct AdapterApi {
    void *handle = nullptr;
    fn_run_correctness_t run_correctness = nullptr;
    fn_init_bench_t init_bench = nullptr;
    fn_close_bench_t close_bench = nullptr;
    fn_bench_prep_begin_t bench_prep_begin = nullptr;
    fn_bench_prep_post_all_t bench_prep_post_all = nullptr;
    fn_bench_e2e_t bench_e2e = nullptr;
};

template <typename Fn>
bool load_sym(void *h, const char *name, Fn &out) {
    void *p = dlsym(h, name);
    if (!p) return false;
    out = reinterpret_cast<Fn>(p);
    return true;
}

} // namespace

int main(int argc, char **argv) {
    int cmd_fd = -1;
    int obs_fd = -1;
    int shm_fd = -1;
    size_t shm_size = 0;
    int pin_cpu = -1;
    std::string adapter_path;

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string flag = argv[i];
        std::string val = argv[i + 1];
        if (flag == "--cmd-fd") {
            cmd_fd = std::stoi(val);
        } else if (flag == "--obs-fd") {
            obs_fd = std::stoi(val);
        } else if (flag == "--shm-fd") {
            shm_fd = std::stoi(val);
        } else if (flag == "--shm-size") {
            shm_size = std::stoull(val);
        } else if (flag == "--adapter") {
            adapter_path = val;
        } else if (flag == "--pin-cpu") {
            pin_cpu = std::stoi(val);
        }
    }
    if (cmd_fd < 0 || obs_fd < 0 || shm_fd < 0 || shm_size == 0 || adapter_path.empty()) {
        std::cerr << "Usage: nixl_bench_worker --cmd-fd <fd> --obs-fd <fd> --shm-fd <fd> "
                     "--shm-size <bytes> --adapter <so> [--pin-cpu <cpu>]\n";
        raw_exit_group(2);
    }

    if (pin_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(pin_cpu, &set);
        if (raw_sched_setaffinity(0, sizeof(set), &set) < 0) {
            std::cerr << "raw_sched_setaffinity failed\n";
            raw_exit_group(3);
        }
    }

    void *shm_base = mmap(nullptr, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (shm_base == MAP_FAILED) {
        std::cerr << "mmap shm_fd failed\n";
        raw_exit_group(4);
    }

    // Load root-compiled adapter + NIXL libraries into RTLD_LOCAL scope ONLY.
    AdapterApi api;
    api.handle = dlopen(adapter_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!api.handle) {
        const char *err = dlerror();
        std::cerr << "dlopen adapter failed: " << (err ? err : "unknown") << "\n";
        raw_exit_group(5);
    }
    if (!load_sym(api.handle, "adapter_run_correctness", api.run_correctness) ||
        !load_sym(api.handle, "adapter_init_bench", api.init_bench) ||
        !load_sym(api.handle, "adapter_close_bench", api.close_bench) ||
        !load_sym(api.handle, "adapter_bench_prep_begin", api.bench_prep_begin) ||
        !load_sym(api.handle, "adapter_bench_prep_post_all", api.bench_prep_post_all) ||
        !load_sym(api.handle, "adapter_bench_e2e", api.bench_e2e)) {
        std::cerr << "dlsym adapter failed\n";
        raw_exit_group(6);
    }

    RawLineReader reader(cmd_fd);
    std::string line;
    char err_buf[1024];

    while (reader.read_line(line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string rpc_nonce, op;
        iss >> rpc_nonce >> op;
        if (rpc_nonce.empty() || op.empty()) {
            raw_exit_group(7);
        }
        err_buf[0] = '\0';

        if (op == "PING") {
            std::string resp = "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":true,\"op\":\"PING\"}\n";
            if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
        } else if (op == "SHUTDOWN") {
            api.close_bench("1t", err_buf, sizeof(err_buf));
            api.close_bench("2t", err_buf, sizeof(err_buf));
            std::string resp =
                "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":true,\"op\":\"SHUTDOWN\"}\n";
            write_all_raw(obs_fd, resp);
            raw_exit_group(0);
        } else if (op == "LOCK_SECCOMP") {
            int rc = install_thread_clamp_seccomp();
            if (rc == 0) {
                std::string resp =
                    "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":true,\"op\":\"LOCK_SECCOMP\"}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            } else {
                std::string resp = "{\"nonce\":\"" + rpc_nonce +
                                   "\",\"ok\":false,\"fail_msg\":\"seccomp install failed rc=" +
                                   std::to_string(rc) + "\"}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            }
        } else if (op == "CORRECTNESS") {
            std::string s1, s2, salt_s;
            iss >> s1 >> s2 >> salt_s;
            uint64_t written = 0;
            int rc = api.run_correctness(parse_hex_u64(s1), parse_hex_u64(s2),
                                         parse_hex_u64(salt_s), shm_base, shm_size, &written,
                                         err_buf, sizeof(err_buf));
            if (rc == 0) {
                std::string resp = "{\"nonce\":\"" + rpc_nonce +
                                   "\",\"ok\":true,\"shm_bytes\":" + std::to_string(written) +
                                   "}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            } else {
                std::string resp = "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(err_buf) + "\"}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            }
        } else if (op == "INIT_BENCH") {
            std::string mode;
            size_t num_slabs = 8, runs_per_slab = 16, blocks_per_run = 32, blk_bytes = 64,
                   split_bs = 128, num_threads = 0;
            int use_prog_thread = 0;
            int self_loopback = 0;
            iss >> mode >> num_slabs >> runs_per_slab >> blocks_per_run >> blk_bytes >> split_bs >>
                num_threads >> use_prog_thread >> self_loopback;
            uint64_t total_blocks = 0;
            int rc = api.init_bench(mode.c_str(), num_slabs, runs_per_slab, blocks_per_run,
                                    blk_bytes, split_bs, num_threads, use_prog_thread,
                                    self_loopback, &total_blocks, err_buf, sizeof(err_buf));
            if (rc == 0) {
                std::string resp = "{\"nonce\":\"" + rpc_nonce +
                                   "\",\"ok\":true,\"total_blocks\":" +
                                   std::to_string(total_blocks) + "}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            } else {
                std::string resp = "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(err_buf) + "\"}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            }
        } else if (op == "CLOSE_BENCH") {
            std::string mode;
            iss >> mode;
            int rc = api.close_bench(mode.c_str(), err_buf, sizeof(err_buf));
            if (rc == 0) {
                std::string resp =
                    "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":true,\"op\":\"CLOSE_BENCH\"}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            } else {
                std::string resp = "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(err_buf) + "\"}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            }
        } else if (op == "BENCH_PREP_BEGIN") {
            std::string mode, pattern, seed_s;
            size_t num_blocks = 0, batch_size = 0;
            int skip_merge = 1;
            iss >> mode >> num_blocks >> batch_size >> skip_merge >> pattern >> seed_s;
            uint64_t prepared = 0;
            int rc = api.bench_prep_begin(mode.c_str(), num_blocks, batch_size, skip_merge,
                                          pattern.c_str(), parse_hex_u64(seed_s), &prepared,
                                          err_buf, sizeof(err_buf));
            if (rc == 0) {
                std::string resp = "{\"nonce\":\"" + rpc_nonce +
                                   "\",\"ok\":true,\"prepared\":" + std::to_string(prepared) +
                                   "}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            } else {
                std::string resp = "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(err_buf) + "\"}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            }
        } else if (op == "BENCH_PREP_POST_ALL") {
            std::string mode, salt_s;
            iss >> mode >> salt_s;
            uint64_t written = 0, total_bytes = 0, total_descs = 0;
            int rc = api.bench_prep_post_all(mode.c_str(), parse_hex_u64(salt_s), shm_base,
                                             shm_size, &written, &total_bytes, &total_descs,
                                             err_buf, sizeof(err_buf));
            if (rc == 0) {
                std::ostringstream oss;
                oss << "{\"nonce\":\"" << rpc_nonce << "\",\"ok\":true,\"shm_bytes\":" << written
                    << ",\"total_bytes\":" << total_bytes << ",\"total_descs\":" << total_descs
                    << "}\n";
                if (!write_all_raw(obs_fd, oss.str())) raw_exit_group(1);
            } else {
                std::string resp = "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(err_buf) + "\"}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            }
        } else if (op == "BENCH_E2E") {
            std::string mode, pattern, seed_s, salt_s;
            size_t num_blocks = 0, iters = 0;
            int skip_merge = 1;
            iss >> mode >> num_blocks >> iters >> skip_merge >> pattern >> seed_s >> salt_s;
            uint64_t written = 0, total_bytes = 0, total_descs = 0;
            int rc = api.bench_e2e(mode.c_str(), num_blocks, iters, skip_merge, pattern.c_str(),
                                   parse_hex_u64(seed_s), parse_hex_u64(salt_s), shm_base,
                                   shm_size, &written, &total_bytes, &total_descs, err_buf,
                                   sizeof(err_buf));
            if (rc == 0) {
                std::ostringstream oss;
                oss << "{\"nonce\":\"" << rpc_nonce << "\",\"ok\":true,\"shm_bytes\":" << written
                    << ",\"total_bytes\":" << total_bytes << ",\"total_descs\":" << total_descs
                    << "}\n";
                if (!write_all_raw(obs_fd, oss.str())) raw_exit_group(1);
            } else {
                std::string resp = "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":false,\"fail_msg\":\"" +
                                   json_escape(err_buf) + "\"}\n";
                if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
            }
        } else {
            std::string resp =
                "{\"nonce\":\"" + rpc_nonce + "\",\"ok\":false,\"fail_msg\":\"unknown op\"}\n";
            if (!write_all_raw(obs_fd, resp)) raw_exit_group(1);
        }
    }
    raw_exit_group(0);
}
