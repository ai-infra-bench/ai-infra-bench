"""A seccomp filter for policy workers: deny the system calls that would let one worker reach another.

Workers of different traces run at the same time as the same unprivileged user. Files are out of reach (an empty
chroot and Landlock); this filter also denies System V and POSIX IPC, sockets, signals to other processes, ptrace and
cross-process memory access, keyrings, and calls that change or read other processes' scheduling or limits, and new
processes: fork and vfork fail, and clone only makes threads (CLONE_THREAD), so nothing a worker starts outlives it
or escapes its CPU time. clone3 fails with ENOSYS, so the C library falls back to clone for threads.
Denied calls fail with EPERM. x86_64 only; any other ABI (x32, i386) is denied as a whole.
"""

from __future__ import annotations

import ctypes
import errno
import struct

AUDIT_ARCH_X86_64 = 0xC000003E
X32_BIT = 0x40000000
RET_ALLOW = 0x7FFF0000
RET_ERRNO = 0x00050000
RET_KILL_PROCESS = 0x80000000
CLONE_THREAD = 0x00010000
NR_CLONE, NR_CLONE3 = 56, 435
PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

DENY = {
    # System V IPC
    "shmget": 29, "shmat": 30, "shmctl": 31, "semget": 64, "semop": 65, "semctl": 66, "shmdt": 67,
    "msgget": 68, "msgsnd": 69, "msgrcv": 70, "msgctl": 71, "semtimedop": 220,
    # POSIX message queues
    "mq_open": 240, "mq_unlink": 241, "mq_timedsend": 242, "mq_timedreceive": 243, "mq_notify": 244, "mq_getsetattr": 245,
    # sockets
    "socket": 41, "connect": 42, "accept": 43, "bind": 49, "listen": 50, "socketpair": 53, "accept4": 288,
    # signals and process handles
    "kill": 62, "tkill": 200, "tgkill": 234, "rt_sigqueueinfo": 129, "rt_tgsigqueueinfo": 297,
    "pidfd_send_signal": 424, "pidfd_open": 434, "pidfd_getfd": 438,
    # other processes' memory
    "ptrace": 101, "process_vm_readv": 310, "process_vm_writev": 311, "kcmp": 312,
    # other processes' scheduling, priority and limits
    "getpriority": 140, "setpriority": 141, "sched_setparam": 142, "sched_setscheduler": 144,
    "sched_setaffinity": 203, "ioprio_set": 251, "prlimit64": 302, "sched_setattr": 314,
    # new processes (clone is handled separately: threads only; clone3 fails with ENOSYS)
    "fork": 57, "vfork": 58,
    # kernel keyrings, namespaces and other escape hatches
    "add_key": 248, "request_key": 249, "keyctl": 250, "unshare": 272, "setns": 308, "userfaultfd": 323,
    "bpf": 321, "perf_event_open": 298, "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427,
}


def _insn(code: int, jt: int, jf: int, k: int) -> bytes:
    return struct.pack("=HBBI", code, jt, jf, k)


def program() -> bytes:
    LD_W_ABS, JEQ_K, JGE_K, JSET_K, RET_K = 0x20, 0x15, 0x35, 0x45, 0x06
    out = [
        _insn(LD_W_ABS, 0, 0, 4),                       # arch
        _insn(JEQ_K, 1, 0, AUDIT_ARCH_X86_64),
        _insn(RET_K, 0, 0, RET_KILL_PROCESS),
        _insn(LD_W_ABS, 0, 0, 0),                       # syscall number
        _insn(JGE_K, 0, 1, X32_BIT),
        _insn(RET_K, 0, 0, RET_ERRNO | errno.EPERM),
        _insn(JEQ_K, 0, 1, NR_CLONE3),
        _insn(RET_K, 0, 0, RET_ERRNO | errno.ENOSYS),
        _insn(JEQ_K, 0, 4, NR_CLONE),                   # clone: allowed only with CLONE_THREAD in its flags
        _insn(LD_W_ABS, 0, 0, 16),                      # low 32 bits of args[0], the flags
        _insn(JSET_K, 0, 1, CLONE_THREAD),
        _insn(RET_K, 0, 0, RET_ALLOW),
        _insn(RET_K, 0, 0, RET_ERRNO | errno.EPERM),
    ]
    for nr in sorted(set(DENY.values())):
        out.append(_insn(JEQ_K, 0, 1, nr))
        out.append(_insn(RET_K, 0, 0, RET_ERRNO | errno.EPERM))
    out.append(_insn(RET_K, 0, 0, RET_ALLOW))
    return b"".join(out)


_PROG = program()
_BUF = ctypes.create_string_buffer(_PROG, len(_PROG))


class _FProg(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


_FPROG = _FProg(len(_PROG) // 8, ctypes.cast(_BUF, ctypes.c_void_p))
_LIBC = ctypes.CDLL(None, use_errno=True)


def install() -> None:
    """Install the filter in the calling process (a preexec_fn, after the switch to the unprivileged user)."""
    for args in ((PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), (PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(_FPROG), 0, 0)):
        if _LIBC.prctl(*(ctypes.c_ulong(a) for a in args)) != 0:
            e = ctypes.get_errno()
            raise OSError(e, f"prctl {args[0]}: {errno.errorcode.get(e, e)}")
