"""Independent device-memory observations from the grading process."""
import select
import struct
import time

import pynvml
import torch


class DeviceMemory:
    """Watch the worker and new compute contexts on the single leased GPU.

    NVML may use host PIDs in a container. Identify the worker by context
    creation before importing the submission, not by assuming PID equality.
    The parent and any already started reference worker have live contexts
    throughout sampling. Count *all* other new contexts, including children
    that reparent or run in another PID namespace.
    """

    def __init__(self):
        torch.empty(1, device="cuda")
        pynvml.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        if not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        self.device = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        self.existing = set(self.read())

    def read(self):
        usage = {}
        for proc in pynvml.nvmlDeviceGetComputeRunningProcesses_v2(self.device):
            if type(proc.usedGpuMemory) is not int or not 0 <= proc.usedGpuMemory < 2**63:
                raise RuntimeError("unavailable NVML memory counter")
            usage[proc.pid] = proc.usedGpuMemory
        return usage

    def attach(self, process):
        if process.stdout.read(1) != b"I":
            raise RuntimeError("missing worker CUDA context")
        new = self.read().keys() - self.existing
        if len(new) != 1:
            raise RuntimeError("unable to isolate worker NVML PID")
        self.pid, = new
        self.process = process
        self.reply(b"ready\n")

    def reply(self, message):
        self.process.stdin.write(message)
        self.process.stdin.flush()

    def sample(self):
        usage = self.read()
        if self.pid not in usage:
            raise RuntimeError("worker CUDA context disappeared")
        children = sum(v for pid, v in usage.items()
                       if pid != self.pid and pid not in self.existing)
        return usage[self.pid], children

    def check(self, limit):
        """Bracket one warmed, untimed call. Keep its output live until ack."""
        p = self.process
        if p.stdout.read(1) != b"M":
            raise RuntimeError("missing memory observation")
        start, children = self.sample()
        peak = start
        deadline = time.monotonic() + 120
        self.reply(b"measure\n")
        while True:
            current, extra = self.sample()
            peak = max(peak, current)
            children = max(children, extra)
            if time.monotonic() > deadline:
                raise TimeoutError("GPU memory probe timed out")
            if select.select([p.stdout], [], [], 0.0005)[0]:
                break
        packet = p.stdout.read(16)
        if len(packet) != 16:
            raise RuntimeError("incomplete memory observation")
        requested, reservation_growth = struct.unpack("<QQ", packet)
        current, extra = self.sample()
        growth = max(peak, current) - start
        # NVML includes whole caching-allocator segments. Charge requested
        # bytes once and separately charge growth outside those segments.
        external = max(0, growth - reservation_growth) + max(children, extra)
        print(f"NVML growth={growth} external={external} requested={requested} limit={limit}")
        if requested + external > limit:
            raise ValueError("device memory budget exceeded")
        self.reply(b"resume\n")
