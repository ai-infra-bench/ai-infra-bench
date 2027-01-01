#!/usr/bin/env python3
"""Trusted CUDA Driver API executor for root-validated PTX."""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import stat
import tempfile
from typing import Any


MAX_BUNDLE_BYTES = 16 * 1024 * 1024
MAX_EXECUTOR_INPUT_BYTES = 24 * 1024 * 1024
MAX_EXECUTOR_OUTPUT_BYTES = 8 * 1024 * 1024
CANDIDATE_PATH_MARKERS = ("/workspace/triton", "/tmp/triton-snap-", "/opt/candidate-triton")
DTYPES = {
    "i32": ("i", 4),
    "i8": ("b", 1),
    "i16": ("h", 2),
    "i64": ("q", 8),
    "f16": ("e", 2),
    "f32": ("f", 4),
}


def assert_clean_import_boundary(
    paths: list[str] | None = None,
    loaded_modules: set[str] | None = None,
) -> None:
    """Reject any path or imported module that can expose candidate Python."""
    paths = sys.path if paths is None else paths
    loaded_modules = set(sys.modules) if loaded_modules is None else loaded_modules
    candidate_paths = [path for path in paths if any(marker in path for marker in CANDIDATE_PATH_MARKERS)]
    candidate_modules = sorted(
        name for name in loaded_modules if name == "triton" or name.startswith("triton.")
    )
    if candidate_paths or candidate_modules:
        raise RuntimeError(
            f"candidate import boundary violated: paths={candidate_paths}, modules={candidate_modules}"
        )


def inspect_ptx_entry(ptx: str) -> tuple[str, int]:
    """Return the sole PTX entry name and its declared parameter count."""
    if not isinstance(ptx, str) or not ptx or len(ptx.encode("utf-8")) > MAX_BUNDLE_BYTES:
        raise ValueError("PTX is empty, malformed, or exceeds the bundle size limit")
    entries = list(re.finditer(r"(?m)(?:\.visible\s+)?\.entry\s+([\w$.-]+)\s*\(", ptx))
    if len(entries) != 1:
        raise ValueError(f"PTX must declare exactly one entry, found {len(entries)}")
    match = entries[0]
    opening = ptx.find("(", match.start())
    depth = 0
    closing = None
    for position in range(opening, len(ptx)):
        character = ptx[position]
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                closing = position
                break
    if closing is None:
        raise ValueError("PTX entry parameter list is unterminated")
    parameter_text = ptx[opening + 1 : closing]
    if not parameter_text.strip():
        return match[1], 0
    parameters = [item.strip() for item in parameter_text.split(",") if item.strip()]
    if any(".param" not in item for item in parameters):
        raise ValueError("PTX entry contains an unsupported parameter declaration")
    if any(not re.search(r"\.param\s+\.u64\s+\.ptr\s+\.global\b", item) for item in parameters):
        raise ValueError("PTX entry contains a non-global-pointer parameter")
    return match[1], len(parameters)


def validate_launch_ptx(launch: dict[str, Any]) -> tuple[str, int]:
    ptx = launch.get("ptx")
    entry_name, parameter_count = inspect_ptx_entry(ptx)
    expected_entry = launch.get("entry")
    if entry_name != expected_entry:
        raise ValueError(f"PTX entry mismatch: got {entry_name!r}, expected {expected_entry!r}")
    arguments = launch.get("arguments")
    if not isinstance(arguments, list) or parameter_count != len(arguments):
        raise ValueError(
            f"PTX parameter mismatch for {entry_name}: declared {parameter_count}, supplied "
            f"{len(arguments) if isinstance(arguments, list) else 'invalid'}"
        )
    for item in arguments:
        if not isinstance(item, dict) or item.get("dtype") not in DTYPES:
            raise ValueError(f"unsupported executor argument {item!r}")
        if not isinstance(item.get("values"), list) or not item["values"]:
            raise ValueError("executor arguments must contain a non-empty typed buffer")
    grid = launch.get("grid")
    block = launch.get("block")
    if not isinstance(grid, list) or len(grid) != 3 or any(type(value) is not int or value < 1 for value in grid):
        raise ValueError("invalid CUDA launch grid")
    if not isinstance(block, list) or len(block) != 3 or any(type(value) is not int or value < 1 for value in block):
        raise ValueError("invalid CUDA launch block")
    return entry_name, parameter_count


class CudaDriver:
    """Small, checked CUDA Driver API wrapper with deterministic cleanup."""

    def __init__(self) -> None:
        library_name = ctypes.util.find_library("cuda") or "libcuda.so.1"
        library_path = self._trusted_cuda_library(library_name)
        self.library = ctypes.CDLL(str(library_path))
        self._bind("cuInit", ctypes.c_int, ctypes.c_uint)
        self._bind("cuDeviceGet", ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int)
        self._bind("cuCtxCreate_v2", ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int)
        self._bind("cuCtxDestroy_v2", ctypes.c_int, ctypes.c_void_p)
        self._bind("cuCtxSynchronize", ctypes.c_int)
        self._bind("cuModuleLoadData", ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)
        self._bind("cuModuleUnload", ctypes.c_int, ctypes.c_void_p)
        self._bind("cuModuleGetFunction", ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p)
        self._bind("cuFuncSetAttribute", ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
        self._bind("cuMemAlloc_v2", ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
        self._bind("cuMemFree_v2", ctypes.c_int, ctypes.c_uint64)
        self._bind("cuMemcpyHtoD_v2", ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t)
        self._bind("cuMemcpyDtoH_v2", ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
        self._bind(
            "cuLaunchKernel",
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        )
        self._bind("cuGetErrorString", ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))
        self.context = ctypes.c_void_p()
        self._check(self.cuInit(0), "cuInit")
        device = ctypes.c_int()
        self._check(self.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")
        self._check(self.cuCtxCreate_v2(ctypes.byref(self.context), 0, device.value), "cuCtxCreate")

    @staticmethod
    def _trusted_cuda_library(library_name: str) -> Path:
        candidates = []
        if "/" in library_name:
            candidates.append(Path(library_name))
        else:
            for directory in ("/lib", "/lib64", "/usr/lib", "/usr/lib64"):
                candidates.extend(Path(directory).glob(f"**/{library_name}"))
        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=True)
                metadata = resolved.stat()
            except OSError:
                continue
            if stat.S_ISREG(metadata.st_mode) and metadata.st_uid == 0 and metadata.st_mode & 0o022 == 0:
                return resolved
        raise RuntimeError("no root-owned immutable CUDA driver library was found")

    def _bind(self, name: str, result: Any, *arguments: Any) -> None:
        function = getattr(self.library, name)
        function.restype = result
        function.argtypes = arguments
        setattr(self, name, function)

    def _check(self, result: int, operation: str) -> None:
        if result == 0:
            return
        error_text = ctypes.c_char_p()
        if self.cuGetErrorString(result, ctypes.byref(error_text)) == 0 and error_text.value:
            detail = error_text.value.decode("utf-8", errors="replace")
        else:
            detail = f"CUDA driver status {result}"
        raise RuntimeError(f"{operation} failed: {detail}")

    def execute(self, launch: dict[str, Any]) -> dict[str, list[int | float]]:
        entry_name, _ = validate_launch_ptx(launch)
        module_bytes = self._assemble_ptx(launch["ptx"], launch.get("arch", 90))
        module_buffer = ctypes.create_string_buffer(module_bytes)
        module = ctypes.c_void_p()
        function = ctypes.c_void_p()
        allocations: list[int] = []
        try:
            self._check(
                self.cuModuleLoadData(ctypes.byref(module), ctypes.cast(module_buffer, ctypes.c_void_p)),
                f"cuModuleLoadData({entry_name})",
            )
            self._check(
                self.cuModuleGetFunction(ctypes.byref(function), module, entry_name.encode("ascii")),
                f"cuModuleGetFunction({entry_name})",
            )
            shared = int(launch.get("shared_bytes", 0))
            if shared > 0:
                self._check(self.cuFuncSetAttribute(function, 8, shared), f"cuFuncSetAttribute({entry_name})")

            host_buffers = []
            device_pointers = []
            kernel_parameter_values = []
            for argument in launch["arguments"]:
                code, _ = DTYPES[argument["dtype"]]
                values = argument["values"]
                if argument.get("kind", "pointer") == "scalar":
                    kernel_parameter_values.append(ctypes.c_uint64(int(values[0]) & 0xFFFFFFFFFFFFFFFF))
                    continue
                encoded = struct.pack("<" + code * len(values), *values)
                host_buffer = ctypes.create_string_buffer(encoded, len(encoded))
                device_pointer = ctypes.c_uint64()
                self._check(self.cuMemAlloc_v2(ctypes.byref(device_pointer), len(encoded)), "cuMemAlloc")
                allocations.append(device_pointer.value)
                self._check(
                    self.cuMemcpyHtoD_v2(
                        device_pointer.value,
                        ctypes.cast(host_buffer, ctypes.c_void_p),
                        len(encoded),
                    ),
                    "cuMemcpyHtoD",
                )
                host_buffers.append(host_buffer)
                device_pointers.append(device_pointer.value)
                kernel_parameter_values.append(ctypes.c_uint64(device_pointer.value))

            parameter_array = (ctypes.c_void_p * len(kernel_parameter_values))(
                *(ctypes.cast(ctypes.byref(value), ctypes.c_void_p) for value in kernel_parameter_values)
            )
            grid_x, grid_y, grid_z = launch["grid"]
            block_x, block_y, block_z = launch["block"]
            self._check(
                self.cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    grid_z,
                    block_x,
                    block_y,
                    block_z,
                    int(launch.get("dynamic_shared_bytes", 0)),
                    ctypes.c_void_p(),
                    parameter_array,
                    None,
                ),
                f"cuLaunchKernel({entry_name})",
            )
            self._check(self.cuCtxSynchronize(), f"cuCtxSynchronize({entry_name})")

            results: dict[str, list[int | float]] = {}
            for capture in launch["captures"]:
                argument_index = capture["argument"]
                argument = launch["arguments"][argument_index]
                code, size = DTYPES[argument["dtype"]]
                indices = capture["indices"]
                if not isinstance(indices, list) or any(type(index) is not int or index < 0 or index >= len(argument["values"]) for index in indices):
                    raise ValueError("capture index is outside the output allocation")
                byte_count = len(argument["values"]) * size
                host_result = ctypes.create_string_buffer(byte_count)
                self._check(
                    self.cuMemcpyDtoH_v2(
                        ctypes.cast(host_result, ctypes.c_void_p),
                        device_pointers[argument_index],
                        byte_count,
                    ),
                    "cuMemcpyDtoH",
                )
                unpacked = struct.unpack("<" + code * len(argument["values"]), host_result.raw)
                results[capture["name"]] = [unpacked[index] for index in indices]
            return results
        finally:
            for allocation in reversed(allocations):
                self._check(self.cuMemFree_v2(allocation), "cuMemFree")
            if module.value:
                self._check(self.cuModuleUnload(module), "cuModuleUnload")

    def close(self) -> None:
        if self.context.value:
            self._check(self.cuCtxDestroy_v2(self.context), "cuCtxDestroy")
            self.context = ctypes.c_void_p()

    @staticmethod
    def _assemble_ptx(ptx: str, arch: int) -> bytes:
        candidates = []
        for root in ("/opt/triton-home", "/usr/local/cuda", "/usr/local/cuda/bin"):
            candidates.extend(Path(root).glob("**/ptxas"))
        ptxas = None
        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=True)
                metadata = resolved.stat()
            except OSError:
                continue
            if stat.S_ISREG(metadata.st_mode) and metadata.st_uid == 0 and metadata.st_mode & 0o022 == 0:
                ptxas = resolved
                break
        if ptxas is None:
            raise RuntimeError("no root-owned immutable ptxas was found")
        with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
            output = Path(directory) / "kernel.cubin"
            target = re.search(r"(?m)^\.target\s+(sm_\d+a?)\b", ptx)
            architecture = target[1] if target else f"sm_{int(arch)}"
            command = [str(ptxas), f"-arch={architecture}", "-o", str(output), "-"]
            process = subprocess.run(command, input=ptx.encode("utf-8"), capture_output=True, check=False, timeout=120)
            if process.returncode != 0:
                raise RuntimeError(f"ptxas failed: {process.stderr[-1200:].decode(errors='replace')}")
            return output.read_bytes()


def main() -> int:
    try:
        assert_clean_import_boundary()
        sys.path.insert(0, "/tests")
        from isolation import apply_landlock_readonly

        device_paths = [
            path
            for pattern in ("/dev/nvidia*", "/dev/nvidiactl", "/dev/nvidia-uvm*", "/dev/nvidia-caps/*", "/dev/dri/*")
            for path in glob.glob(pattern)
        ]
        device_paths.extend(path for path in ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random", "/dev/shm") if os.path.exists(path))
        apply_landlock_readonly(
            read_paths=["/tests", "/opt/venv", "/opt/triton-home", "/usr", "/lib", "/lib64", "/bin", "/etc", "/proc", "/sys", "/run"],
            write_paths=["/tmp", "/dev/shm", "/run/nvidia-persistenced", "/proc/self"],
            device_ioctl_paths=device_paths,
            require=True,
        )
        assert_clean_import_boundary()
        raw = sys.stdin.buffer.read(MAX_EXECUTOR_INPUT_BYTES + 1)
        if len(raw) > MAX_EXECUTOR_INPUT_BYTES:
            raise ValueError("trusted executor input exceeds the byte limit")
        payload = json.loads(raw)
        launches = payload.get("launches")
        if not isinstance(launches, list) or not launches:
            raise ValueError("trusted executor received no launches")
        if sum(len(str(launch.get("ptx", "")).encode("utf-8")) for launch in launches) > MAX_BUNDLE_BYTES:
            raise ValueError("launch PTX bundle exceeds the byte limit")
        driver = CudaDriver()
        try:
            results = {}
            for launch in launches:
                try:
                    results[launch["id"]] = driver.execute(launch)
                except Exception as exc:
                    raise RuntimeError(f"launch {launch.get('id')!r} failed: {exc}") from exc
        finally:
            driver.close()
        output = json.dumps({"results": results}, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(output) > MAX_EXECUTOR_OUTPUT_BYTES:
            raise ValueError("trusted executor output exceeds the byte limit")
        sys.stdout.buffer.write(output)
        sys.stdout.buffer.flush()
        return 0
    except Exception as exc:
        sys.stderr.write(f"trusted GPU executor failed: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
