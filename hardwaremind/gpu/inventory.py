"""CUDA driver attributes (CUdevice_attribute IDs), independent of PyTorch."""

import ctypes as ct
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version

ATTRIBUTES = {
    "Execution": {
        "SM count": 16,
        "Warp width": 10,
        "Max threads per SM": 39,
        "Max threads per block": 1,
        "Max blocks per SM": 106,
        "Core clock (kHz)": 13,
        "FP32 to FP64 throughput ratio": 87,
        "Concurrent kernels": 31,
        "Async engines": 40,
    },
    "Registers and shared memory": {
        "Registers per thread block": 12,
        "Registers per SM": 82,
        "Shared bytes per SM": 81,
        "Shared bytes per block": 8,
        "Opt-in shared bytes per block": 97,
    },
    "Cache and global memory": {
        "Global L1 supported": 79,
        "Local L1 supported": 80,
        "L2 bytes": 38,
        "Constant bytes": 9,
        "Memory bus bits": 37,
        "Memory clock (kHz)": 36,
        "ECC enabled": 32,
        "Unified addressing": 41,
        "Managed memory": 83,
        "Concurrent managed access": 89,
    },
}


def cuda_devices():
    driver = ct.CDLL("libcuda.so.1")

    def check(code):
        if code:
            raise RuntimeError(f"CUDA driver status {code}")

    check(driver.cuInit(0))
    count = ct.c_int()
    check(driver.cuDeviceGetCount(ct.byref(count)))
    devices = []
    for index in range(count.value):
        dev = ct.c_int()
        check(driver.cuDeviceGet(ct.byref(dev), index))

        def attr(key):
            value = ct.c_int()
            if not driver.cuDeviceGetAttribute(ct.byref(value), key, dev):
                return value.value

        bus = ct.create_string_buffer(32)
        name = ct.create_string_buffer(256)
        check(driver.cuDeviceGetPCIBusId(bus, len(bus), dev))
        check(driver.cuDeviceGetName(name, len(name), dev))
        groups = {
            group: {k: attr(v) for k, v in fields.items()}
            for group, fields in ATTRIBUTES.items()
        }
        devices.append(
            dict(
                index=index,
                bus=bus.value.decode().lower(),
                model=name.value.decode(errors="replace"),
                capability=f"{attr(75)}.{attr(76)}",
                groups=groups,
            )
        )
    return devices


def inspect_gpu():
    stack = {}
    for package in (
        "torch",
        "triton",
        "cupy",
        "cupy-cuda12x",
        "cupy-cuda13x",
        "nvidia-cuda-nvrtc-cu12",
        "nvidia-cublas-cu12",
    ):
        try:
            stack[package] = version(package)
        except PackageNotFoundError:
            pass
    for binary in ("nvcc", "ptxas", "hipcc", "clang"):
        if shutil.which(binary):
            try:
                text = subprocess.check_output(
                    [binary, "--version"],
                    text=True,
                    stderr=subprocess.STDOUT,
                    timeout=2,
                )
                stack[binary] = next(
                    (line for line in text.splitlines() if "release" in line),
                    text.splitlines()[0],
                )[:180]
            except (OSError, IndexError, subprocess.SubprocessError):
                stack[binary] = "Version query failed"
    try:
        return dict(toolchain=stack, devices=cuda_devices())
    except (OSError, RuntimeError, AttributeError) as exc:
        return dict(toolchain=stack, devices=[], driver_error=str(exc))
