"""Optional CUDA microkernels, independent from the framework suite."""

from pathlib import Path

from ..workloads import MIB, Skip
from .timing import sample


def kernels(index):
    try:
        import cupy as cp
        import numpy as np
    except ImportError:
        raise Skip("Install CuPy for CUDA microkernels")
    if cp.cuda.runtime.is_hip:
        raise Skip("NVRTC probes require CUDA")
    try:
        cp.cuda.Device(index).use()
        free, _ = cp.cuda.runtime.memGetInfo()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise Skip(str(exc))
    if free < 384 * MIB:
        raise Skip("Less than 384 MiB of free device memory")
    dev = cp.cuda.Device(index)
    blocks = dev.attributes["MultiProcessorCount"] * 16
    threads = blocks * 256
    out = cp.empty(threads, dtype=cp.float32)
    options = ("--std=c++14",)
    module = cp.RawModule(
        code=Path(__file__).with_name("probes.cu").read_text(),
        options=options,
        backend="nvrtc",
    )
    rates = {}
    details = {
        "Device": dev.pci_bus_id,
        "Compute capability": dev.compute_capability,
        "NVRTC": str(cp.cuda.nvrtc.getVersion()),
        "Flags": " ".join(options),
        "Blocks": blocks,
        "Threads per block": 256,
        "Kernel resources": {},
    }

    def elapsed(launch, repeats):
        start, end = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        for _ in range(repeats):
            launch()
        end.record()
        end.synchronize()
        return cp.cuda.get_elapsed_time(start, end)

    def probe(name, label, args, work, unit, expected):
        fn = module.get_function(name)
        details["Kernel resources"][name] = fn.attributes
        grid, block = (1, 1) if name == "chase" else (blocks, 256)
        rate = sample(lambda: fn((grid,), (block,), args), elapsed, work, unit)
        if not np.isclose(args[-1 if name == "chase" else 0][0].item(), expected):
            raise ValueError(f"Failed validation: {label}")
        rates[label] = rate

    probe(
        "arithmetic",
        "FP32 / four FMA chains",
        (out, np.float32(1), np.float32(1)),
        threads * 256 * 8,
        "GFLOP/s",
        1030,
    )
    probe(
        "exchange",
        "Warp shuffle XOR + add",
        (out,),
        threads * 128,
        "G exchanges/s",
        128,
    )
    if int(dev.compute_capability) >= 80:
        probe(
            "tensor",
            "MMA m16n8k16 / FP16 to FP32",
            (out, np.uint32(0x3C003C00)),
            threads // 32 * 128 * 2 * 16 * 8 * 16,
            "GFLOP/s",
            8192,
        )
    packed = cp.ones(threads * 4, dtype=cp.float32)
    probe(
        "packed",
        "float4 add / read + write",
        (cp.empty_like(packed), packed),
        threads * 32,
        "GB/s",
        2,
    )
    for stride in (1, 8):
        probe(
            "banks",
            f"Shared reads / stride {stride}",
            (out, np.int32(stride)),
            threads * 128 * 4,
            "GB/s",
            sum(range(128)),
        )
    rng = np.random.default_rng(42)
    result = cp.empty(1, dtype=cp.uint32)
    for kib in (16, 512, 8192, 65536):
        # Random single cycle, one node per 128-byte line.
        order = np.arange(0, kib * 256, 32, dtype=np.uint32)
        rng.shuffle(order)
        links = np.zeros(kib * 256, dtype=np.uint32)
        links[order] = np.roll(order, -1)
        steps = max(8192, len(order)) + 17
        expected = order[(int(np.argmin(order)) + steps) % len(order)]
        label = f"Dependent loads / {kib} KiB"
        probe(
            "chase",
            label,
            (np.int32(steps), cp.asarray(links), result),
            steps,
            "G loads/s",
            expected,
        )
        rate = rates[label]
        rate["unit"] = "ns/load"
        rate["samples"] = [round(t * 1e6 / steps, 3) for t in rate["ms_per_launch"]]
        rate["value"] = sorted(rate["samples"])[1]
    for mib in (1, 16, 128):
        src = cp.ones(mib * MIB // 4, dtype=cp.float32)
        dst = cp.empty_like(src)
        rates[f"Device copy / {mib} MiB"] = sample(
            lambda: cp.copyto(dst, src), elapsed, src.nbytes, "GB/s"
        )
        if not cp.all(dst == src).item():
            raise ValueError("Device copy failed")
    try:
        host = cp.cuda.alloc_pinned_memory(16 * MIB)
        array = np.frombuffer(host, dtype=np.uint8)
        array.fill(37)
        device = cp.empty(array.size, dtype=cp.uint8)
        stream = cp.cuda.get_current_stream()
        for direction, copy in [
            (
                "Host to device",
                lambda: device.data.copy_from_host_async(
                    array.ctypes.data, array.nbytes, stream
                ),
            ),
            (
                "Device to host",
                lambda: device.data.copy_to_host_async(
                    array.ctypes.data, array.nbytes, stream
                ),
            ),
        ]:
            rates[f"{direction} / pinned 16 MiB"] = sample(
                copy, elapsed, array.nbytes, "GB/s"
            )
            if direction == "Host to device":
                array.fill(0)
        if not np.all(array == 37):
            raise ValueError("Pinned transfer check failed")
    except (MemoryError, RuntimeError, ValueError) as exc:
        details["Pinned transfer failure"] = str(exc)
        for key in list(rates):
            if "pinned" in key:
                del rates[key]
    return f"CUDA {index} / NVRTC / device events", rates, details
