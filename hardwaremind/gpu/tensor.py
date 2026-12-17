"""Library workloads on PyTorch CUDA and ROCm backends."""

from ..workloads import MIB, Skip
from .timing import sample


def gpu(index):
    try:
        import torch
    except ImportError:
        raise Skip("Install GPU-enabled PyTorch")
    cuda = torch.cuda
    if not cuda.is_available() or index >= cuda.device_count():
        raise Skip("No matching CUDA or ROCm device")
    cuda.set_device(index)
    props = cuda.get_device_properties(index)
    if cuda.mem_get_info()[0] < 512 * MIB:
        raise Skip("Less than 512 MiB of free device memory")
    details = {
        "Device": str(props),
        "Index": index,
        "PyTorch": torch.__version__,
        "CUDA runtime": torch.version.cuda,
        "HIP runtime": torch.version.hip,
        "Build targets": ", ".join(cuda.get_arch_list()),
    }
    rates = {}
    failures = {}
    torch.manual_seed(42)

    def elapsed(launch, repeats):
        start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            launch()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    def gemm(dtype, layout, m, n, k, tf32):
        if not torch.version.hip:
            torch.backends.cuda.matmul.allow_tf32 = tf32

        def matrix(h, w):
            return torch.randn((h, w), device="cuda", dtype=dtype)

        a = matrix(m, k)
        b = matrix(k, n) if layout == "NN" else matrix(n, k).T
        out = torch.empty((m, n), device="cuda", dtype=dtype)
        rate = sample(
            lambda: torch.mm(a, b, out=out), elapsed, 2 * m * n * k, "GFLOP/s"
        )
        ref = (a[0].double() * b[:, 0].double()).sum()
        if (
            not torch.isfinite(out).all().item()
            or not torch.isclose(out[0, 0].double(), ref, atol=0.2, rtol=0.02).item()
        ):
            raise ValueError("Output check failed")
        rate["strides"] = [list(t.stride()) for t in (a, b, out)]
        return rate

    modes = [
        ("FP64", torch.float64),
        ("FP32", torch.float32),
        ("FP16", torch.float16),
        ("BF16", torch.bfloat16),
    ]
    if not torch.version.hip and props.major >= 8:
        modes.append(("TF32 allowed", torch.float32))
    for mode, dtype in modes:
        for layout, m, n, k in [
            ("NN", 2048, 2048, 2048),
            ("NT", 2048, 2048, 2048),
            ("NT", 16, 4096, 4096),
            ("NN", 1023, 1025, 1027),
        ]:
            key = f"GEMM / {mode} / {layout} / {m}x{n}x{k}"
            try:
                rates[key] = gemm(dtype, layout, m, n, k, mode.startswith("TF32"))
            except (RuntimeError, ValueError) as exc:
                failures[key] = str(exc)[:240]

    def vector(stride):
        n = 2**21
        x = torch.ones(n * stride, device="cuda", dtype=torch.float32)[::stride]
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        rate = sample(lambda: torch.add(x, x, out=y), elapsed, n * 4 * 2, "GB/s")
        if not (y == 2).all().item():
            raise ValueError("Vector output mismatch")
        return rate

    for stride in (1, 2, 4, 8):
        key = f"FP32 x+x / stride {stride} / unique payload"
        try:
            rates[key] = vector(stride)
        except (RuntimeError, ValueError) as exc:
            failures[key] = str(exc)[:240]

    def reorder(reverse):
        data = torch.randn((8, 64, 128, 128), device="cuda", dtype=torch.float16)
        channels_last = torch.empty_like(data, memory_format=torch.channels_last)
        if reverse:
            channels_last.copy_(data)
            src, dst = channels_last, torch.empty_like(data)
        else:
            src, dst = data, channels_last
        rate = sample(
            lambda: dst.copy_(src), elapsed, src.numel() * src.element_size(), "GB/s"
        )
        if not torch.equal(src, dst):
            raise ValueError("Layout conversion mismatch")
        rate["strides"] = [list(src.stride()), list(dst.stride())]
        return rate

    for reverse, key in enumerate(("FP16 NCHW to NHWC", "FP16 NHWC to NCHW")):
        try:
            rates[key] = reorder(reverse)
        except (RuntimeError, ValueError) as exc:
            failures[key] = str(exc)[:240]
    if not rates:
        raise RuntimeError(next(iter(failures.values())))
    details["Case failures"] = failures
    return (
        f"{props.name} / GPU {index} / event timing / {len(failures)} failed cases",
        rates,
        details,
    )
