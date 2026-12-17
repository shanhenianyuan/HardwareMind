"""Portable inference probe. Synchronize through the selected vendor runtime."""

import importlib
import os
from statistics import median
from time import perf_counter

from ..workloads import Skip

EXTENSIONS = {
    "npu": "torch_npu",
    "musa": "torch_musa",
    "mlu": "torch_mlu",
    "cuda": None,
}


def select(torch, index):
    requested = os.getenv("HARDWAREMIND_RUNTIME", "auto")
    if requested not in (*EXTENSIONS, "auto"):
        raise ValueError("Expected auto, npu, musa, mlu or cuda")
    errors = {}
    for name, extension in EXTENSIONS.items():
        if requested not in ("auto", name):
            continue
        try:
            if extension and not hasattr(torch, name):
                importlib.import_module(extension)
            runtime = getattr(torch, name)
            if not runtime.is_available() or index >= runtime.device_count():
                errors[name] = "Unavailable ordinal"
                continue
            runtime.set_device(index)
            return f"{name}:{index}", runtime, errors
        except (RuntimeError, ImportError, OSError, AttributeError, ValueError) as exc:
            errors[name] = str(exc)[:160]
    raise Skip(f"No selected accelerator: {errors}")


def validate(torch, actual, ref, device, dtype):
    if (
        actual.device != torch.device(device)
        or actual.dtype != dtype
        or actual.shape != ref.shape
    ):
        raise ValueError("Unexpected placement, shape or dtype")
    actual = actual.detach().cpu().double()
    tolerance = {"torch.float32": 0.002, "torch.float16": 0.01, "torch.bfloat16": 0.05}[
        str(dtype)
    ]
    torch.testing.assert_close(actual, ref, atol=tolerance, rtol=tolerance)
    return (actual - ref).abs().max().item()


def measure(torch, launch, sync, ref, device, dtype):
    sync()
    start = perf_counter()
    first = launch()
    sync()
    cold = (perf_counter() - start) * 1000
    error = validate(torch, first, ref, device, dtype)
    times, host = [], []
    for _ in range(3):
        sync()
        start = perf_counter()
        for _ in range(8):
            output = launch()
        submitted = perf_counter()
        sync()
        times.append((perf_counter() - start) * 1000 / 8)
        host.append((submitted - start) * 1000 / 8)
        error = max(error, validate(torch, output, ref, device, dtype))
    return dict(
        value=median(times),
        samples=times,
        unit="ms/step",
        host_ms=host,
        first_ms=cold,
        max_abs_error=error,
    )


def exercise(torch, device, sync, details, *, dsl=True):
    def norm(x):
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)

    def model(x, a, b, normalize):
        return torch.relu(normalize(x) @ a) @ b + x

    cases, failures, rates = {}, {}, {}
    details.update(cases=cases, failures=failures)

    def record(key, layer, launch, ref, dtype, baseline=None):
        try:
            rate = measure(torch, launch, sync, ref, device, dtype)
            if baseline in rates:
                rate["vs_eager"] = rates[baseline]["value"] / rate["value"]
            rates[key] = rate
            cases[key] = dict(layer=layer, validated=True)
        except Exception as exc:
            failures[key] = str(exc)[:300]

    if dsl and os.getenv("TRITON_INTERPRET") == "1":
        failures["Triton"] = "Interpreter mode excluded"
        dsl = False
    if dsl:
        try:
            from .dsl import rms
        except Exception as exc:
            failures["Triton import"] = str(exc)[:300]
            dsl = False
    generator = torch.Generator().manual_seed(17)
    for rows, width in ((1, 256), (128, 256), (31, 255)):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            tag = f"{rows}x{width} / {dtype}"
            try:

                def rand(m, n):
                    return (torch.randn(m, n, generator=generator) / m**0.5).to(dtype)

                host = [
                    rand(rows, width),
                    rand(width, 2 * width),
                    rand(2 * width, width),
                ]
                reference = [t.double() for t in host]
                ref = model(*reference, norm)
                x, a, b = [t.to(device) for t in host]

                def eager():
                    return model(x, a, b, norm)

                base = f"Residual MLP / {tag}"
                record(base, "General graph", eager, ref, dtype)
                record(
                    f"RMS / {tag}",
                    "General graph",
                    lambda: norm(x),
                    norm(reference[0]),
                    dtype,
                )
                if rows == 128:
                    # Compare the same logical weights with different physical strides.
                    transposed = a.T.contiguous().T
                    record(
                        f"Transposed weights / {tag}",
                        "General graph",
                        lambda: model(x, transposed, b, norm),
                        ref,
                        dtype,
                        base,
                    )
                    # Isolate the first projection and a reduction from the full step.
                    record(
                        f"Projection / {tag}",
                        "General graph",
                        lambda: x @ a,
                        reference[0] @ reference[1],
                        dtype,
                    )
                    record(
                        f"Reduction / {tag}",
                        "General graph",
                        lambda: x.sum(dim=-1),
                        reference[0].sum(dim=-1),
                        dtype,
                    )
                if dsl:
                    record(
                        f"Triton RMS / {tag}",
                        "Unified DSL",
                        lambda: rms(x),
                        norm(reference[0]),
                        dtype,
                        f"RMS / {tag}",
                    )

                    def mixed():
                        return model(x, a, b, rms)

                    record(
                        f"Triton RMS + eager MLP / {tag}",
                        "Unified DSL",
                        mixed,
                        ref,
                        dtype,
                        base,
                    )
                if device.startswith("npu:"):
                    import torch_npu

                    weight = torch.ones(width, device=device, dtype=dtype)
                    record(
                        f"Ascend RMS / {tag}",
                        "Vendor native",
                        lambda: torch_npu.npu_rms_norm(x, weight, epsilon=1e-5)[0],
                        norm(reference[0]),
                        dtype,
                        f"RMS / {tag}",
                    )
            except Exception as exc:
                failures[tag] = str(exc)[:300]
    if dsl:
        from .dsl import artifacts

        details["Triton artifacts"] = artifacts
    return rates


def graph(index):
    try:
        import torch
    except ImportError:
        raise Skip("Install the vendor's PyTorch distribution")
    device, runtime, errors = select(torch, index)
    name = (
        runtime.get_device_name(index)
        if hasattr(runtime, "get_device_name")
        else device
    )
    details = dict(
        device=f"{device} / {name}", torch=str(torch.__version__), discovery=errors
    )
    if hasattr(runtime, "get_device_properties"):
        try:
            details["properties"] = str(runtime.get_device_properties(index))
        except Exception as exc:
            details["properties_error"] = str(exc)
    with torch.no_grad():
        rates = exercise(torch, device, runtime.synchronize, details)
        memory_paths(torch, device, runtime.synchronize, details, rates)
    if not rates:
        raise RuntimeError(str(details["failures"])[:800])
    return (
        f"{details['device']} / residual MLP / {len(details['failures'])} failed cases",
        rates,
        details,
    )


def memory_paths(torch, device, sync, details, rates):
    """Compare payload rates at fixed sizes without assuming a cache hierarchy."""
    for kib in (64, 1024, 16384):
        for direction in ("device copy", "stride 4", "upload", "download"):
            key = f"{direction} / {kib} KiB"
            try:
                count = kib * 256
                stride = 4 if direction == "stride 4" else 1
                host = torch.arange(count * stride, dtype=torch.float32)
                src = host if direction == "upload" else host.to(device)[::stride]
                dst = torch.empty(
                    count,
                    device="cpu" if direction == "download" else device,
                    dtype=torch.float32,
                )

                def copy():
                    return dst.copy_(src)

                value = measure(
                    torch,
                    copy,
                    sync,
                    host[::stride].double(),
                    dst.device,
                    torch.float32,
                )
                if not torch.equal(dst.cpu(), host[::stride]):
                    raise ValueError("Payload mismatch")
                value["ms_per_launch"] = value["samples"]
                value["samples"] = [kib * 1024 / ms / 1e6 for ms in value["samples"]]
                value.update(value=median(value["samples"]), unit="GB/s")
                rates[key] = value
                details["cases"][key] = dict(layer="General graph", validated=True)
            except Exception as exc:
                details["failures"][key] = str(exc)[:300]
