"""Optional Triton-compatible lowering of the RMS normalization stage."""

import hashlib

import triton
import triton.language as tl


@triton.jit
def _rms(x, y, N: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * N + cols
    values = tl.load(x + offset, mask=cols < N, other=0.0).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(values * values, axis=0) / N + 1.0e-5)
    tl.store(y + offset, values * inv, mask=cols < N)


artifacts = {}


def rms(x):
    import torch

    y = torch.empty_like(x)
    kernel = _rms[(x.shape[0],)](
        x, y, N=x.shape[1], BLOCK=triton.next_power_of_2(x.shape[1])
    )
    key = f"{x.dtype}/{x.shape[1]}"
    if key not in artifacts:
        artifacts[key] = {}
        try:
            for stage, code in kernel.asm.items():
                payload = code if isinstance(code, bytes) else str(code).encode()
                artifacts[key][stage] = hashlib.sha256(payload).hexdigest()
        except Exception as exc:
            artifacts[key]["unavailable"] = str(exc)[:160]
    return y
