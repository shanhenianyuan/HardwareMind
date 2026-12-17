import json
import os
import subprocess
import sys
from time import perf_counter as clock

from .gpu.micro import kernels
from .gpu.tensor import gpu
from .workloads import MIB, cpu, disk, memory, network

WORK = {
    "CPU": cpu,
    "GPU": gpu,
    "GPU kernels": kernels,
    "Memory": memory,
    "Storage": disk,
    "Network": network,
}


def run(report, paths, peer, gpu_index, *, gpu_only=False):
    info = report["compute"]
    threads = max(1, min(16, int(info["cpu"])))
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[key] = str(threads)
    jobs = [
        ("CPU", threads),
        ("GPU", gpu_index),
        ("GPU kernels", gpu_index),
        ("Memory", None),
    ]
    jobs.extend(("Storage", str(path)) for path in paths)
    jobs.append(("Network", peer))
    if gpu_only:
        jobs = [job for job in jobs if job[0].startswith("GPU")]
    results = []
    for name, arg in jobs:
        start = clock()
        if (
            name in ("CPU", "GPU", "GPU kernels", "Memory")
            and (info["available"] or 0) < 512 * MIB
        ):
            result = dict(
                status="skipped", note="Available memory below 512 MiB or unknown"
            )
        else:
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "hardwaremind.worker"],
                    input=json.dumps([name, arg]),
                    capture_output=True,
                    text=True,
                    timeout=120 if name.startswith("GPU") else 25,
                    env=env,
                    check=True,
                )
                result = json.loads(proc.stdout)
            except subprocess.TimeoutExpired:
                result = dict(status="error", note="Worker timeout")
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                result = dict(status="error", note=str(exc))
        results.append(
            dict(name=name, target=arg, seconds=round(clock() - start, 3), **result)
        )
    return results
