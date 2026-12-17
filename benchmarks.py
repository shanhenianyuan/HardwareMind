"""Bounded, opt-in workloads. Rates use decimal units."""
import ipaddress
import json
import mmap
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter as clock

MIB = 1 << 20
PORT = 18765
MAGIC = b"HardwareMind/1\n"
TRANSFER = 256 * MIB


class Skip(Exception):
    pass


def measure(operation, amount, unit):
    operation()
    samples = []
    for _ in range(3):
        start = clock()
        count = 0
        while clock() - start < 0.5:
            operation()
            count += 1
        samples.append(round(count * amount / (clock() - start) / 1e9, 4))
    return dict(value=statistics.median(samples), unit=unit, samples=samples)


def cpu(threads):
    try:
        import numpy as np
    except ImportError:
        raise Skip("需安装 NumPy")
    n = 1536
    a = np.random.default_rng(1).random((n, n), dtype=np.float32)
    out = np.empty_like(a)
    rate = measure(lambda: np.matmul(a, a, out=out), 2*n**3, "GFLOP/s")
    if not np.isclose(out[0, 0], a[0] @ a[:, 0], rtol=1e-4):
        raise ValueError("矩阵校验失败")
    return f"NumPy FP32 · {n}² · BLAS 线程上限 {threads}", {"矩阵乘法": rate}


def gpu(index):
    try:
        import torch
    except ImportError:
        raise Skip("需安装支持 CUDA 或 ROCm 的 PyTorch")
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise Skip("PyTorch 未发现对应 CUDA / ROCm 设备")
    device = torch.device("cuda", index)
    n = 4096
    a = torch.randn((n, n), device=device, dtype=torch.float16)
    out = torch.empty_like(a)

    def multiply():
        torch.mm(a, a, out=out)
        torch.cuda.synchronize(device)

    rate = measure(multiply, 2*n**3, "GFLOP/s")
    if not torch.isfinite(out).all().item():
        raise ValueError("矩阵存在非有限值")
    return f"{torch.cuda.get_device_name(device)} · FP16 · {n}²", {"矩阵乘法": rate}


def memory(_):
    size = 96*MIB
    src = b'x' * size
    dst = bytearray(size)
    view = memoryview(dst)
    rate = measure(lambda: view.__setitem__(slice(None), src), size, "GB/s")
    if dst != src:
        raise ValueError("复制校验失败")
    return "单线程 · 96 MiB 缓冲区 · 仅计复制字节", {"内存复制": rate}


def disk(path):
    import fcntl
    if shutil.disk_usage(path).free < 256*MIB:
        raise Skip("剩余空间不足 256 MiB")
    with tempfile.TemporaryFile(dir=path) as file, mmap.mmap(-1, MIB) as buf:
        fd = file.fileno()
        try:
            fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)
        except OSError:
            raise Skip("文件系统不支持直接 I/O")
        data = os.urandom(MIB)
        buf[:] = data
        rates = {}
        for write in (True, False):
            os.lseek(fd, 0, 0)
            start = clock()
            for _ in range(64):
                count = os.write(fd, buf) if write else os.readv(fd, [buf])
                if count != MIB:
                    raise IOError("直接 I/O 未完成整块传输")
            if write:
                os.fsync(fd)
                buf[:] = bytes(MIB)
            elapsed = clock() - start
            rates["顺序写" if write else "顺序读"] = dict(
                value=round(64*MIB/elapsed/1e6, 2), unit="MB/s")
        if buf[:] != data:
            raise IOError("末块校验失败")
        return f"{path} · O_DIRECT · 64 MiB · 1 MiB/块 · 写含 fsync", rates


def receive(address):
    """Accept one bounded upload. Never write peer data to disk."""
    with socket.create_server((address, PORT)) as listener:
        listener.settimeout(60)
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(5)
            conn.sendall(MAGIC)
            end = clock() + 15
            remaining = TRANSFER
            while remaining:
                packet = conn.recv(min(remaining, MIB))
                if not packet or clock() > end:
                    raise IOError("传输中断或超时")
                remaining -= len(packet)
            conn.sendall(b"OK")


def network(address):
    if not address:
        raise Skip("未配置 --peer 对端 IPv4")
    address = str(ipaddress.IPv4Address(address))
    data = os.urandom(MIB)
    with socket.create_connection((address, PORT), timeout=4) as conn:
        if conn.recv(len(MAGIC), socket.MSG_WAITALL) != MAGIC:
            raise IOError("对端握手失败")
        local = conn.getsockname()[0]
        start = clock()
        for _ in range(TRANSFER // MIB):
            conn.sendall(data)
        if conn.recv(2, socket.MSG_WAITALL) != b"OK":
            raise IOError("未收到完成确认")
        elapsed = clock() - start
    scope = "本机路径，不能代表网卡" if local == address or ipaddress.ip_address(address).is_loopback else "对端路径"
    return f"{scope} · {local} → {address} · TCP 单流 256 MiB", {
        "上传": dict(value=round(TRANSFER*8/elapsed/1e9, 4), unit="Gbit/s")}


WORK = {"CPU": cpu, "GPU": gpu, "内存": memory, "存储": disk, "网络": network}


def run(report, paths, peer, gpu_index):
    info = report["compute"]
    threads = max(1, min(16, int(info["cpu"])))
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[key] = str(threads)
    jobs = [("CPU", threads), ("GPU", gpu_index), ("内存", None)]
    jobs.extend(("存储", str(path)) for path in paths)
    jobs.append(("网络", peer))
    results = []
    for name, arg in jobs:
        start = clock()
        if name in ("CPU", "GPU", "内存") and (info["available"] or 0) < 512*MIB:
            result = dict(status="skipped", note="可用内存不足 512 MiB 或未知")
        else:
            try:
                proc = subprocess.run([sys.executable, __file__], input=json.dumps([name, arg]),
                                      capture_output=True, text=True, timeout=25, env=env, check=True)
                result = json.loads(proc.stdout)
            except subprocess.TimeoutExpired:
                result = dict(status="error", note="超过 25 秒")
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                result = dict(status="error", note=str(exc))
        results.append(dict(name=name, target=arg, seconds=round(clock()-start, 3), **result))
    return results


if __name__ == "__main__":
    name, arg = json.load(sys.stdin)
    try:
        note, rates = WORK[name](arg)
        result = dict(status="ok", note=note, rates=rates)
    except Skip as exc:
        result = dict(status="skipped", note=str(exc))
    except Exception as exc:
        result = dict(status="error", note=str(exc))
    print(json.dumps(result))
