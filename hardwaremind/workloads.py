"""Bounded, opt-in workloads. Rates use decimal units."""

import ipaddress
import mmap
import os
import shutil
import socket
import statistics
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
        raise Skip("NumPy required")
    n = 1536
    a = np.random.default_rng(1).random((n, n), dtype=np.float32)
    out = np.empty_like(a)
    rate = measure(lambda: np.matmul(a, a, out=out), 2 * n**3, "GFLOP/s")
    if not np.isclose(out[0, 0], a[0] @ a[:, 0], rtol=1e-4):
        raise ValueError("Matrix validation failed")
    return f"NumPy FP32 · {n}² · BLAS thread limit {threads}", {
        "Matrix multiplication": rate
    }


def memory(_):
    size = 96 * MIB
    src = b"x" * size
    dst = bytearray(size)
    view = memoryview(dst)
    rate = measure(lambda: view.__setitem__(slice(None), src), size, "GB/s")
    if dst != src:
        raise ValueError("Copy verification failed")
    return "Single thread / 96 MiB / payload only", {"Copy": rate}


def disk(path):
    import fcntl

    if shutil.disk_usage(path).free < 256 * MIB:
        raise Skip("Less than 256 MiB free")
    with tempfile.TemporaryFile(dir=path) as file, mmap.mmap(-1, MIB) as buf:
        fd = file.fileno()
        try:
            fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)
        except OSError:
            raise Skip("Direct I/O unavailable")
        data = os.urandom(MIB)
        buf[:] = data
        rates = {}
        for write in (True, False):
            os.lseek(fd, 0, 0)
            start = clock()
            for _ in range(64):
                count = os.write(fd, buf) if write else os.readv(fd, [buf])
                if count != MIB:
                    raise IOError("Incomplete direct I/O")
            if write:
                os.fsync(fd)
                buf[:] = bytes(MIB)
            elapsed = clock() - start
            rates["Sequential write" if write else "Sequential read"] = dict(
                value=round(64 * MIB / elapsed / 1e6, 2), unit="MB/s"
            )
        if buf[:] != data:
            raise IOError("Final block mismatch")
        return f"{path} · O_DIRECT · 64 MiB · 1 MiB/block / writes include fsync", rates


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
                    raise IOError("Transfer interrupted or timed out")
                remaining -= len(packet)
            conn.sendall(b"OK")


def network(address):
    if not address:
        raise Skip("No IPv4 peer configured (--peer)")
    address = str(ipaddress.IPv4Address(address))
    data = os.urandom(MIB)
    with socket.create_connection((address, PORT), timeout=4) as conn:
        if conn.recv(len(MAGIC), socket.MSG_WAITALL) != MAGIC:
            raise IOError("Peer handshake failed")
        local = conn.getsockname()[0]
        start = clock()
        for _ in range(TRANSFER // MIB):
            conn.sendall(data)
        if conn.recv(2, socket.MSG_WAITALL) != b"OK":
            raise IOError("Missing acknowledgement")
        elapsed = clock() - start
    scope = (
        "Local path only, not NIC throughput"
        if local == address or ipaddress.ip_address(address).is_loopback
        else "Peer path"
    )
    return f"{scope} · {local} → {address} · TCP single stream 256 MiB", {
        "Upload": dict(value=round(TRANSFER * 8 / elapsed / 1e9, 4), unit="Gbit/s")
    }
