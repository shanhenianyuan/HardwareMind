"""Linux hardware inventory and local dashboard."""

import csv
import os
import platform
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def read(path):
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return ""


def number(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def compute():
    info = dict(
        re.findall(
            r"^([^:\n]+?)\s*:\s*(.*)$", read("/proc/cpuinfo").split("\n\n")[0], re.M
        )
    )
    flags = info.get("flags", info.get("Features", "")).split()
    threads = len(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup")
    quota = read(cg / "cpu.max").split()
    cpu = threads
    if len(quota) == 2 and number(quota[0]) and number(quota[1]):
        cpu = min(cpu, int(quota[0]) / int(quota[1]))
    mem = {
        k: int(v) * 1024
        for k, v in re.findall(r"^(\w+):\s+(\d+) kB", read("/proc/meminfo"), re.M)
    }
    total = mem["MemTotal"]
    limit = number(read(cg / "memory.max"))
    used = number(read(cg / "memory.current"))
    available = mem.get("MemAvailable")
    if limit and limit <= total:
        total = limit
        available = (
            min(available or total, max(0, total - used)) if used is not None else None
        )
    return dict(
        model=info.get("model name") or info.get("Hardware") or platform.machine(),
        arch=platform.machine(),
        threads=threads,
        cpu=cpu,
        memory=total,
        available=available,
        isa=[
            x
            for x in flags
            if x.startswith(("avx", "amx", "sve"))
            or x in ("fma", "asimd", "bf16", "neon")
        ],
    )


def pci_id(bus):
    return bus.lower()[-12:]


def accelerators():
    cards = {}
    warnings = []
    pci = Path("/sys/bus/pci/devices")
    if not pci.is_dir():
        warnings.append("PCI device tree unavailable")
    for dev in sorted(pci.glob("*")):
        vendor = read(dev / "vendor")
        kind = read(dev / "class")[2:4]
        if kind not in ("03", "12") or vendor in ("0x1234", "0x1af4", "0x1b36"):
            continue
        name = {
            "0x10de": "NVIDIA",
            "0x1002": "AMD",
            "0x8086": "Intel",
            "0x19e5": "Huawei",
        }.get(vendor, vendor)
        cards[dev.name] = dict(
            bus=dev.name,
            model=name + " " + read(dev / "device"),
            driver=(dev / "driver").resolve().name
            if (dev / "driver").exists()
            else None,
            memory=number(read(dev / "mem_info_vram_total")),
            link=read(dev / "current_link_speed"),
            width=read(dev / "current_link_width"),
            numa=read(dev / "numa_node"),
        )
    if shutil.which("nvidia-smi"):
        fields = "pci.bus_id,name,driver_version,memory.total,memory.free,compute_cap,utilization.gpu,power.limit"
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=" + fields,
                    "--format=csv,noheader,nounits",
                ],
                timeout=3,
                check=True,
                capture_output=True,
                text=True,
            )
            for row in csv.reader(out.stdout.splitlines(), skipinitialspace=True):
                bus, model, driver, total, free, cap, util, power = row
                bus = pci_id(bus)
                cards.setdefault(bus, {}).update(
                    bus=bus,
                    model=model,
                    driver=driver,
                    memory=int(total) * 2**20 if number(total) else None,
                    free=int(free) * 2**20 if number(free) is not None else None,
                    capability=cap,
                    utilization=number(util),
                    watts=power,
                )
        except (OSError, ValueError, subprocess.SubprocessError):
            warnings.append("NVIDIA query failed or timed out")
    elif any(c["model"].startswith("NVIDIA") for c in cards.values()):
        warnings.append("nvidia-smi missing, PCI data only")
    return list(cards.values()), warnings


def networks():
    result = []
    for dev in sorted(Path("/sys/class/net").glob("*")):
        if dev.name == "lo":
            continue
        speed = number(read(dev / "speed"))
        result.append(
            dict(
                name=dev.name,
                state=read(dev / "operstate"),
                mtu=number(read(dev / "mtu")),
                mbps=speed if speed and speed > 0 else None,
                rdma=(dev / "device/infiniband").is_dir(),
                rx=number(read(dev / "statistics/rx_bytes")),
                tx=number(read(dev / "statistics/tx_bytes")),
            )
        )
    return result


def storage(path):
    usage = shutil.disk_usage(path)
    mount, fs, device = "", None, ""
    for line in read("/proc/self/mountinfo").splitlines():
        fields = line.split()
        point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        if path.is_relative_to(point) and len(point) >= len(mount):
            mount, fs, device = point, fields[fields.index("-") + 1], fields[2]
    block = Path("/sys/dev/block", device).resolve()
    if (block / "partition").exists():
        block = block.parent
    return dict(
        path=str(path),
        mount=mount,
        fs=fs,
        total=usage.total,
        free=usage.free,
        rotational=number(read(block / "queue/rotational")),
    )


def scan(name, paths):
    start = time.monotonic()
    cards, warnings = accelerators()
    from .gpu.inventory import inspect_gpu

    gpu = inspect_gpu()
    disks = []
    for path in paths:
        try:
            disks.append(storage(path))
        except OSError:
            warnings.append(f"Cannot read storage path {path}")
    return dict(
        gpu=gpu,
        version=1,
        name=name,
        kernel=platform.release(),
        compute=compute(),
        cards=cards,
        networks=networks(),
        disks=disks,
        warnings=warnings,
        timestamp=datetime.now(timezone.utc).isoformat(),
        ms=round((time.monotonic() - start) * 1000, 2),
    )
