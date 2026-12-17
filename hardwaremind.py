"""Linux hardware inventory and local dashboard."""
import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock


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
    info = dict(re.findall(r"^([^:\n]+?)\s*:\s*(.*)$", read("/proc/cpuinfo").split("\n\n")[0], re.M))
    flags = info.get("flags", info.get("Features", "")).split()
    threads = len(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup")
    quota = read(cg / "cpu.max").split()
    cpu = threads
    if len(quota) == 2 and number(quota[0]) and number(quota[1]):
        cpu = min(cpu, int(quota[0]) / int(quota[1]))
    mem = {k: int(v)*1024 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", read("/proc/meminfo"), re.M)}
    total = mem["MemTotal"]
    limit = number(read(cg / "memory.max"))
    used = number(read(cg / "memory.current"))
    available = mem.get("MemAvailable")
    if limit and limit <= total:
        total = limit
        available = min(available or total, max(0, total-used)) if used is not None else None
    return dict(model=info.get("model name") or info.get("Hardware") or platform.machine(),
                arch=platform.machine(), threads=threads, cpu=cpu, memory=total, available=available,
                isa=[x for x in flags if x.startswith(("avx", "amx", "sve")) or x in ("fma","asimd","bf16","neon")])


def pci_id(bus):
    return bus.lower()[-12:]


def accelerators():
    cards = {}
    warnings = []
    pci = Path("/sys/bus/pci/devices")
    if not pci.is_dir():
        warnings.append("PCI 设备目录不可见")
    for dev in sorted(pci.glob("*")):
        vendor = read(dev/"vendor")
        kind = read(dev/"class")[2:4]
        if kind not in ("03","12") or vendor in ("0x1234","0x1af4","0x1b36"):
            continue
        name = {"0x10de":"NVIDIA","0x1002":"AMD","0x8086":"Intel","0x19e5":"Huawei"}.get(vendor,vendor)
        cards[dev.name] = dict(bus=dev.name, model=name+" "+read(dev/"device"),
            driver=(dev/"driver").resolve().name if (dev/"driver").exists() else None,
            memory=number(read(dev/"mem_info_vram_total")), link=read(dev/"current_link_speed"),
            width=read(dev/"current_link_width"), numa=read(dev/"numa_node"))
    if shutil.which("nvidia-smi"):
        fields = "pci.bus_id,name,driver_version,memory.total,memory.free,compute_cap,utilization.gpu,power.limit"
        try:
            out = subprocess.run(["nvidia-smi","--query-gpu="+fields,"--format=csv,noheader,nounits"],
                                 timeout=3, check=True, capture_output=True, text=True)
            for row in csv.reader(out.stdout.splitlines(), skipinitialspace=True):
                bus, model, driver, total, free, cap, util, power = row
                bus = pci_id(bus)
                cards.setdefault(bus, {}).update(bus=bus, model=model, driver=driver,
                    memory=int(total)*2**20 if number(total) else None,
                    free=int(free)*2**20 if number(free) is not None else None,
                    capability=cap, utilization=number(util), watts=power)
        except (OSError, ValueError, subprocess.SubprocessError):
            warnings.append("NVIDIA 驱动查询失败或超时，部分参数不可用")
    elif any(c["model"].startswith("NVIDIA") for c in cards.values()):
        warnings.append("缺少 nvidia-smi，仅显示 PCI 信息")
    return list(cards.values()), warnings


def networks():
    result = []
    for dev in sorted(Path("/sys/class/net").glob("*")):
        if dev.name == "lo":
            continue
        speed = number(read(dev/"speed"))
        result.append(dict(name=dev.name, state=read(dev/"operstate"), mtu=number(read(dev/"mtu")),
            mbps=speed if speed and speed > 0 else None, rdma=(dev/"device/infiniband").is_dir(),
            rx=number(read(dev/"statistics/rx_bytes")), tx=number(read(dev/"statistics/tx_bytes"))))
    return result


def storage(path):
    usage = shutil.disk_usage(path)
    mount, fs, device = "", None, ""
    for line in read("/proc/self/mountinfo").splitlines():
        fields = line.split()
        point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1],8)), fields[4])
        if path.is_relative_to(point) and len(point) >= len(mount):
            mount, fs, device = point, fields[fields.index("-")+1], fields[2]
    block = Path("/sys/dev/block", device).resolve()
    if (block/"partition").exists():
        block = block.parent
    return dict(path=str(path), mount=mount, fs=fs, total=usage.total, free=usage.free,
                rotational=number(read(block/"queue/rotational")))


def scan(name, paths):
    start = time.monotonic()
    cards, warnings = accelerators()
    disks = []
    for path in paths:
        try:
            disks.append(storage(path))
        except OSError:
            warnings.append(f"无法读取存储路径 {path}")
    return dict(version=1, name=name, kernel=platform.release(), compute=compute(),
                cards=cards, networks=networks(), disks=disks, warnings=warnings,
                timestamp=datetime.now(timezone.utc).isoformat(), ms=round((time.monotonic()-start)*1000, 2))


class Dashboard(BaseHTTPRequestHandler):
    lock = Lock()

    def do_POST(self):
        if self.path != "/api/benchmark":
            return self.send_error(404)
        if (self.headers.get("X-HardwareMind") != "benchmark" or
                self.headers.get("Host") not in {f"{host}:{self.server.server_port}"
                                                 for host in ("localhost", "127.0.0.1")}):
            return self.send_error(403)
        self.snapshot(True)

    def snapshot(self, stress=False):
        if not self.lock.acquire(False):
            return self.send_error(429)
        try:
            report = scan(*self.server.target)
            if stress:
                import benchmarks
                report["benchmarks"] = benchmarks.run(report, self.server.target[1],
                                                      self.server.peer, self.server.gpu)
            self.respond(json.dumps(report).encode(), "application/json")
        finally:
            self.lock.release()

    def do_GET(self):
        if self.path == "/":
            body = Path(__file__).with_name("index.html").read_bytes()
            mime = "text/html"
        elif self.path == "/api/scan":
            return self.snapshot()
        else:
            return self.send_error(404)
        self.respond(body, mime)

    def respond(self, body, mime):
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=platform.node())
    parser.add_argument("--path", type=Path, action="append")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    import ipaddress
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--peer", type=ipaddress.IPv4Address)
    parser.add_argument("--receive", type=ipaddress.IPv4Address)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    peer = str(args.peer) if args.peer else None
    if args.receive:
        import benchmarks
        benchmarks.receive(str(args.receive))
        raise SystemExit
    target = args.name, list(dict.fromkeys(p.resolve() for p in args.path or [Path.cwd()]))
    if args.json or args.benchmark:
        report = scan(*target)
        if args.benchmark:
            import benchmarks
            report["benchmarks"] = benchmarks.run(report, target[1], peer, args.gpu)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard) as server:
            server.peer, server.gpu = peer, args.gpu
            server.target = target
            server.serve_forever()
