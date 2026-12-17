import argparse
import json
import os
import platform
from http.server import ThreadingHTTPServer
from pathlib import Path

from .service import Target
from .web import Dashboard
from .workloads import receive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=platform.node())
    parser.add_argument("--path", type=Path, action="append")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    import ipaddress

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--benchmark", action="store_true", help="Run all workloads and print JSON"
    )
    modes.add_argument(
        "--gpu-only", action="store_true", help="Run GPU workloads only and print JSON"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--peer", type=ipaddress.IPv4Address)
    parser.add_argument("--receive", type=ipaddress.IPv4Address)
    parser.add_argument(
        "--runtime",
        choices=("auto", "npu", "musa", "mlu", "cuda"),
        help="Select the PyTorch accelerator namespace for graph tests",
    )
    args = parser.parse_args()
    if args.runtime:
        os.environ["HARDWAREMIND_RUNTIME"] = args.runtime
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    peer = str(args.peer) if args.peer else None
    if args.receive:
        receive(str(args.receive))
        raise SystemExit
    target = Target(
        args.name,
        tuple(dict.fromkeys(p.resolve() for p in args.path or [Path.cwd()])),
        args.gpu,
        peer,
    )
    if args.json or args.benchmark or args.gpu_only:
        mode = "gpu" if args.gpu_only else "full" if args.benchmark else "scan"
        print(json.dumps(target.profile(mode), ensure_ascii=False, indent=2))
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard) as server:
            server.target = target
            server.serve_forever()
