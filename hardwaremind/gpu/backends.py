"""Backend discovery and scoped evidence grades. Discovery never earns execution credit."""

import shutil
from importlib.metadata import PackageNotFoundError, version

LAYERS = {
    "General graph": (
        "Correctness baseline",
        ("torch", "torch-npu", "torch-musa", "torch-mlu"),
        (),
    ),
    "Unified DSL": (
        "Migration first",
        ("triton", "triton-ascend", "flagtree", "tilelang"),
        (),
    ),
    "Vendor native": (
        "Target-specific optimization",
        (),
        ("atc", "bisheng", "mxcc", "mcc", "cncc", "nvcc", "hipcc"),
    ),
    "Compiler IR": ("Advanced tuning", (), ("mlir-opt", "opt")),
    "Instruction": ("Research with documented ISA", (), ("ptxas", "llvm-mc")),
}


def discover():
    data = {}
    for layer, (_, packages, binaries) in LAYERS.items():
        tools = {}
        for name in packages:
            try:
                tools[name] = version(name)
            except PackageNotFoundError:
                pass
        for name in binaries:
            path = shutil.which(name)
            if path:
                tools[name] = path
        data[layer] = tools
    return data


def grade(tools, results):
    rows = []
    for layer, (role, _, _) in LAYERS.items():
        evidence = []
        for result in results:
            if result["status"] != "ok":
                continue
            details = result.get("details", {})
            for key, case in details.get("cases", {}).items():
                if case.get("layer") != layer or not case.get("validated"):
                    continue
                timed = (
                    len(result.get("rates", {}).get(key, {}).get("samples", [])) == 3
                )
                evidence.append(
                    dict(target=details["device"], case=key, level=3 if timed else 2)
                )
            if layer == "Instruction" and result["name"] == "GPU kernels":
                for key in result.get("rates", {}):
                    if key.startswith("MMA m16n8k16"):
                        evidence.append(
                            dict(target=details["Device"], case=key, level=3)
                        )
        level = max((x["level"] for x in evidence), default=int(bool(tools[layer])))
        rows.append(
            dict(
                layer=layer,
                role=role,
                grade=f"E{level}",
                tools=tools[layer],
                evidence=evidence,
            )
        )
    return rows
