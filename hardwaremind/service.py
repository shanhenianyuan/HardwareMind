"""One profiling contract shared by the CLI and the HTTP adapter."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .gpu.backends import discover, grade
from .inventory import scan
from .runner import run


@dataclass(frozen=True)
class Target:
    name: str
    paths: tuple[Path, ...]
    gpu: int = 0
    peer: str | None = None

    def profile(self, mode: Literal["scan", "full", "gpu"] = "scan") -> dict:
        if mode not in ("scan", "full", "gpu"):
            raise ValueError("Unknown profile mode")
        report = scan(self.name, self.paths)
        report["mode"] = mode
        if mode != "scan":
            report["benchmarks"] = run(
                report, self.paths, self.peer, self.gpu, gpu_only=mode == "gpu"
            )
        report["backends"] = grade(discover(), report.get("benchmarks", []))
        return report
