"""Use device events after warmup. Keep raw time and work for reproducibility."""

import math
from statistics import median


def sample(launch, elapsed_ms, work, unit):
    launch()
    pilot = elapsed_ms(launch, 1)
    repeats = max(1, min(128, int(20 / max(pilot, 0.001))))
    times = [elapsed_ms(launch, repeats) / repeats for _ in range(3)]
    if not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("Invalid GPU event time")
    samples = [round(work / t / 1e6, 5) for t in times]
    return dict(
        value=median(samples),
        unit=unit,
        samples=samples,
        ms_per_launch=times,
        work_per_launch=work,
        repeats=repeats,
    )
