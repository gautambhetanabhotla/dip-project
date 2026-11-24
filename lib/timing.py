"""Wall-clock timing of the stages of the Poisson editing pipeline."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

#: Canonical order of the pipeline stages reported by :mod:`lib.editing`.
STAGES = ("prepare", "domain", "guidance", "assemble", "solve", "compose")

STAGE_DESCRIPTIONS = {
    "prepare": "type conversion, alignment of the source and cropping to the ROI",
    "domain": "discretisation of the selection: Ω, ∂Ω and the unknown index map",
    "guidance": "construction of the guidance vector field v",
    "assemble": "construction of the sparse system A f = b (paper eq. 7)",
    "solve": "solution of the linear system",
    "compose": "insertion of the solution into the output image",
}


class StageTimer:
    """Accumulates the duration of named stages.

    >>> timer = StageTimer()
    >>> with timer.stage("solve"):
    ...     pass
    >>> sorted(timer.stages)
    ['solve']
    """

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - start

    @property
    def total(self) -> float:
        return sum(self.stages.values())

    def as_dict(self) -> dict[str, float]:
        """Stage durations in canonical order (seconds)."""
        ordered = {k: self.stages[k] for k in STAGES if k in self.stages}
        ordered.update({k: v for k, v in self.stages.items() if k not in ordered})
        return ordered

    def __repr__(self) -> str:
        parts = ", ".join(f"{k}={v * 1e3:.1f}ms" for k, v in self.as_dict().items())
        return f"StageTimer({parts}, total={self.total * 1e3:.1f}ms)"
