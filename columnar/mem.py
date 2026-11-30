"""Process-memory helpers for the benchmark.

``Arena`` accounting (``LiveRegistry``) is the *logical* truth about how many
bytes the operator is responsible for.  RSS is the *physical* check: it shows
that released arenas actually hand memory back to the OS.  Both are reported,
because they answer different questions:

* ``LiveRegistry`` -> deterministic, exact, independent of allocator caches;
* RSS             -> proves the memory moved, but noisy and page-granular.

The sampler runs in a background thread and records a (time, rss) timeline so
a scenario can report the peak during a named phase, not just a global high
water mark.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


def _read_vm(key: str) -> int:
    with open("/proc/self/status", "r", encoding="ascii") as fh:
        for line in fh:
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024  # kB -> bytes
    return 0


def rss_bytes() -> int:
    """Current resident set size in bytes."""
    return _read_vm("VmRSS")


def peak_rss_bytes() -> int:
    """High-water mark of RSS since process start."""
    return _read_vm("VmHWM")


@dataclass
class RSSTimeline:
    t0: float = 0.0
    samples: list[tuple[float, int]] = field(default_factory=list)

    def add(self) -> None:
        self.samples.append((time.monotonic() - self.t0, rss_bytes()))

    def peak(self, start: float | None = None, end: float | None = None) -> int:
        lo = -1.0 if start is None else start
        hi = float("inf") if end is None else end
        return max((r for t, r in self.samples if lo <= t <= hi), default=0)

    def value_at(self, t: float) -> int | None:
        """RSS of the last sample at or before ``t`` seconds."""
        val = None
        for ts, r in self.samples:
            if ts > t:
                break
            val = r
        return val


class RSSSampler(threading.Thread):
    """Sample RSS every ``interval`` seconds until stopped."""

    def __init__(self, interval: float = 0.002):
        super().__init__(name="rss-sampler", daemon=True)
        self.interval = interval
        self.timeline = RSSTimeline(t0=time.monotonic())
        self.timeline.add()
        # NB: ``_stop`` is a thread method on ``threading.Thread``; use a
        # distinct name for the event.
        self._stop_evt = threading.Event()

    def run(self) -> None:
        tl = self.timeline
        while not self._stop_evt.wait(self.interval):
            tl.add()

    def stop(self) -> RSSTimeline:
        self._stop_evt.set()
        self.join()
        self.timeline.add()
        return self.timeline

    def now_offset(self) -> float:
        return time.monotonic() - self.timeline.t0
