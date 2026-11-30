"""Reference-counted, observable memory arenas.

Everything big in this project lives in an :class:`Arena`: one contiguous
``uint8`` buffer that is bump-allocated by :meth:`Arena.alloc`.  A batch only
ever holds *views* into an arena, so the arena's reference count is exactly
"how many live objects still need these bytes".

The ref count is explicit rather than left to ``numpy``/``gc`` because the
question this project answers is *when* the wide input's memory can be handed
back.  ``release_event`` fires at the instant the last reference goes away and
``released_at`` records a ``time.monotonic()`` stamp, which the benchmark uses
to report cancellation-to-release latency.

A module-wide registry tracks live and peak arena bytes so tests can assert
memory behaviour deterministically, without depending on the operating
system's RSS accounting.
"""

from __future__ import annotations

import threading
import time

import numpy as np


class LiveRegistry:
    """Process-wide accounting of arena bytes."""

    _lock = threading.Lock()
    _live = 0
    _peak = 0
    _freed = 0

    @classmethod
    def on_alloc(cls, nbytes: int) -> None:
        with cls._lock:
            cls._live += nbytes
            cls._peak = max(cls._peak, cls._live)

    @classmethod
    def on_free(cls, nbytes: int) -> None:
        with cls._lock:
            cls._live -= nbytes
            cls._freed += nbytes

    @classmethod
    def snapshot(cls) -> dict[str, int]:
        with cls._lock:
            return {"live": cls._live, "peak": cls._peak, "freed": cls._freed}

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._live = 0
            cls._peak = 0
            cls._freed = 0


class Arena:
    """A single owned buffer with a bump allocator and an explicit ref count.

    The creator holds the initial reference (1).  ``acquire()`` is called by
    anyone that keeps a view alive; ``release()`` is called when they are
    done.  At zero references the underlying buffer is dropped, the bytes are
    unregistered, and ``release_event`` is set.

    The buffer is zero-filled so that pages are actually committed; RSS
    measurements therefore see the real allocation instead of lazily mapped
    address space.
    """

    __slots__ = (
        "_buf", "_cursor", "_lock", "_refs", "_released_at",
        "_release_event", "name", "_nbytes",
    )

    def __init__(self, nbytes: int, name: str = "arena"):
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        nbytes = int(nbytes)
        self._buf = np.zeros(nbytes, dtype=np.uint8)
        self._cursor = 0
        self._lock = threading.Lock()
        self._refs = 1
        self._released_at: float | None = None
        self._release_event = threading.Event()
        self.name = name
        self._nbytes = nbytes
        LiveRegistry.on_alloc(nbytes)

    # -- allocation -------------------------------------------------------
    def alloc(self, nbytes: int, dtype, count: int) -> np.ndarray:
        """Bump-allocate ``count`` items of ``dtype`` (``nbytes`` bytes).

        The result is a *view* over the arena buffer, never an owner.  The
        start is aligned to the dtype's item size so numpy never sees a
        misaligned buffer.
        """
        dtype = np.dtype(dtype)
        align = min(dtype.itemsize, 8)
        with self._lock:
            if self._buf is None:
                raise RuntimeError(f"{self.name}: allocation from released arena")
            start = (self._cursor + align - 1) // align * align
            end = start + int(nbytes)
            if end > self._nbytes:
                raise MemoryError(
                    f"{self.name}: arena exhausted "
                    f"({end} > {self._nbytes} bytes)"
                )
            self._cursor = end
            buf = self._buf
        return buf[start:end].view(dtype)[:count]

    def fill(self, data: bytes | bytearray | memoryview) -> None:
        """Copy raw bytes into the arena (convenience for small payloads)."""
        if self._buf is None:
            raise RuntimeError(f"{self.name}: write to released arena")
        if len(data) > self._nbytes:
            raise MemoryError(f"{self.name}: data does not fit")
        self._buf[: len(data)] = np.frombuffer(data, dtype=np.uint8)

    # -- lifetime ---------------------------------------------------------
    def acquire(self) -> "Arena":
        with self._lock:
            if self._refs <= 0:
                raise RuntimeError(f"{self.name}: acquire after release")
            self._refs += 1
        return self

    def release(self) -> bool:
        """Drop one reference; returns True if this released the arena."""
        with self._lock:
            if self._refs <= 0:
                raise RuntimeError(f"{self.name}: double release")
            self._refs -= 1
            if self._refs:
                return False
            self._buf = None
            self._released_at = time.monotonic()
            nbytes = self._nbytes
        LiveRegistry.on_free(nbytes)
        self._release_event.set()
        return True

    @property
    def refcount(self) -> int:
        with self._lock:
            return self._refs

    @property
    def released(self) -> bool:
        return self._release_event.is_set()

    @property
    def released_at(self) -> float | None:
        return self._released_at

    def wait_released(self, timeout: float | None = None) -> bool:
        return self._release_event.wait(timeout)

    # -- introspection ----------------------------------------------------
    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def used(self) -> int:
        with self._lock:
            return self._cursor

    def owns(self, arr: np.ndarray) -> bool:
        """True when ``arr`` is a view into this arena's buffer."""
        if self._buf is None:
            return False
        base = arr
        while isinstance(base, np.ndarray):
            if base is self._buf:
                return True
            base = base.base
        return False

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "released" if self.released else f"refs={self.refcount}"
        return f"Arena({self.name}, {self.used}/{self._nbytes}B, {state})"
