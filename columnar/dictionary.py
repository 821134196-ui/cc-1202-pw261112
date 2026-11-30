"""An immutable string dictionary stored inside an arena.

Codes in a column are ``uint32`` indices into a dictionary.  A dictionary is
stored as ``offsets[int64, n_keys + 1]`` followed by the concatenated UTF-8
bytes of every key.  Dictionaries are normally bumped out of the *same* arena
as the row group they belong to, so borrowing one dictionary column keeps the
entire wide row group's memory pinned -- the cost this project measures.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .arena import Arena

#: Code stored for null values in *copied* outputs.  Nullness itself is
#: carried by the per-row validity bitmap; this sentinel just makes null rows
#: explicit when inspecting codes directly.
NULL_CODE = np.uint32(0xFFFFFFFF)


class Dictionary:
    """Keys ``0 .. n_keys-1`` mapped to variable-length bytes."""

    __slots__ = ("name", "arena", "offsets", "data", "n_keys", "_mean_len")

    def __init__(
        self,
        name: str,
        arena: Arena,
        offsets: np.ndarray,
        data: np.ndarray,
        n_keys: int,
    ):
        self.name = name
        self.arena = arena
        self.offsets = offsets
        self.data = data
        self.n_keys = int(n_keys)
        span = int(offsets[-1]) if len(offsets) else 0
        self._mean_len = span / self.n_keys if self.n_keys else 0.0

    # -- construction -----------------------------------------------------
    @classmethod
    def build_in(cls, arena: Arena, keys: Iterable[bytes], name: str) -> "Dictionary":
        """Bump a dictionary out of ``arena`` (one or two allocations)."""
        blobs = [bytes(k) for k in keys]
        n = len(blobs)
        data_len = sum(len(b) for b in blobs)
        offsets = arena.alloc(8 * (n + 1), np.int64, n + 1)
        offsets[0] = 0
        if n:
            np.cumsum([len(b) for b in blobs], out=offsets[1:])
        data = arena.alloc(data_len, np.uint8, data_len)
        pos = 0
        for b in blobs:
            if b:
                data[pos:pos + len(b)] = np.frombuffer(b, dtype=np.uint8)
            pos += len(b)
        return cls(name, arena, offsets, data, n)

    @classmethod
    def from_keys(cls, keys: Iterable[bytes], name: str = "dictionary") -> "Dictionary":
        """Build a dictionary in its own dedicated arena."""
        blobs = [bytes(k) for k in keys]
        n = len(blobs)
        data_len = sum(len(b) for b in blobs)
        arena = Arena(8 * (n + 1) + data_len + 16, name=name)
        return cls.build_in(arena, blobs, name)

    # -- access -----------------------------------------------------------
    def value(self, code: int) -> bytes:
        if self.arena.released:
            raise RuntimeError(f"{self.name}: read from released dictionary")
        code = int(code)
        if code < 0 or code >= self.n_keys:
            raise KeyError(f"{self.name}: code {code} out of range")
        lo = int(self.offsets[code])
        hi = int(self.offsets[code + 1])
        return self.data[lo:hi].tobytes()

    def view(self, code: int) -> memoryview:
        """Zero-copy view of one key (used for checksums)."""
        if self.arena.released:
            raise RuntimeError(f"{self.name}: read from released dictionary")
        code = int(code)
        if code < 0 or code >= self.n_keys:
            raise KeyError(f"{self.name}: code {code} out of range")
        lo = int(self.offsets[code])
        hi = int(self.offsets[code + 1])
        return memoryview(self.data[lo:hi])

    @property
    def mean_key_len(self) -> float:
        return self._mean_len

    @property
    def nbytes(self) -> int:
        return self.arena.nbytes

    def dict_nbytes(self) -> int:
        """Bytes of offsets + key blob owned by this dictionary."""
        return 8 * (self.n_keys + 1) + int(self.offsets[-1]) if self.n_keys else 8

    def __len__(self) -> int:
        return self.n_keys

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Dictionary({self.name}, keys={self.n_keys}, bytes={self.dict_nbytes()})"


