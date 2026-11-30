"""Input row groups and output projected batches.

Terminology
-----------
* ``RowBatch`` -- the **input**.  Wide, row-oriented, dictionary-encoded.
  Owned by its producer; all buffers and dictionaries live in one arena.
* ``Column`` -- one column of a projection's output.  It is either
  ``BORROW`` (arrays are views of the input, dictionary is the input's
  dictionary) or ``COPY`` (arrays and a compact dictionary live in a fresh
  arena owned by the batch).
* ``ProjectedBatch`` -- a narrow, immutable set of output columns.  Closing
  it releases exactly the references it holds.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .arena import Arena
from .dictionary import Dictionary

BORROW = "borrow"
COPY = "copy"


class RowBatch:
    """A wide, row-oriented input batch.

    Every column has ``codes`` (``uint32``), ``validity`` (``bool``, True =
    non-null) and a dictionary.  Codes, validity and every dictionary are
    views into ``self.arena``; the producer holds its single reference.
    """

    __slots__ = ("n_rows", "arena", "_columns", "_dicts", "_closed")

    def __init__(self, n_rows: int, arena: Arena):
        if n_rows < 0:
            raise ValueError("n_rows must be non-negative")
        self.n_rows = int(n_rows)
        self.arena = arena
        self._columns: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._dicts: dict[str, Dictionary] = {}
        self._closed = False

    # -- population (producer side) ---------------------------------------
    def add_column(
        self,
        name: str,
        codes: np.ndarray,
        validity: np.ndarray | None,
        dictionary: Dictionary,
    ) -> None:
        if self._closed:
            raise RuntimeError("RowBatch is closed")
        if name in self._columns:
            raise ValueError(f"duplicate column {name!r}")
        if dictionary.arena is not self.arena:
            raise ValueError(
                f"{name}: dictionary must live in the row group's arena")
        codes = np.ascontiguousarray(codes, dtype=np.uint32)
        if codes.shape != (self.n_rows,):
            raise ValueError(f"{name}: codes must have shape ({self.n_rows},)")
        if validity is None:
            validity = np.ones(self.n_rows, dtype=bool)
        else:
            validity = np.ascontiguousarray(validity, dtype=bool)
            if validity.shape != (self.n_rows,):
                raise ValueError(
                    f"{name}: validity must have shape ({self.n_rows},)")
        self._columns[name] = (codes, validity)
        self._dicts[name] = dictionary

    # -- access -----------------------------------------------------------
    def column_names(self) -> tuple[str, ...]:
        return tuple(self._columns)

    @property
    def n_columns(self) -> int:
        return len(self._columns)

    def codes(self, name: str) -> np.ndarray:
        self._check(name)
        return self._columns[name][0]

    def validity(self, name: str) -> np.ndarray:
        self._check(name)
        return self._columns[name][1]

    def dictionary(self, name: str) -> Dictionary:
        self._check(name)
        return self._dicts[name]

    def arenas(self) -> tuple[Arena, ...]:
        """Distinct arenas backing this batch (in this design: one)."""
        seen: list[Arena] = []
        for arena in [self.arena, *(d.arena for d in self._dicts.values())]:
            if all(arena is not a for a in seen):
                seen.append(arena)
        return tuple(seen)

    def _check(self, name: str) -> None:
        if self._closed:
            raise RuntimeError("RowBatch is closed")
        if name not in self._columns:
            raise KeyError(f"no column {name!r}")

    # -- lifetime ---------------------------------------------------------
    def close(self) -> bool:
        """Drop the producer's reference to the input arena.

        Returns True when this was the last reference (memory released).
        Dropping the batch's own views before releasing matters for *actual*
        RSS: a live numpy view keeps the underlying buffer allocated even
        after the arena's logical ref count hits zero.
        """
        if self._closed:
            return False
        self._closed = True
        self._columns.clear()
        self._dicts.clear()
        return self.arena.release()

    @property
    def closed(self) -> bool:
        return self._closed

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "closed" if self._closed else f"cols={len(self._columns)}"
        return f"RowBatch(rows={self.n_rows}, {state})"


@dataclass(frozen=True)
class Column:
    """One column of a projected batch.

    For ``BORROW`` columns ``codes``/``validity`` are the *full* input arrays
    and ``selection`` maps output row -> input row.  For ``COPY`` columns the
    selection has already been applied, so ``selection`` is None and null
    codes are set to :data:`~columnar.dictionary.NULL_CODE`.
    """

    name: str
    kind: str
    codes: np.ndarray
    validity: np.ndarray
    dictionary: Dictionary
    selection: np.ndarray | None
    arena: Arena | None  # owning arena for copies; None for borrows
    n_rows: int

    @property
    def borrowing(self) -> bool:
        return self.kind == BORROW

    def row_index(self, i: int) -> int:
        """Map output row ``i`` to the index inside ``codes``/``validity``."""
        return int(self.selection[i]) if self.selection is not None else int(i)

    def is_valid(self, i: int) -> bool:
        return bool(self.validity[self.row_index(i)])

    def view_at(self, i: int):
        """Zero-copy memoryview of row ``i``, or None when null."""
        row = self.row_index(i)
        if not self.validity[row]:
            return None
        return self.dictionary.view(int(self.codes[row]))

    def row_at(self, i: int) -> tuple[bool, memoryview | None]:
        """``(is_valid, view)`` for output row ``i``."""
        row = self.row_index(i)
        if not self.validity[row]:
            return False, None
        return True, self.dictionary.view(int(self.codes[row]))

    def value_at(self, i: int) -> bytes | None:
        view = self.view_at(i)
        return None if view is None else bytes(view)

    def __len__(self) -> int:
        return self.n_rows


class ProjectedBatch:
    """The projection's output.

    Holds one reference on every *source* arena that a borrow column needs,
    and owns every copy arena.  ``close()`` is the single release point: it
    drops both kinds of reference and then the column views themselves, so
    the last borrowed row group can actually be unmapped.
    """

    __slots__ = (
        "n_rows", "columns", "_closed", "_source_arenas", "_copy_arenas",
        "stats",
    )

    def __init__(
        self,
        n_rows: int,
        columns: dict[str, Column],
        source_arenas: Iterable[Arena] = (),
        copy_arenas: Iterable[Arena] = (),
    ):
        self.n_rows = int(n_rows)
        self.columns = columns
        self._closed = False
        self._source_arenas = list(source_arenas)
        self._copy_arenas = list(copy_arenas)
        self.stats = None

    # -- access -----------------------------------------------------------
    def __len__(self) -> int:
        return self.n_rows

    def column_names(self) -> tuple[str, ...]:
        self._check()
        return tuple(self.columns)

    def codes(self, name: str) -> np.ndarray:
        self._check()
        return self.columns[name].codes

    def validity(self, name: str) -> np.ndarray:
        self._check()
        return self.columns[name].validity

    def dictionary(self, name: str) -> Dictionary:
        self._check()
        return self.columns[name].dictionary

    @property
    def source_arenas(self) -> tuple[Arena, ...]:
        return tuple(self._source_arenas)

    @property
    def copy_arenas(self) -> tuple[Arena, ...]:
        return tuple(self._copy_arenas)

    @property
    def pinned_bytes(self) -> int:
        return sum(a.nbytes for a in self._source_arenas)

    @property
    def copy_bytes(self) -> int:
        return sum(a.nbytes for a in self._copy_arenas)

    def _check(self) -> None:
        if self._closed:
            raise RuntimeError("ProjectedBatch is closed")

    def check_valid(self) -> None:
        """Assert every dependency is still alive (debug/verification aid)."""
        self._check()
        for arena in [*self._source_arenas, *self._copy_arenas]:
            if arena.released:
                raise RuntimeError(f"backing arena {arena.name} released")
        for c in self.columns.values():
            if c.dictionary.arena.released:
                raise RuntimeError(f"{c.name}: dictionary arena released")

    # -- lifetime ---------------------------------------------------------
    def subscribe(self) -> "BatchSubscription":
        """Hand a downstream consumer its own reference to this output.

        This is the fan-out primitive: two downstream operators can read the
        same projected columns without copying, each taking one reference on
        every arena the output depends on.  Because both handles also keep
        borrowed *input* arenas alive, the wide row group survives until the
        **last** subscriber closes -- a fast reader finishing early frees
        nothing.
        """
        self._check()
        arenas = [*self._source_arenas, *self._copy_arenas]
        for arena in arenas:
            arena.acquire()
        return BatchSubscription(self.n_rows, dict(self.columns), arenas)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Release references first, then drop the views that would otherwise
        # keep the buffers mapped (numpy owns a view's base, not the arena).
        for arena in self._source_arenas:
            arena.release()
        for arena in self._copy_arenas:
            arena.release()
        self._source_arenas.clear()
        self._copy_arenas.clear()
        self.columns.clear()

    @property
    def closed(self) -> bool:
        return self._closed

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        kinds = {n: c.kind for n, c in self.columns.items()}
        state = "closed" if self._closed else f"rows={self.n_rows}"
        return f"ProjectedBatch({state}, columns={kinds})"


class BatchSubscription:
    """One downstream consumer's reference to a projected batch.

    Holds one reference on every arena the output needs.  The columns and
    arrays are shared with the producing :class:`ProjectedBatch` (and with
    other subscriptions); only the lifetime is per-subscriber.
    """

    __slots__ = ("n_rows", "columns", "_arenas", "_closed", "stats")

    def __init__(
        self, n_rows: int, columns: dict[str, Column], arenas: list[Arena]
    ):
        self.n_rows = int(n_rows)
        self.columns = columns
        self._arenas = arenas
        self._closed = False
        self.stats = None

    def __len__(self) -> int:
        return self.n_rows

    def column_names(self) -> tuple[str, ...]:
        self._check()
        return tuple(self.columns)

    def codes(self, name: str) -> np.ndarray:
        self._check()
        return self.columns[name].codes

    def validity(self, name: str) -> np.ndarray:
        self._check()
        return self.columns[name].validity

    def dictionary(self, name: str) -> Dictionary:
        self._check()
        return self.columns[name].dictionary

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for arena in self._arenas:
            arena.release()
        self._arenas = []
        self.columns = {}

    def _check(self) -> None:
        if self._closed:
            raise RuntimeError("BatchSubscription is closed")

    @property
    def closed(self) -> bool:
        return self._closed
