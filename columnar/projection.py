"""Columnar projection with a borrow-vs-copy decision.

The operator takes a wide :class:`~columnar.batch.RowBatch`, a set of columns
and a row selection (a filter result), and produces a narrow
:class:`~columnar.batch.ProjectedBatch` in one of two ways:

``BORROW``
    Output columns are views of the input's codes/validity and share the
    input dictionaries.  No bytes are copied, but the *entire* wide row group
    -- dictionaries included -- stays referenced until the last borrowed
    output is closed.  The selection indices themselves are copied (they are
    tiny compared with the row group).

``COPY``
    The selection is applied and each column is rewritten into a compact,
    self-owned format: ``codes[n_selected]``, ``validity[n_selected]`` and a
    fresh dictionary containing only the keys actually referenced.  The
    output is independent of the input, so the wide row group can be released
    as soon as the producer drops it.

``AUTO`` (default) picks ``COPY`` when the surviving row density is at or
below ``copy_density_threshold`` and ``BORROW`` otherwise.  The threshold is
the CPU/memory knob: copying a nearly-full selection costs a full pass but
saves almost nothing, while copying a sparse selection both gets cheaper and
unpins the wide row group.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .arena import Arena
from .batch import BORROW, COPY, Column, ProjectedBatch, RowBatch
from .dictionary import NULL_CODE, Dictionary

AUTO = "auto"
_MODES = (AUTO, BORROW, COPY)


def _align8(n: int) -> int:
    return (int(n) + 7) // 8 * 8


@dataclass(frozen=True)
class ProjectionSpec:
    """Which columns to project and how."""

    columns: tuple[str, ...]
    mode: str = AUTO
    copy_density_threshold: float = 0.5

    def __post_init__(self):
        columns = tuple(self.columns)
        if not columns:
            raise ValueError("project at least one column")
        if len(set(columns)) != len(columns):
            raise ValueError("duplicate column in projection")
        object.__setattr__(self, "columns", columns)
        if self.mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {self.mode!r}")
        if not 0.0 <= self.copy_density_threshold <= 1.0:
            raise ValueError("copy_density_threshold must be in [0, 1]")


@dataclass
class ProjectionStats:
    mode_requested: str = AUTO
    mode_used: str = AUTO
    rows_in: int = 0
    rows_out: int = 0
    columns: tuple[str, ...] = ()
    borrow_columns: int = 0
    copy_columns: int = 0
    input_arena_bytes: int = 0
    pinned_bytes: int = 0
    copied_bytes: int = 0
    dict_keys_in: int = 0
    dict_keys_out: int = 0
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return {
            "mode_requested": self.mode_requested,
            "mode_used": self.mode_used,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "columns": list(self.columns),
            "borrow_columns": self.borrow_columns,
            "copy_columns": self.copy_columns,
            "input_arena_bytes": self.input_arena_bytes,
            "pinned_bytes": self.pinned_bytes,
            "copied_bytes": self.copied_bytes,
            "dict_keys_in": self.dict_keys_in,
            "dict_keys_out": self.dict_keys_out,
            "seconds": self.seconds,
        }


class Projection:
    """Stateless operator; ``project`` may be called many times."""

    def __init__(self, spec: ProjectionSpec):
        self.spec = spec

    # -- public API -------------------------------------------------------
    def project(
        self, batch: RowBatch, selection: np.ndarray | None = None
    ) -> ProjectedBatch:
        if batch.closed:
            raise RuntimeError("cannot project a closed RowBatch")
        idx = normalize_selection(selection, batch.n_rows)
        n_out = batch.n_rows if idx is None else len(idx)
        for name in self.spec.columns:
            batch.codes(name)  # validates the name and that the batch is open

        t0 = time.perf_counter()
        mode = self._resolve_mode(batch.n_rows, n_out)
        if mode == BORROW:
            out = self._project_borrow(batch, idx, n_out)
        else:
            out = self._project_copy(batch, idx, n_out)
        elapsed = time.perf_counter() - t0

        stats = ProjectionStats(
            mode_requested=self.spec.mode,
            mode_used=mode,
            rows_in=batch.n_rows,
            rows_out=n_out,
            columns=self.spec.columns,
            borrow_columns=sum(c.borrowing for c in out.columns.values()),
            copy_columns=sum(not c.borrowing for c in out.columns.values()),
            input_arena_bytes=batch.arena.nbytes,
            pinned_bytes=out.pinned_bytes,
            copied_bytes=out.copy_bytes,
            dict_keys_in=sum(
                len(batch.dictionary(n)) for n in self.spec.columns),
            dict_keys_out=sum(
                len(out.columns[n].dictionary) for n in self.spec.columns),
            seconds=elapsed,
        )
        out.stats = stats
        return out

    # -- mode selection ---------------------------------------------------
    def _resolve_mode(self, n_rows: int, n_out: int) -> str:
        if self.spec.mode != AUTO:
            return self.spec.mode
        density = n_out / n_rows if n_rows else 0.0
        return COPY if density <= self.spec.copy_density_threshold else BORROW

    # -- borrow -----------------------------------------------------------
    def _project_borrow(
        self, batch: RowBatch, idx: np.ndarray | None, n_out: int
    ) -> ProjectedBatch:
        arenas = list(batch.arenas())
        for arena in arenas:
            arena.acquire()
        try:
            selection = None if idx is None else idx.copy()
            columns: dict[str, Column] = {}
            for name in self.spec.columns:
                columns[name] = Column(
                    name=name,
                    kind=BORROW,
                    codes=batch.codes(name),
                    validity=batch.validity(name),
                    dictionary=batch.dictionary(name),
                    selection=selection,
                    arena=None,
                    n_rows=n_out,
                )
            return ProjectedBatch(
                n_out, columns, source_arenas=arenas)
        except BaseException:
            # Never leak an acquire if construction fails.
            for arena in arenas:
                arena.release()
            raise

    # -- copy -------------------------------------------------------------
    def _project_copy(
        self, batch: RowBatch, idx: np.ndarray | None, n_out: int
    ) -> ProjectedBatch:
        # Plan first (pure Python/numpy temporaries), then allocate one arena
        # of exactly the required size and fill it.  Keeping every output
        # array in a single arena makes release a single operation.
        plans = []
        total = 64 * len(self.spec.columns)
        for name in self.spec.columns:
            codes = np.asarray(batch.codes(name), dtype=np.uint32)
            valid = np.asarray(batch.validity(name), dtype=bool)
            if idx is None:
                sel_codes = codes.copy()
                sel_valid = valid.copy()
            else:
                sel_codes = codes.take(idx)
                sel_valid = valid.take(idx)
            valid_codes = sel_codes[sel_valid]
            unique = np.unique(valid_codes)
            src = batch.dictionary(name)
            key_bytes = int(
                (src.offsets[unique + 1] - src.offsets[unique]).sum()
            ) if len(unique) else 0
            plans.append((name, sel_codes, sel_valid, unique, key_bytes))
            total += (
                _align8(4 * n_out) + n_out
                + _align8(8 * (len(unique) + 1)) + key_bytes
            )

        arena = Arena(total, name="projected-copy")
        columns: dict[str, Column] = {}
        try:
            for name, sel_codes, sel_valid, unique, key_bytes in plans:
                out_codes = arena.alloc(4 * n_out, np.uint32, n_out)
                out_valid = arena.alloc(n_out, np.bool_, n_out)
                out_valid[:] = sel_valid
                if n_out:
                    out_codes[:] = NULL_CODE
                    if len(unique):
                        mapped = np.searchsorted(unique, sel_codes[sel_valid])
                        out_codes[sel_valid] = mapped.astype(np.uint32)
                src = batch.dictionary(name)
                offsets = arena.alloc(
                    8 * (len(unique) + 1), np.int64, len(unique) + 1)
                offsets[0] = 0
                if len(unique):
                    lens = src.offsets[unique + 1] - src.offsets[unique]
                    np.cumsum(lens, out=offsets[1:])
                data = arena.alloc(key_bytes, np.uint8, key_bytes)
                if key_bytes:
                    starts = src.offsets[unique]
                    lens = src.offsets[unique + 1] - starts
                    out_starts = np.repeat(np.cumsum(lens) - lens, lens)
                    src_pos = np.repeat(starts, lens) + (
                        np.arange(key_bytes, dtype=np.int64) - out_starts)
                    data[:] = src.data[src_pos]
                compact = Dictionary(
                    f"{name}~compact", arena, offsets, data, len(unique))
                columns[name] = Column(
                    name=name,
                    kind=COPY,
                    codes=out_codes,
                    validity=out_valid,
                    dictionary=compact,
                    selection=None,
                    arena=arena,
                    n_rows=n_out,
                )
            return ProjectedBatch(
                n_out, columns, source_arenas=(), copy_arenas=[arena])
        except BaseException:
            arena.release()
            raise


def normalize_selection(
    selection: np.ndarray | bool | None, n_rows: int
) -> np.ndarray | None:
    """Return a sorted, unique ``int64`` index array, or None for all rows."""
    if selection is None:
        return None
    arr = np.asarray(selection)
    if arr.dtype == np.bool_:
        if arr.shape != (n_rows,):
            raise ValueError(
                f"boolean selection must have shape ({n_rows},)")
        return np.flatnonzero(arr).astype(np.int64)
    if arr.ndim != 1:
        raise ValueError("selection must be one-dimensional")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError("selection must be an integer or boolean array")
    idx = arr.astype(np.int64, copy=True)
    if len(idx):
        if idx[0] < 0 or idx[-1] >= n_rows:
            raise ValueError("selection index out of range")
        if len(idx) > 1 and not np.all(idx[1:] > idx[:-1]):
            raise ValueError("selection must be sorted and unique")
    return idx
