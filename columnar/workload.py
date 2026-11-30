"""Synthetic wide dictionary-encoded row groups.

The generator builds one *wide* row group: many columns, each with a large
dictionary (tens of thousands of keys), a *head-heavy* Zipf-like code
distribution and a configurable null rate.

That shape is deliberate.  A small random sample of rows touches only a few
hundred of the dictionary's keys (code usage is concentrated in a "head"),
yet a borrow projection still pins the dictionary's *entire* key blob.  So
"few rows survive the filter" does not mean "little memory is needed" unless
the projection copies what survived.

The build is *streaming*: per-column data is generated and written straight
into the row group's arena, so the Python-side peak stays close to the
arena's own size.  That matters for the benchmark, which compares RSS across
projection modes and must not be dominated by generator temporaries.

Determinism: every parameter is explicit and every random draw uses a seeded
``numpy.random.Generator``.  Each (column, purpose) pair gets its own child
stream from a ``SeedSequence``, so changing one dimension never reshuffles
the values of another.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arena import Arena
from .batch import RowBatch
from .dictionary import Dictionary

_KEY_FILL = ord("x")  # filler byte after each key's 8-byte unique prefix
_KEY_PREFIX = 8


@dataclass(frozen=True)
class WorkloadSpec:
    n_rows: int = 200_000
    n_columns: int = 32
    dict_size: int = 20_000
    mean_key_len: float = 16.0
    null_rate: float = 0.02
    density: float = 0.005  # fraction of rows surviving the filter
    head_fraction: float = 0.9  # share of rows drawn from the key "head"
    head_keys: int = 64  # how many keys form the head
    seed: int = 0
    selection_kind: str = "random"  # "random" | "contiguous"

    def validate(self) -> None:
        if self.n_rows < 1:
            raise ValueError("n_rows must be positive")
        if self.n_columns < 1:
            raise ValueError("n_columns must be positive")
        if self.dict_size < 2:
            raise ValueError("dict_size must be >= 2")
        if not 0.0 <= self.null_rate < 1.0:
            raise ValueError("null_rate must be in [0, 1)")
        if not 0.0 < self.density <= 1.0:
            raise ValueError("density must be in (0, 1]")
        if not 0.0 <= self.head_fraction <= 1.0:
            raise ValueError("head_fraction must be in [0, 1]")
        if not 1 <= self.head_keys <= self.dict_size:
            raise ValueError("head_keys must be in [1, dict_size]")
        if self.mean_key_len < _KEY_PREFIX + 1:
            raise ValueError(
                f"mean_key_len must be >= {_KEY_PREFIX + 1} "
                "(the first bytes are a unique key prefix)")
        if self.selection_kind not in ("random", "contiguous"):
            raise ValueError("selection_kind must be 'random' or 'contiguous'")


def key_lengths(
    dict_size: int, mean_len: float, rng: np.random.Generator
) -> np.ndarray:
    """Per-key byte lengths, at least ``_KEY_PREFIX + 1`` each."""
    lo = max(_KEY_PREFIX + 1, int(mean_len * 0.5))
    hi = max(lo + 1, int(mean_len * 1.5) + 1)
    return rng.integers(lo, hi, size=dict_size, dtype=np.int64)


def write_key_prefixes(data: np.ndarray, offsets: np.ndarray) -> None:
    """Stamp each key's 8-byte big-endian index at the start of its slot.

    The keys are unique by construction; the rest of each slot is the filler
    byte.  No Python ``bytes`` objects are created.
    """
    n = len(offsets) - 1
    if n == 0:
        return
    prefix = np.arange(n, dtype=">u8").view(np.uint8).reshape(n, _KEY_PREFIX)
    pos = offsets[:-1, None] + np.arange(_KEY_PREFIX)[None, :]
    data[pos] = prefix


def make_codes(
    n_rows: int,
    dict_size: int,
    head_fraction: float,
    head_keys: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Head-heavy Zipf-like codes."""
    in_head = rng.random(n_rows) < head_fraction
    head = rng.integers(0, head_keys, size=n_rows)
    tail = rng.integers(head_keys if head_keys < dict_size else 0,
                        dict_size, size=n_rows)
    return np.where(in_head, head, tail).astype(np.uint32)


def make_validity(
    n_rows: int, null_rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Bernoulli validity bitmap (True = non-null)."""
    return rng.random(n_rows) >= null_rate


def make_selection(
    n_rows: int, density: float, kind: str, rng: np.random.Generator
) -> np.ndarray:
    """Sorted, unique ``int64`` row indices for the filter selection."""
    k = max(1, min(n_rows, int(round(n_rows * density))))
    if kind == "contiguous":
        start = int(rng.integers(0, n_rows - k + 1))
        return np.arange(start, start + k, dtype=np.int64)
    sel = rng.choice(n_rows, size=k, replace=False)
    sel.sort()
    return sel.astype(np.int64)


def build_workload(spec: WorkloadSpec) -> tuple[RowBatch, np.ndarray]:
    """Build the wide row group and its filter selection.

    Returns ``(batch, selection)`` where ``selection`` is the sorted ``int64``
    index array of surviving rows.
    """
    spec.validate()
    children = np.random.SeedSequence(spec.seed).spawn(
        spec.n_columns * 3 + 1)
    # Purpose-major child streams: lengths, codes, validity, then selection.
    length_rngs = children[: spec.n_columns]
    code_rngs = children[spec.n_columns: 2 * spec.n_columns]
    valid_rngs = children[2 * spec.n_columns: 3 * spec.n_columns]
    sel_rng = np.random.default_rng(children[-1])

    # Pass 1: sizes only (length arrays are tiny and kept for pass 2).
    lengths: list[np.ndarray] = []
    for c in range(spec.n_columns):
        lengths.append(
            key_lengths(spec.dict_size, spec.mean_key_len,
                        np.random.default_rng(length_rngs[c])))
    data_bytes = [int(lens.sum()) for lens in lengths]
    offsets_bytes = spec.n_columns * (spec.dict_size + 1) * 8
    codes_bytes = spec.n_columns * spec.n_rows * 4
    validity_bytes = spec.n_columns * spec.n_rows
    arena = Arena(
        offsets_bytes + sum(data_bytes) + codes_bytes + validity_bytes
        + 256 * spec.n_columns,
        name="wide-row-group")

    # Pass 2: stream each column into the arena.
    batch = RowBatch(spec.n_rows, arena)
    for c in range(spec.n_columns):
        lens = lengths[c]
        n_keys = spec.dict_size
        offsets = arena.alloc(8 * (n_keys + 1), np.int64, n_keys + 1)
        offsets[0] = 0
        np.cumsum(lens, out=offsets[1:])
        data = arena.alloc(data_bytes[c], np.uint8, data_bytes[c])
        data[:] = _KEY_FILL
        write_key_prefixes(data, offsets)
        d = Dictionary(f"c{c}", arena, offsets, data, n_keys)

        codes = make_codes(
            spec.n_rows, n_keys, spec.head_fraction, spec.head_keys,
            np.random.default_rng(code_rngs[c]))
        valid = make_validity(
            spec.n_rows, spec.null_rate,
            np.random.default_rng(valid_rngs[c]))
        out_codes = arena.alloc(4 * spec.n_rows, np.uint32, spec.n_rows)
        out_codes[:] = codes
        out_valid = arena.alloc(spec.n_rows, np.bool_, spec.n_rows)
        out_valid[:] = valid
        batch.add_column(f"c{c}", out_codes, out_valid, d)
        # Drop temporaries before the next column.
        del codes, valid, lens

    sel = make_selection(
        spec.n_rows, spec.density, spec.selection_kind, sel_rng)
    return batch, sel


def distinct_keys(sel: np.ndarray, codes: np.ndarray, validity: np.ndarray) -> int:
    """How many distinct non-null codes the selection references."""
    return int(np.unique(codes[sel][validity[sel]]).size)
