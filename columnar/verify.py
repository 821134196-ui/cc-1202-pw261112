"""Row-by-row verification of a projection against its source row group.

Two things are checked for every output row, without trusting the operator's
own bookkeeping:

* **nullness** -- the output's validity must equal the source validity at the
  mapped source row; for ``COPY`` null rows must also carry the explicit
  ``NULL_CODE`` sentinel.
* **dictionary reference** -- the value bytes must equal the source value for
  the source code at that row.  For ``BORROW`` the output must reference the
  *same* dictionary object and the *same* code/validity arrays; for ``COPY``
  the output must reference only its own compact dictionary, whose keys are
  exactly the distinct non-null source codes in the selection.
"""

from __future__ import annotations

import numpy as np

from .batch import BORROW, COPY, Column, ProjectedBatch, RowBatch
from .dictionary import NULL_CODE
from .projection import normalize_selection


def verify_projection(
    out: ProjectedBatch,
    src: RowBatch,
    columns: tuple[str, ...],
    selection=None,
    sample_limit: int | None = None,
) -> dict:
    """Verify ``out`` row by row; raises ``AssertionError`` on any mismatch.

    Returns a small summary used by the demo report.
    """
    idx = normalize_selection(selection, src.n_rows)
    if idx is None:
        idx = np.arange(src.n_rows, dtype=np.int64)
    if len(idx) != len(out):
        raise AssertionError(
            f"output row count {len(out)} != selection {len(idx)}")
    if src.n_rows and len(idx) and int(idx[-1]) >= src.n_rows:
        raise AssertionError("selection exceeds source rows")

    report = {
        "rows_checked": 0,
        "nulls_checked": 0,
        "valid_checked": 0,
        "columns": 0,
        "borrow_columns": 0,
        "copy_columns": 0,
        "distinct_values": 0,
        "sample_limit": sample_limit,
    }

    for name in columns:
        col = out.columns[name]
        src_codes = src.codes(name)
        src_valid = src.validity(name)
        src_dict = src.dictionary(name)
        _check_structure(col, src, src_dict, idx)

        expected_codes = src_codes[idx]
        expected_valid = src_valid[idx]
        if col.kind == BORROW:
            np.testing.assert_array_equal(
                col.selection, idx, err_msg=f"{name}: selection differs")
            np.testing.assert_array_equal(
                col.codes, src_codes, err_msg=f"{name}: codes not borrowed")
            np.testing.assert_array_equal(
                col.validity, src_valid,
                err_msg=f"{name}: validity not borrowed")
            report["borrow_columns"] += 1
        else:
            np.testing.assert_array_equal(
                col.validity, expected_valid,
                err_msg=f"{name}: copied validity differs")
            null_codes = col.codes[~expected_valid]
            if len(null_codes):
                if not np.all(null_codes == NULL_CODE):
                    raise AssertionError(
                        f"{name}: null rows do not carry NULL_CODE")
            # Keys in the compact dictionary must be exactly the distinct
            # valid codes referenced by the selection.
            unique_src = np.unique(expected_codes[expected_valid])
            compact_keys = [
                col.dictionary.value(k) for k in range(len(col.dictionary))
            ]
            expected_keys = [src_dict.value(int(c)) for c in unique_src]
            if compact_keys != expected_keys:
                raise AssertionError(
                    f"{name}: compact dictionary keys differ from source "
                    f"({len(compact_keys)} vs {len(expected_keys)})")
            if len(set(compact_keys)) != len(compact_keys):
                raise AssertionError(f"{name}: compact dictionary has duplicates")
            report["distinct_values"] += len(compact_keys)
            report["copy_columns"] += 1

        checked = 0
        for i in range(len(out)):
            if sample_limit is not None and checked >= sample_limit:
                break
            valid, view = col.row_at(i)
            src_row = int(idx[i])
            exp_valid = bool(src_valid[src_row])
            if valid != exp_valid:
                raise AssertionError(
                    f"{name}[{i}]: validity {valid} != expected {exp_valid}")
            if not valid:
                if view is not None:
                    raise AssertionError(f"{name}[{i}]: null row has a value")
                report["nulls_checked"] += 1
            else:
                expected_bytes = src_dict.value(int(src_codes[src_row]))
                actual = bytes(view)
                if actual != expected_bytes:
                    raise AssertionError(
                        f"{name}[{i}]: value {actual!r} != "
                        f"{expected_bytes!r}")
                report["valid_checked"] += 1
            checked += 1
        report["rows_checked"] += checked
        report["columns"] += 1

    return report


def _check_structure(
    col: Column, src: RowBatch, src_dict, idx: np.ndarray
) -> None:
    """Dictionary/arena reference checks that do not need row values."""
    name = col.name
    if col.kind == BORROW:
        if col.dictionary is not src_dict:
            raise AssertionError(
                f"{name}: borrow column does not share the source dictionary")
        if col.arena is not None:
            raise AssertionError(f"{name}: borrow column owns an arena")
        if not src.arena.owns(col.codes) or not src.arena.owns(col.validity):
            raise AssertionError(
                f"{name}: borrowed arrays are not views of the source arena")
    elif col.kind == COPY:
        if col.dictionary is src_dict:
            raise AssertionError(
                f"{name}: copy column still references the source dictionary")
        if col.arena is None or not col.arena.owns(col.codes):
            raise AssertionError(f"{name}: copied codes not in copy arena")
        if not col.arena.owns(col.validity):
            raise AssertionError(f"{name}: copied validity not in copy arena")
        if col.dictionary.arena is not col.arena:
            raise AssertionError(
                f"{name}: compact dictionary not in copy arena")
        if src.arena.owns(col.codes) or src.arena.owns(col.validity):
            raise AssertionError(f"{name}: copy column aliases source memory")
        if col.dictionary.arena is src_dict.arena:
            raise AssertionError(
                f"{name}: compact dictionary aliases the source arena")
    else:
        raise AssertionError(f"{name}: unknown column kind {col.kind!r}")


