"""Downstream consumers that read a projected batch row by row.

Consumers are the *borrowers*: while one is running, its batch cannot be
closed, and if the batch borrows the input row group, the whole wide input
stays in memory.  Two consumers with different per-row speeds are used in the
benchmark to show that a fast reader finishing early does **not** free
anything -- the slow reader, or its cancellation, is what releases the last
reference.

Cancellation is cooperative: the consumer checks a ``threading.Event`` once
per row, finishes the row it is on, and closes its batch in a ``finally``
block.  The arena records its own ``released_at``, so the cancellation-to-
release latency is measured with a single ``time.monotonic()`` clock.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from .batch import BatchSubscription


class RowCursor:
    """Iterate one column as ``(is_valid, view)`` pairs.

    ``view`` is a zero-copy ``memoryview`` into the backing storage, or
    ``None`` when the row is null.  Borrowed columns resolve the output row
    through their selection array on every step, which is why cursors are a
    fair way to measure consumption cost.
    """

    __slots__ = ("column", "i", "n")

    def __init__(self, column):
        self.column = column
        self.i = 0
        self.n = len(column)

    def __iter__(self) -> "RowCursor":
        return self

    def __next__(self):
        if self.i >= self.n:
            raise StopIteration
        try:
            return self.column.view_at(self.i), self.column.is_valid(self.i)
        finally:
            self.i += 1

    def remaining(self) -> int:
        return self.n - self.i


@dataclass
class ConsumerStats:
    name: str = ""
    columns: tuple[str, ...] = ()
    rows_total: int = 0
    rows_consumed: int = 0
    nulls: int = 0
    bytes_seen: int = 0
    checksum: int = 0
    started_at: float = 0.0
    stopped_at: float = 0.0
    cancelled: bool = False
    cancel_requested_at: float | None = None
    detect_latency_s: float | None = None
    elapsed_s: float = 0.0

    def rows_per_second(self) -> float:
        return self.rows_consumed / self.elapsed_s if self.elapsed_s else 0.0

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "columns": list(self.columns),
            "rows_total": self.rows_total,
            "rows_consumed": self.rows_consumed,
            "nulls": self.nulls,
            "bytes_seen": self.bytes_seen,
            "checksum": self.checksum,
            "cancelled": self.cancelled,
            "detect_latency_ms": (
                None if self.detect_latency_s is None
                else self.detect_latency_s * 1e3
            ),
            "elapsed_s": self.elapsed_s,
            "rows_per_second": self.rows_per_second(),
        }


class Consumer(threading.Thread):
    """Consume a probe column's rows, then close the batch.

    The consumer owns exactly one reference to the batch: closing it is the
    consumer's last act, including on cancellation.  ``stats.stopped_at`` is
    taken *after* ``close()``, so ``stopped_at - cancel_requested_at`` is the
    full detect-and-release latency observed by the caller.
    """

    def __init__(
        self,
        name: str,
        batch: BatchSubscription,
        columns: tuple[str, ...] | None = None,
        row_delay_s: float = 0.0,
        probe_rows: int | None = None,
    ):
        super().__init__(name=name, daemon=True)
        self.consumer_name = name
        self.batch = batch
        self.columns = columns if columns is not None else batch.column_names()
        self.row_delay_s = float(row_delay_s)
        self.probe_rows = probe_rows
        self._cancel = threading.Event()
        self._done = threading.Event()
        self.stats = ConsumerStats(
            name=name,
            columns=tuple(self.columns),
            rows_total=sum(len(batch.columns[c]) for c in self.columns),
        )

    # -- control ----------------------------------------------------------
    def cancel(self) -> float:
        """Request cancellation; returns the request timestamp."""
        now = time.monotonic()
        self.stats.cancel_requested_at = now
        self._cancel.set()
        return now

    def wait_done(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    @property
    def done(self) -> bool:
        return self._done.is_set()

    # -- thread body ------------------------------------------------------
    def run(self) -> None:  # noqa: D401 - thread entry point
        st = self.stats
        st.started_at = time.monotonic()
        limit = self.probe_rows
        cancelled = False
        try:
            for name in self.columns:
                column = self.batch.columns[name]
                cursor = RowCursor(column)
                for view, valid in cursor:
                    if self._cancel.is_set():
                        cancelled = True
                        break
                    if valid:
                        st.bytes_seen += len(view)
                        st.checksum += view[0] if len(view) else 0
                    else:
                        st.nulls += 1
                    st.rows_consumed += 1
                    if limit is not None and st.rows_consumed >= limit:
                        cancelled = True
                        break
                    if self.row_delay_s:
                        time.sleep(self.row_delay_s)
                if cancelled:
                    break
        finally:
            # Drop every local view *before* closing the batch: numpy keeps
            # an array's base buffer alive, and a lingering view would keep
            # the arena's bytes mapped past the logical release.
            view = cursor = column = None
            # Releasing happens here, inside the consumer, after the last
            # row it touches.  Closing the *last* batch that borrows the
            # input is what unmaps the wide row group.
            self.batch.close()
            st.stopped_at = time.monotonic()
            st.elapsed_s = st.stopped_at - st.started_at
            if st.cancel_requested_at is not None:
                st.detect_latency_s = st.stopped_at - st.cancel_requested_at
            st.cancelled = cancelled
            self._done.set()
