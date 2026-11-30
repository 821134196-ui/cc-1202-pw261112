"""Columnar projection over a wide, dictionary-encoded row group.

A filter typically leaves very few rows, but if any downstream consumer still
borrows the input's dictionary the entire wide row group must stay resident.
This package implements a projection operator that chooses, per call, between

* ``BORROW`` -- zero-copy views over the input, pinning the whole input, and
* ``COPY``   -- a compact, self-owned batch that unpins the input,

and tools to observe the consequences: row-by-row null/dictionary
verification, downstream consumers with different speeds, cancellation, and
both logical (ref-counted) and physical (RSS) memory timelines.
"""

from .arena import Arena, LiveRegistry
from .batch import BORROW, COPY, Column, ProjectedBatch, RowBatch
from .dictionary import Dictionary, NULL_CODE
from .projection import (
    AUTO, Projection, ProjectionSpec, ProjectionStats, normalize_selection,
)
from .consumer import Consumer, ConsumerStats, RowCursor
from .verify import verify_projection
from .workload import WorkloadSpec, build_workload

__all__ = [
    "Arena", "LiveRegistry", "BORROW", "COPY", "AUTO", "Column",
    "ProjectedBatch", "RowBatch", "Dictionary", "NULL_CODE",
    "Projection", "ProjectionSpec", "ProjectionStats", "normalize_selection",
    "Consumer", "ConsumerStats", "RowCursor",
    "verify_projection", "WorkloadSpec", "build_workload",
]
