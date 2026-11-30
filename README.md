# Pointwise delivery: borrow or copy on projection

A filter usually leaves only a few rows of a wide, dictionary-encoded row
group.  *Few rows* does not mean *little memory*: if a downstream consumer
still reads the input's dictionary, the whole wide row group stays resident.
This project implements a columnar projection operator that decides, per
call, between

* **BORROW** -- zero-copy views over the input; the entire input row group
  (dictionaries included) stays pinned until the last consumer is done, and
* **COPY** -- a compact, self-owned batch holding only the surviving rows and
  the dictionary keys they actually reference; the input can be released
  immediately, even before the consumers finish.

It also ships the tools to *observe* the difference: row-by-row null and
dictionary-reference verification, two downstream consumers with different
speeds, mid-run cancellation, and both logical (reference-counted) and
physical (RSS) memory timelines.

## Layout

| path | contents |
| --- | --- |
| `columnar/arena.py` | ref-counted, observable memory arena (`release_event`, `released_at`) and a process-wide live/peak byte registry |
| `columnar/dictionary.py` | immutable string dictionary bumped out of the row group's arena; compact per-selection rebuild |
| `columnar/batch.py` | wide input `RowBatch`, output `Column`/`ProjectedBatch`, `BatchSubscription` (one downstream's reference) |
| `columnar/projection.py` | the operator: selection normalisation, auto borrow/copy decision, stats |
| `columnar/consumer.py` | row cursor, slow/fast consumers, cooperative cancellation, per-consumer stats |
| `columnar/verify.py` | row-by-row validity + dictionary-reference verification |
| `columnar/workload.py` | streaming synthetic wide row group (head-heavy Zipf codes, nulls, seeded) |
| `columnar/mem.py` | RSS sampler and timeline |
| `columnar/bench.py` | two-speed scenario with cancellation and memory reporting |
| `benchmarks/run.py` | CLI; spawns one child process per mode for a clean RSS baseline |
| `tests/test_projection.py` | unit and lifetime tests |

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install numpy pytest
.venv/bin/python -m pytest tests -q
.venv/bin/python -m benchmarks.run --json out/report.json
```

The projection API itself:

```python
from columnar import Projection, ProjectionSpec, COPY, BORROW, AUTO

out = Projection(ProjectionSpec(("c0", "c1"), mode=AUTO)).project(batch, selection)
sub = out.subscribe()        # hand one reference to one downstream
out.close()                  # the coordinator's reference
sub.close()                  # the last borrower; input releases here
```

`AUTO` copies when the surviving row density is at or below
`copy_density_threshold` (default `0.5`) and borrows otherwise.

## What the benchmark shows

Default run: 200,000 rows x 24 columns, 20,000-key dictionaries per column,
0.5 % of rows survive the filter.  Two consumers read the same projected
columns; the slow one is cancelled after 60 rows.  The producer drops its
reference right after the hand-off, before the cancel.

| | COPY | BORROW |
| --- | --- | --- |
| input refs after projection | 1 (producer only) | 2 (+1 held by the output) |
| projection time | ~33 ms | ~0.1 ms |
| bytes copied | ~35 KiB | 0 |
| dictionary keys exposed | 620 (of 80,000) | 80,000 (all) |
| logical live at consume start | 34.15 MiB | 34.11 MiB |
| logical live after producer close | **35 KiB** (input already gone) | **34.11 MiB** (still pinned) |
| logical live after the fast consumer finished | 35 KiB | 34.11 MiB (unchanged) |
| logical live after cancel + last close | 0 | 0 |
| RSS at input release vs post-build | −30.5 MiB | +3.5 MiB (flat) |
| cancel -> release | n/a (released *before* the cancel) | ~0.9 ms |

The takeaway: with COPY the wide row group is gone before the slow consumer
is even cancelled; a fast reader finishing early frees nothing under BORROW,
and only the cancellation of the last borrower returns the 34 MiB.

## Semantics worth knowing

* **Borrowed columns hold no reference of their own.**  The projection's
  output (and every `BatchSubscription`) holds one reference on each source
  arena; borrowed column arrays are plain views.  A consumer must close its
  subscription -- not just stop reading -- for the input to be released.
* **Copied columns are fully independent.**  Codes, validity and a compact
  dictionary live in one fresh arena.  Null rows carry `NULL_CODE`
  (`0xFFFFFFFF`); nullness is authoritative from the validity bitmap either
  way.
* **Cancellation is cooperative** and checked once per row, so the
  cancellation-to-release latency includes finishing the current row.  It is
  measured on a single `time.monotonic()` clock: the cancel request time and
  the arena's own `released_at`.
* **RSS is process-wide.**  `benchmarks/run.py` runs each mode in its own
  child process and takes the baseline *after* the row group is built, so
  only the projection-mode effect is measured.  Logical bytes from
  `LiveRegistry` are exact and are the primary number; RSS corroborates.
* **The build is deterministic.**  Every (column, purpose) pair draws from its
  own `SeedSequence` child, so the two scenarios see byte-identical input.

## Known limits

* A full scan of the input's `n_rows` is still needed to compute the COPY
  selection's distinct keys (vectorised, ~one pass); BORROW is O(selection).
* The `COPY` path holds numpy temporaries for one column at a time
  (`codes.take`, `np.unique`); peak extra memory is bounded by the largest
  column, not the row group.
* `AUTO` uses row density only.  A production operator would also weigh
  surviving key cardinality and downstream batch size.
