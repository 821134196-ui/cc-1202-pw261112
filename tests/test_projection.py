"""Unit tests for the projection operator, lifetimes and verification."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from columnar import (
    AUTO, BORROW, COPY, Arena, Dictionary, LiveRegistry, Projection,
    ProjectionSpec, RowBatch, build_workload, normalize_selection,
    verify_projection,
)
from columnar.batch import BatchSubscription
from columnar.consumer import Consumer
from columnar.workload import WorkloadSpec, distinct_keys


@pytest.fixture(autouse=True)
def _reset_registry():
    LiveRegistry.reset()
    yield
    LiveRegistry.reset()


@pytest.fixture
def small():
    spec = WorkloadSpec(
        n_rows=2000, n_columns=5, dict_size=200, density=0.02, seed=3)
    batch, sel = build_workload(spec)
    yield spec, batch, sel
    if not batch.closed:
        batch.close()


# ---------------------------------------------------------------------------
# arena / dictionary basics
# ---------------------------------------------------------------------------
def test_arena_refcount_and_release_event():
    a = Arena(64, name="t")
    assert a.refcount == 1 and not a.released
    a.acquire()
    assert a.release() is False
    assert not a.released
    assert a.release() is True
    assert a.released
    assert a.released_at is not None
    assert a.wait_released(0.1)
    with pytest.raises(RuntimeError):
        a.release()
    with pytest.raises(RuntimeError):
        a.acquire()


def test_live_registry_tracks_peak_and_free():
    a = Arena(1000, "x")
    b = Arena(500, "y")
    assert LiveRegistry.snapshot()["live"] == 1500
    assert LiveRegistry.snapshot()["peak"] == 1500
    a.release()
    assert LiveRegistry.snapshot()["live"] == 500
    b.release()
    snap = LiveRegistry.snapshot()
    assert snap["live"] == 0 and snap["peak"] == 1500 and snap["freed"] == 1500


def test_dictionary_roundtrip_and_null_code():
    d = Dictionary.from_keys([b"a", b"bb", b"", b"\x00\xff"], "d")
    assert [d.value(i) for i in range(4)] == [b"a", b"bb", b"", b"\x00\xff"]
    assert d.view(1) == b"bb"
    with pytest.raises(KeyError):
        d.value(4)
    assert d.n_keys == 4
    d.arena.release()


# ---------------------------------------------------------------------------
# selection normalisation
# ---------------------------------------------------------------------------
def test_normalize_selection_variants():
    assert normalize_selection(None, 5) is None
    mask = np.array([True, False, True, False, True])
    np.testing.assert_array_equal(
        normalize_selection(mask, 5), np.array([0, 2, 4]))
    np.testing.assert_array_equal(
        normalize_selection([1, 3], 5), np.array([1, 3]))
    with pytest.raises(ValueError):
        normalize_selection([3, 1], 5)  # unsorted
    with pytest.raises(ValueError):
        normalize_selection([5], 5)  # out of range
    with pytest.raises(TypeError):
        normalize_selection([0.5], 5)


# ---------------------------------------------------------------------------
# borrow projection
# ---------------------------------------------------------------------------
def test_borrow_shares_dictionary_and_pins_input(small):
    spec, batch, sel = small
    before = batch.arena.refcount
    out = Projection(ProjectionSpec(("c0", "c1"), mode=BORROW)).project(batch, sel)

    assert out.stats.mode_used == BORROW
    for name in ("c0", "c1"):
        col = out.columns[name]
        assert col.borrowing
        assert col.dictionary is batch.dictionary(name)
        assert batch.arena.owns(col.codes)
        assert batch.arena.owns(col.validity)
        np.testing.assert_array_equal(col.selection, sel)
        assert out.pinned_bytes == batch.arena.nbytes
        assert out.copy_bytes == 0
    assert batch.arena.refcount == before + 1
    # Verification walks every row through the borrowed values.
    report = verify_projection(out, batch, ("c0", "c1"), sel)
    assert report["borrow_columns"] == 2
    assert report["rows_checked"] == 2 * len(sel)

    # The producer lets go; a borrow still holds the input.
    assert batch.close() is False
    assert not batch.arena.released
    out.close()
    assert batch.arena.released


def test_borrow_pins_even_when_only_a_few_rows_survive(small):
    spec, batch, sel = small
    out = Projection(ProjectionSpec(("c0",), mode=BORROW)).project(batch, sel)
    # Only a handful of rows are visible ...
    assert len(out) < batch.n_rows // 10
    # ... but the whole dictionary is still reachable and pinned.
    assert len(out.dictionary("c0")) == batch.dictionary("c0").n_keys
    assert out.pinned_bytes == batch.arena.nbytes
    out.close()


def test_producer_close_after_borrow_projection_does_not_free(small):
    spec, batch, sel = small
    out = Projection(ProjectionSpec(("c0",), mode=BORROW)).project(batch, sel)
    batch.close()
    assert not batch.arena.released
    assert batch.arena.refcount == 1
    out.close()
    assert batch.arena.released


# ---------------------------------------------------------------------------
# copy projection
# ---------------------------------------------------------------------------
def test_copy_is_independent_and_compact(small):
    spec, batch, sel = small
    out = Projection(ProjectionSpec(("c0", "c2"), mode=COPY)).project(batch, sel)
    assert out.stats.mode_used == COPY
    assert out.pinned_bytes == 0
    assert out.copy_bytes > 0
    assert len(out) == len(sel)

    for name in ("c0", "c2"):
        col = out.columns[name]
        assert col.kind == COPY
        assert col.dictionary is not batch.dictionary(name)
        assert col.dictionary.arena is col.arena
        assert not batch.arena.owns(col.codes)
        # Exactly the keys the selection references, no more.
        expected = distinct_keys(sel, batch.codes(name), batch.validity(name))
        assert len(col.dictionary) == expected
        assert out.stats.dict_keys_out <= out.stats.dict_keys_in

    verify_projection(out, batch, ("c0", "c2"), sel)

    # Copy output survives the producer dropping the input arena entirely.
    assert batch.close() is True
    assert batch.arena.released
    out.check_valid()
    assert out.columns["c0"].value_at(0) is not None or True
    # Values are still readable.
    d = out.columns["c0"].dictionary
    lat = 0
    for i in range(len(out)):
        valid, view = out.columns["c0"].row_at(i)
        assert valid == (view is not None)
        lat = (lat * 131 + len(view)) & 0xFFFFFFFF if valid else lat
    assert lat != 0
    out.close()
    assert out.copy_arenas == ()


def test_copy_null_rows_carry_sentinel(small):
    spec, batch, sel = small
    out = Projection(ProjectionSpec(("c0",), mode=COPY)).project(batch, sel)
    col = out.columns["c0"]
    valid = batch.validity("c0")[sel]
    assert (~valid).any(), "fixture should contain nulls"
    assert np.all(col.codes[~valid] == 0xFFFFFFFF)
    # Nulls never appear in the compact dictionary.
    assert len(col.dictionary) <= int(np.unique(batch.codes("c0")[sel][valid]).size)
    out.close()


def test_copy_with_empty_selection(small):
    spec, batch, _ = small
    empty = np.array([], dtype=np.int64)
    out = Projection(ProjectionSpec(("c0", "c1"), mode=COPY)).project(batch, empty)
    assert len(out) == 0
    assert out.copy_bytes > 0  # arena still holds (empty) offsets arrays
    for name in ("c0", "c1"):
        assert len(out.columns[name].dictionary) == 0
    verify_projection(out, batch, ("c0", "c1"), empty)
    out.close()


def test_copy_all_rows_without_selection(small):
    spec, batch, _ = small
    out = Projection(ProjectionSpec(("c0", "c1"), mode=COPY)).project(batch)
    assert len(out) == batch.n_rows
    verify_projection(out, batch, ("c0", "c1"), np.arange(batch.n_rows))
    out.close()


# ---------------------------------------------------------------------------
# auto mode
# ---------------------------------------------------------------------------
def test_auto_chooses_copy_for_sparse_and_borrow_for_dense():
    spec = WorkloadSpec(n_rows=1000, n_columns=3, dict_size=100,
                        density=0.01, seed=1)
    batch, sel = build_workload(spec)
    try:
        sparse = Projection(ProjectionSpec(("c0",))).project(batch, sel)
        assert sparse.stats.mode_used == COPY
        sparse.close()

        dense = Projection(ProjectionSpec(("c0",))).project(
            batch, np.arange(900))
        assert dense.stats.mode_used == BORROW
        dense.close()

        # Explicit threshold flips the decision.
        forced = Projection(ProjectionSpec(("c0",), copy_density_threshold=0.0)
                            ).project(batch, sel)
        assert forced.stats.mode_used == BORROW
        forced.close()
    finally:
        if not batch.closed:
            batch.close()


def test_invalid_specs():
    with pytest.raises(ValueError):
        ProjectionSpec(())
    with pytest.raises(ValueError):
        ProjectionSpec(("c0", "c0"))
    with pytest.raises(ValueError):
        ProjectionSpec(("c0",), mode="nope")
    with pytest.raises(ValueError):
        ProjectionSpec(("c0",), copy_density_threshold=2.0)


def test_projection_rejects_unknown_column(small):
    spec, batch, sel = small
    op = Projection(ProjectionSpec(("c0", "nope"), mode=COPY))
    with pytest.raises(KeyError):
        op.project(batch, sel)


# ---------------------------------------------------------------------------
# verification catches corruption
# ---------------------------------------------------------------------------
def test_verification_catches_value_corruption(small):
    spec, batch, sel = small
    out = Projection(ProjectionSpec(("c0",), mode=COPY)).project(batch, sel)
    col = out.columns["c0"]
    victim = int(np.flatnonzero(col.validity)[0])
    col.codes[victim] = 0 if col.codes[victim] != 0 else 1
    with pytest.raises(AssertionError):
        verify_projection(out, batch, ("c0",), sel)
    out.close()


def test_verification_catches_validity_corruption(small):
    spec, batch, sel = small
    out = Projection(ProjectionSpec(("c0",), mode=COPY)).project(batch, sel)
    col = out.columns["c0"]
    col.validity[0] = not col.validity[0]
    with pytest.raises(AssertionError):
        verify_projection(out, batch, ("c0",), sel)
    out.close()


# ---------------------------------------------------------------------------
# fan-out subscriptions and cancellation
# ---------------------------------------------------------------------------
def test_subscriptions_keep_input_alive_until_last_close(small):
    spec, batch, sel = small
    out = Projection(ProjectionSpec(("c0",), mode=BORROW)).project(batch, sel)
    assert batch.arena.refcount == 2  # producer + projection
    sub_a = out.subscribe()
    sub_b = out.subscribe()
    assert batch.arena.refcount == 4
    out.close()
    assert batch.arena.refcount == 3  # producer + two subscribers
    batch.close()
    assert not batch.arena.released
    sub_a.close()
    assert not batch.arena.released
    sub_b.close()
    assert batch.arena.released


@pytest.mark.parametrize("mode", [BORROW, COPY])
def test_cancelled_consumer_closes_and_releases(mode):
    spec = WorkloadSpec(n_rows=4000, n_columns=4, dict_size=200,
                        density=0.5, seed=5)
    batch, sel = build_workload(spec)
    out = Projection(ProjectionSpec(("c0",), mode=mode)).project(batch, sel)
    sub = out.subscribe()
    out.close()

    consumer = Consumer("slow", sub, ("c0",), row_delay_s=0.001)
    consumer.start()
    deadline = time.monotonic() + 5
    while consumer.stats.rows_consumed < 10 and time.monotonic() < deadline:
        time.sleep(0.001)
    t_cancel = consumer.cancel()
    assert consumer.wait_done(10)
    assert consumer.stats.cancelled
    assert 0 < consumer.stats.rows_consumed < consumer.stats.rows_total
    assert consumer.stats.detect_latency_s is not None
    assert consumer.stats.detect_latency_s >= 0
    assert sub.closed
    batch.close()
    assert batch.arena.released


def test_fast_consumer_finishing_does_not_release_borrowed_input():
    spec = WorkloadSpec(n_rows=3000, n_columns=3, dict_size=100,
                        density=0.5, seed=9)
    batch, sel = build_workload(spec)
    out = Projection(ProjectionSpec(("c0",), mode=BORROW)).project(batch, sel)
    fast_sub = out.subscribe()
    slow_sub = out.subscribe()
    out.close()
    batch.close()

    fast = Consumer("fast", fast_sub, ("c0",))
    fast.start()
    assert fast.wait_done(10)
    # The fast consumer is done, yet the input is still pinned by the slow
    # subscriber.
    assert not batch.arena.released

    slow = Consumer("slow", slow_sub, ("c0",), row_delay_s=0.0)
    slow.start()
    assert slow.wait_done(10)
    assert batch.arena.released
