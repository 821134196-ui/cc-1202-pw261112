"""Two-speed downstream comparison with mid-run cancellation.

A scenario builds one wide row group, runs a projection, and hands the
resulting columns to two downstream subscriptions started together:

* the **fast** consumer walks its columns once with no delay;
* the **slow** consumer sleeps a few hundred microseconds per row.  The
  harness cancels it only after its cursor has advanced past row 0, which
  exercises the cooperative cancellation path.

Reference counts tell the whole story:

* A ``COPY`` projection is independent.  It adds no reference to the wide row
  group, so dropping the producer's batch frees it immediately -- while both
  consumers are still reading their private copies.
* A ``BORROW`` projection adds a reference, and each subscription adds one
  more.  The wide row group cannot be freed until the **last** subscriber
  closes; a fast reader finishing early frees nothing.

The scenario walks every output row to count nulls and check dictionary
references, records logical arena bytes and RSS through ``/proc/self/status``
during each phase, and stamps the arena's own ``released_at`` so that the
cancellation-to-release latency uses a single ``time.monotonic()`` clock.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .arena import LiveRegistry
from .consumer import Consumer
from .mem import RSSSampler, peak_rss_bytes, rss_bytes
from .projection import Projection, ProjectionSpec
from .verify import verify_projection
from .workload import WorkloadSpec, build_workload, distinct_keys


@dataclass
class ScenarioConfig:
    name: str = "scenario"
    mode: str = "auto"
    columns: tuple[str, ...] = ("c0", "c1", "c2", "c3")
    cancel_after_rows: int = 25  # rows the slow consumer reads before cancel
    fast_row_delay_s: float = 0.0
    slow_row_delay_s: float = 0.0002
    join_timeout_s: float = 120.0
    sample_limit: int = 0  # 0 = verify every output row in every column
    rss_interval_s: float = 0.002
    # When the producer drops its reference to the wide row group:
    # "early"     -- right after handing output to downstream, before cancel;
    # "at_cancel" -- the instant the slow consumer is cancelled;
    # "after_fast"-- once the fast consumer has finished, before the slow one;
    # "after_all" -- only when everyone is done.
    producer_close_at: str = "early"
    # After the input is released, wait this long before the final RSS
    # sample so the allocator can hand pages back to the OS.
    rss_settle_s: float = 0.03

    def __post_init__(self):
        if self.producer_close_at not in (
                "early", "at_cancel", "after_fast", "after_all"):
            raise ValueError(f"bad producer_close_at {self.producer_close_at!r}")


@dataclass
class ScenarioReport:
    name: str
    config: ScenarioConfig
    workload: dict
    projection: dict
    consumers: dict
    memory: dict
    verification: dict

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "config": {
                "mode": self.config.mode,
                "columns": list(self.config.columns),
                "cancel_after_rows": self.config.cancel_after_rows,
                "fast_row_delay_s": self.config.fast_row_delay_s,
                "slow_row_delay_s": self.config.slow_row_delay_s,
                "producer_close_at": self.config.producer_close_at,
            },
            "workload": self.workload,
            "projection": self.projection,
            "consumers": self.consumers,
            "memory": self.memory,
            "verification": self.verification,
        }


def run_scenario(spec: WorkloadSpec, cfg: ScenarioConfig) -> ScenarioReport:
    """Run one projection + two-consumer scenario end to end.

    Designed to run in a *fresh process* per scenario: RSS is process-wide
    and allocator caches from an earlier scenario otherwise dominate the
    signal.  ``benchmarks/run.py`` spawns one child per mode for that reason.
    """
    import gc

    gc.collect()
    LiveRegistry.reset()
    sampler = RSSSampler(cfg.rss_interval_s)
    sampler.start()
    timeline = sampler.timeline
    batch = None
    projected = None
    try:
        # RSS baseline is taken once the wide row group exists: that removes
        # the (identical) build cost from every scenario and leaves only the
        # effect being compared.
        marks: dict[str, float] = {}

        # -- build --------------------------------------------------------
        marks["build_start"] = sampler.now_offset()
        batch, sel = build_workload(spec)
        marks["build_end"] = sampler.now_offset()
        gc.collect()
        base_rss = rss_bytes()

        # -- projection ---------------------------------------------------
        proj = Projection(ProjectionSpec(cfg.columns, mode=cfg.mode))
        marks["project_start"] = sampler.now_offset()
        projected = proj.project(batch, sel)
        marks["project_end"] = sampler.now_offset()
        input_refs_after_projection = batch.arena.refcount
        projection_stats = projected.stats.as_dict()
        pinned_bytes = projected.pinned_bytes
        copied_bytes = projected.copy_bytes

        # -- row-by-row verification -------------------------------------
        sample = cfg.sample_limit if cfg.sample_limit > 0 else None
        verification = verify_projection(
            projected, batch, cfg.columns, sel, sample_limit=sample)
        per_column = {}
        for name in cfg.columns:
            col = projected.columns[name]
            viewed = (
                col.validity[col.selection]
                if col.selection is not None else col.validity)
            per_column[name] = {
                "kind": col.kind,
                "rows": len(col),
                "nulls": int((~viewed).sum()),
                "dict_keys": len(col.dictionary),
                "dict_nbytes": col.dictionary.dict_nbytes(),
            }
        # Keys actually referenced by the selection, per column.
        needed_keys = {
            name: distinct_keys(sel, batch.codes(name), batch.validity(name))
            for name in cfg.columns
        }

        # -- hand off to two downstreams ----------------------------------
        subs = [projected.subscribe(), projected.subscribe()]
        # The coordinator's own handle is dropped once both subscribers have
        # theirs; whatever memory survives is pinned by the subscribers.
        projected.close()
        projected = None
        refs_before_producer_close = batch.arena.refcount

        fast = Consumer(
            "fast", subs[0], cfg.columns,
            row_delay_s=cfg.fast_row_delay_s)
        slow = Consumer(
            "slow", subs[1], cfg.columns,
            row_delay_s=cfg.slow_row_delay_s)

        live_at_consume_start = None
        marks["consume_start"] = sampler.now_offset()
        live_at_consume_start = LiveRegistry.snapshot()["live"]
        fast.start()
        slow.start()

        producer_close_released = None
        live_after_producer_close = None

        def close_producer() -> None:
            nonlocal producer_close_released, live_after_producer_close
            marks["producer_close"] = sampler.now_offset()
            producer_close_released = batch.close()
            live_after_producer_close = LiveRegistry.snapshot()["live"]

        # Phase A.  The producer lets go of the wide row group once its
        # work is done (here: right after handing the output to downstream),
        # *before* anyone is cancelled.  For BORROW this frees nothing --
        # every subscriber still holds the input -- and that is the headline
        # effect.  For COPY it already frees the input; a release timestamp
        # that precedes the cancel request is reported as such.
        if cfg.producer_close_at == "early":
            close_producer()

        # Phase B.  Wait until the slow consumer has actually read
        # ``cancel_after_rows`` rows, then cancel it.  Gating on rows keeps
        # the two downstream speeds comparable across runs.
        deadline = time.monotonic() + cfg.join_timeout_s
        while (slow.stats.rows_consumed < cfg.cancel_after_rows
               and not slow.done
               and time.monotonic() < deadline):
            time.sleep(0.0002)
        marks["cancel_requested"] = sampler.now_offset()
        slow_rows_at_cancel = slow.stats.rows_consumed
        fast_rows_at_cancel = fast.stats.rows_consumed
        slow.cancel()

        if cfg.producer_close_at == "at_cancel":
            close_producer()

        # Phase C.  The fast consumer finishes long before the slow one.
        # Does that free anything?  For BORROW it must not.
        fast.join(cfg.join_timeout_s)
        fast_joined = fast.done
        marks["fast_done"] = sampler.now_offset()
        released_after_fast = batch.arena.released
        live_after_fast = LiveRegistry.snapshot()["live"]

        if cfg.producer_close_at == "after_fast":
            close_producer()
        slow.wait_done(cfg.join_timeout_s)
        slow_joined = slow.done
        marks["consume_end"] = sampler.now_offset()
        live_at_end = LiveRegistry.snapshot()["live"]

        if cfg.producer_close_at == "after_all":
            close_producer()

        released_at = batch.arena.released_at
        released_offset = (
            None if released_at is None else released_at - timeline.t0)

        # -- memory -------------------------------------------------------
        peak_during_consume = timeline.peak(
            marks["consume_start"], marks["consume_end"])
        live_end = LiveRegistry.snapshot()
        # Let the allocator return pages, then take a settled RSS sample.
        time.sleep(cfg.rss_settle_s)
        timeline = sampler.stop()
        rss_at_release = (
            None if released_offset is None
            else timeline.value_at(released_offset))
        rss_settled = timeline.samples[-1][1]

        cancel_to_release_ms = None
        release_delta_vs_cancel_ms = None
        released_before_cancel = None
        if released_offset is not None:
            released_before_cancel = released_offset < marks["cancel_requested"]
            release_delta_vs_cancel_ms = (
                released_offset - marks["cancel_requested"]) * 1e3
            if released_offset >= marks["cancel_requested"]:
                cancel_to_release_ms = release_delta_vs_cancel_ms

        def consumer_view(c: Consumer, rows_at_cancel: int) -> dict:
            return {
                **c.stats.as_dict(),
                "joined": fast_joined if c is fast else slow_joined,
                "rows_consumed_at_cancel": rows_at_cancel,
                "cancelled_midrun": (
                    c.stats.cancelled
                    and c.stats.rows_consumed < c.stats.rows_total),
                "detect_latency_ms": (
                    None if c.stats.detect_latency_s is None
                    else c.stats.detect_latency_s * 1e3),
            }

        memory = {
            "arena_accounting": {
                "peak_live_bytes": live_end["peak"],
                "freed_bytes": live_end["freed"],
                "live_at_end": live_end["live"],
                "live_at_consume_start_bytes": live_at_consume_start,
                "live_after_producer_close_bytes": live_after_producer_close,
                "live_after_fast_done_bytes": live_after_fast,
                "live_at_consume_end_bytes": live_at_end,
            },
            "rss": {
                "baseline_after_build_bytes": base_rss,
                "peak_total_bytes": peak_rss_bytes(),
                "peak_during_consume_bytes": peak_during_consume,
                "rss_at_input_release_bytes": rss_at_release,
                "rss_settled_bytes": rss_settled,
                "rss_delta_vs_build_baseline_at_release_bytes": (
                    None if rss_at_release is None
                    else rss_at_release - base_rss),
                "rss_delta_vs_build_baseline_settled_bytes":
                    rss_settled - base_rss,
            },
            "input_arena": {
                "nbytes": batch.arena.nbytes,
                "refcount_after_projection": input_refs_after_projection,
                "refcount_before_producer_close": refs_before_producer_close,
                "pinned_bytes": pinned_bytes,
                "copied_bytes": copied_bytes,
                "producer_close_at": cfg.producer_close_at,
                "producer_close_released_it": bool(producer_close_released),
                "released_after_fast_done": released_after_fast,
                "released_after_slow_done": bool(
                    fast_joined and slow_joined and batch.arena.released),
                "released": batch.arena.released,
                "released_at_offset_s": released_offset,
                "released_before_cancel": released_before_cancel,
                "cancel_to_release_ms": cancel_to_release_ms,
                "release_delta_vs_cancel_ms": release_delta_vs_cancel_ms,
            },
            "timeline_offsets_s": marks,
        }

        consumers = {
            "fast": consumer_view(fast, fast_rows_at_cancel),
            "slow": {**consumer_view(slow, slow_rows_at_cancel),
                     "cancel_to_release_ms": cancel_to_release_ms},
        }

        workload = {
            "rows": spec.n_rows,
            "columns": spec.n_columns,
            "dict_size": spec.dict_size,
            "mean_key_len": spec.mean_key_len,
            "null_rate": spec.null_rate,
            "density": spec.density,
            "selected_rows": int(len(sel)),
            "selection_distinct_keys": needed_keys,
            "input_arena_bytes": batch.arena.nbytes,
        }
        return ScenarioReport(
            name=cfg.name,
            config=cfg,
            workload=workload,
            projection=projection_stats,
            consumers=consumers,
            memory=memory,
            verification={**verification, "per_column": per_column},
        )
    finally:
        if sampler.is_alive():
            sampler.stop()
        if projected is not None:
            projected.close()
        if batch is not None and not batch.closed:
            batch.close()
