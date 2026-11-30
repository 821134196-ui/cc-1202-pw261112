#!/usr/bin/env python3
"""Run the borrow-vs-copy projection scenarios and print a report.

Examples
--------
::

    python -m benchmarks.run                    # default wide workload
    python -m benchmarks.run --rows 200000 --columns 32 --dict-size 20000
    python -m benchmarks.run --json out.json    # machine-readable report

The report compares a ``COPY`` projection and a ``BORROW`` projection over the
*same* wide row group and the same filter selection, each with a fast and a
slow downstream consumer, and cancels the slow consumer mid-run.  It prints:

* row-by-row verification (nulls and dictionary references),
* peak logical (arena-accounted) and physical (RSS) memory,
* when the wide input was released relative to the cancel request,
* how many rows each consumer had read when it stopped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from columnar.bench import (  # noqa: E402
    ScenarioConfig, ScenarioReport, run_scenario,
)
from columnar.workload import WorkloadSpec  # noqa: E402


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "n/a"
    sign = "-" if n < 0 else ""
    n = abs(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            if unit == "B":
                return f"{sign}{n} B"
            return f"{sign}{n:.2f} {unit}"
        n /= 1024
    return f"{sign}{n:.2f} GiB"


def _fmt_ms(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f} ms"


def _print_report(spec: WorkloadSpec, reports) -> None:
    print("=" * 78)
    print("wide row group")
    print("=" * 78)
    r0 = reports[0].workload
    print(f"  rows              : {spec.n_rows:,}")
    print(f"  columns           : {spec.n_columns}")
    print(f"  dictionary keys   : {spec.dict_size:,} per column")
    print(f"  mean key length   : {spec.mean_key_len:.1f} bytes")
    print(f"  null rate         : {spec.null_rate:.1%}")
    print(f"  rows surviving    : {r0['selected_rows']:,} "
          f"({spec.density:.2%})")
    print(f"  input arena       : {_fmt_bytes(r0['input_arena_bytes'])}")
    print()

    for rep in reports:
        p = rep.projection
        m = rep.memory
        v = rep.verification
        print("-" * 78)
        print(f"projection mode: {p['mode_used']}  ({rep.name})")
        print("-" * 78)
        print(f"  rows in / out     : {p['rows_in']:,} / {p['rows_out']:,}")
        print(f"  borrow / copy cols: {p['borrow_columns']} / {p['copy_columns']}")
        print(f"  pinned bytes      : {_fmt_bytes(m['input_arena']['pinned_bytes'])}")
        print(f"  copied bytes      : {_fmt_bytes(p['copied_bytes'])}")
        print(f"  dict keys in/out  : {p['dict_keys_in']:,} / {p['dict_keys_out']:,}")
        print(f"  projection time   : {p['seconds'] * 1e3:.2f} ms")
        print()
        print("  row-by-row verification")
        print(f"    columns checked : {v['columns']} "
              f"(borrow {v['borrow_columns']}, copy {v['copy_columns']})")
        print(f"    rows walked     : {v['rows_checked']:,}")
        print(f"    valid / null    : {v['valid_checked']:,} / {v['nulls_checked']:,}")
        print(f"    distinct keys   : {v['distinct_values']:,}")
        print()
        print("  consumers")
        print(f"    (at cancel: fast had read {rep.consumers['fast']['rows_consumed_at_cancel']:,}, "
              f"slow {rep.consumers['slow']['rows_consumed_at_cancel']:,})")
        for which in ("fast", "slow"):
            c = rep.consumers[which]
            print(f"    {which:<5}: read {c['rows_consumed']:>7,} / "
                  f"{c['rows_total']:,} rows, nulls {c['nulls']:,}, "
                  f"{c['rows_per_second']:,.0f} rows/s"
                  + (", CANCELLED" if c["cancelled"] else ""))
            if c.get("detect_latency_ms") is not None:
                print(f"           cancel detected after "
                      f"{_fmt_ms(c['detect_latency_ms'])}")
        print()
        print("  memory")
        acc = m["arena_accounting"]
        rss = m["rss"]
        ia = m["input_arena"]
        print(f"    logical peak    : {_fmt_bytes(acc['peak_live_bytes'])}")
        print(f"    logical freed   : {_fmt_bytes(acc['freed_bytes'])}")
        print(f"    logical live    : consume start "
              f"{_fmt_bytes(acc['live_at_consume_start_bytes'])} -> "
              f"producer close {_fmt_bytes(acc['live_after_producer_close_bytes'])} "
              f"-> fast done {_fmt_bytes(acc['live_after_fast_done_bytes'])} "
              f"-> end {_fmt_bytes(acc['live_at_consume_end_bytes'])}")
        print(f"    rss peak        : {_fmt_bytes(rss['peak_total_bytes'])}")
        print(f"    rss peak@consume: {_fmt_bytes(rss['peak_during_consume_bytes'])}")
        print(f"  input refs      : producer->{ia['refcount_before_producer_close']}, "
              f"after projection->{ia['refcount_after_projection']}")
        print(f"  input released  : {ia['released']} "
              f"(producer close at {ia['producer_close_at']}, "
              f"released it alone? {ia['producer_close_released_it']})")
        print(f"  released fast?  : {ia['released_after_fast_done']} "
              f"(after the fast consumer finished)")
        if ia["released_at_offset_s"] is not None:
            print(f"  released at     : +{ia['released_at_offset_s']:.3f}s "
                  f"(cancel at +{m['timeline_offsets_s']['cancel_requested']:.3f}s, "
                  f"before cancel? {ia['released_before_cancel']})")
        print(f"  cancel->release : {_fmt_ms(ia['cancel_to_release_ms'])}")
        print(f"    rss@release     : {_fmt_bytes(rss['rss_at_input_release_bytes'])} "
              f"(delta vs post-build "
              f"{_fmt_bytes(rss['rss_delta_vs_build_baseline_at_release_bytes'])})")
        print(f"    rss settled     : {_fmt_bytes(rss['rss_settled_bytes'])} "
              f"(delta vs post-build "
              f"{_fmt_bytes(rss['rss_delta_vs_build_baseline_settled_bytes'])})")
        print()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--columns", type=int, default=24)
    ap.add_argument("--dict-size", type=int, default=20_000)
    ap.add_argument("--mean-key-len", type=float, default=16.0)
    ap.add_argument("--null-rate", type=float, default=0.02)
    ap.add_argument("--density", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--project-columns", default="c0,c1,c2,c3")
    ap.add_argument("--cancel-after-rows", type=int, default=25,
                    help="rows the slow consumer reads before cancellation")
    ap.add_argument("--slow-delay", type=float, default=0.0002,
                    help="per-row sleep for the slow consumer")
    ap.add_argument("--producer-close-at",
                    choices=("early", "at_cancel", "after_fast", "after_all"),
                    default="early",
                    help="when the producer drops its reference")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--skip-borrow", action="store_true")
    ap.add_argument("--skip-copy", action="store_true")
    ap.add_argument("--in-process", action="store_true",
                    help="run both scenarios in this process (RSS is noisy)")
    ap.add_argument("--child", action="store_true",
                    help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        return _child_main()

    spec = WorkloadSpec(
        n_rows=args.rows,
        n_columns=args.columns,
        dict_size=args.dict_size,
        mean_key_len=args.mean_key_len,
        null_rate=args.null_rate,
        density=args.density,
        seed=args.seed,
    )
    cols = tuple(c.strip() for c in args.project_columns.split(",") if c.strip())
    modes = [m for m in ("copy", "borrow")
             if not (m == "copy" and args.skip_copy)
             and not (m == "borrow" and args.skip_borrow)]

    def config_for(mode: str) -> ScenarioConfig:
        return ScenarioConfig(
            name=f"{mode}-projection",
            mode=mode,
            columns=cols,
            cancel_after_rows=args.cancel_after_rows,
            slow_row_delay_s=args.slow_delay,
            producer_close_at=args.producer_close_at,
        )

    payloads = []
    if args.in_process:
        for mode in modes:
            payloads.append(run_scenario(spec, config_for(mode)).as_dict())
    else:
        for mode in modes:
            payloads.append(_run_in_child(spec, config_for(mode)))
    reports = [_rehydrate(p) for p in payloads]

    _print_report(spec, reports)
    if args.json:
        payload = {
            "workload_spec": {
                **spec.__dict__,
                "project_columns": list(cols),
            },
            "scenarios": payloads,
        }
        args.json.write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.json}")
    return 0


def _run_in_child(spec: WorkloadSpec, cfg: ScenarioConfig) -> dict:
    """Run one scenario in a fresh interpreter (clean RSS baseline)."""
    import subprocess

    request = {
        "spec": spec.__dict__,
        "config": {
            "name": cfg.name,
            "mode": cfg.mode,
            "columns": list(cfg.columns),
            "cancel_after_rows": cfg.cancel_after_rows,
            "fast_row_delay_s": cfg.fast_row_delay_s,
            "slow_row_delay_s": cfg.slow_row_delay_s,
            "join_timeout_s": cfg.join_timeout_s,
            "sample_limit": cfg.sample_limit,
            "rss_interval_s": cfg.rss_interval_s,
            "producer_close_at": cfg.producer_close_at,
            "rss_settle_s": cfg.rss_settle_s,
        },
    }
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.run", "--child"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"child scenario {cfg.name} failed")
    return json.loads(proc.stdout)


def _child_main() -> int:
    request = json.loads(sys.stdin.read())
    spec = WorkloadSpec(**request["spec"])
    cfg = ScenarioConfig(**request["config"])
    report = run_scenario(spec, cfg)
    sys.stdout.write(json.dumps(report.as_dict()))
    return 0


def _rehydrate(payload: dict) -> ScenarioReport:
    return ScenarioReport(
        name=payload["name"],
        config=ScenarioConfig(
            name=payload["name"],
            mode=payload["config"]["mode"],
            columns=tuple(payload["config"]["columns"]),
            cancel_after_rows=payload["config"]["cancel_after_rows"],
            fast_row_delay_s=payload["config"]["fast_row_delay_s"],
            slow_row_delay_s=payload["config"]["slow_row_delay_s"],
            producer_close_at=payload["config"]["producer_close_at"],
        ),
        workload=payload["workload"],
        projection=payload["projection"],
        consumers=payload["consumers"],
        memory=payload["memory"],
        verification=payload["verification"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
