"""Command-line interface for demo diagnostics, benchmarks, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Sequence

from castable_brick_rank.http_api import create_http_server
from castable_brick_rank.lining_req_batch.service import load_campaign_payload
from castable_brick_rank.pipeline import RefractoryRankingPipeline
from castable_brick_rank.recipe_reconciler.service import (
    RecipeParityReconciler,
    generate_synthetic_campaign,
)


def _default_sample_path() -> Path:
    """Locate bundled ladle lining candidate sample JSON."""
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "sample_data" / "ladle_lining_candidates.json"


def _percentile_95(latencies_ms: Sequence[float]) -> float:
    """Compute P95 latency in milliseconds from measured batch durations."""
    if not latencies_ms:
        return 0.0
    ordered = sorted(latencies_ms)
    idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return ordered[idx]


def run_demo(sample_path: Path | None = None) -> dict[str, object]:
    """Run an end-to-end refractory lining alignment and parity diagnostic."""
    target_file = sample_path or _default_sample_path()
    if target_file.is_file():
        spec, records = load_campaign_payload(target_file)
        source_name = target_file.name
    else:
        records = generate_synthetic_campaign(24, seed=9820)
        cutoff = 1740000000
        spec = None
        source_name = "synthetic_campaign"

    cutoff_ts = spec.window_cutoff_ts if spec is not None else 1740000000
    pipeline = RefractoryRankingPipeline(":memory:")
    try:
        commit_res = pipeline.commit_candidates(
            batch_key="demo-ladle-001",
            candidates=records,
            window_cutoff_ts=cutoff_ts,
            micro_batch_size=2,
        )
        reconciler = RecipeParityReconciler()
        parity = reconciler.run_parity_probe(records, cutoff_ts=cutoff_ts, micro_batch_size=2)
        return {
            "command": "demo",
            "source": source_name,
            "commit": commit_res["commit"],
            "exclusion_stats": commit_res["exclusion_stats"],
            "fence_summary": commit_res["fence_summary"],
            "top_recipes": commit_res["top_recipes"][:5],
            "parity_all_exact": parity.all_exact_match,
            "max_weight_drift": parity.max_weight_drift,
            "max_fixed_grad_diff": parity.max_fixed_grad_diff,
        }
    finally:
        pipeline.close()


def run_bench(items: int = 240, batches: int = 8) -> dict[str, object]:
    """Benchmark micro-batch alignment throughput, P95 latency, and peak memory."""
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")

    per_batch = max(1, items // batches)
    total_items = per_batch * batches
    all_records = generate_synthetic_campaign(total_items, seed=9820)
    cutoff_ts = 1740000000

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    pipeline = RefractoryRankingPipeline(":memory:")
    latencies_ms: list[float] = []
    t_start = time.perf_counter()
    try:
        for batch_idx in range(batches):
            chunk = all_records[batch_idx * per_batch : (batch_idx + 1) * per_batch]
            t0 = time.perf_counter()
            pipeline.commit_candidates(
                batch_key=f"bench-batch-{batch_idx:04d}",
                candidates=chunk,
                window_cutoff_ts=cutoff_ts,
                micro_batch_size=max(1, per_batch // 2),
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_sec = max(1e-6, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        pipeline.close()
        if not was_tracing:
            tracemalloc.stop()

    return {
        "command": "bench",
        "items": total_items,
        "batches": batches,
        "elapsed_ms": round(elapsed_sec * 1000.0, 3),
        "throughput_items_per_sec": round(total_items / elapsed_sec, 2),
        "p95_ms": round(_percentile_95(latencies_ms), 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 3),
    }


def run_fault_replay(items: int = 24) -> dict[str, object]:
    """Run six-schedule parity probe plus duplicate/stale/retraction/rollback replay."""
    records = generate_synthetic_campaign(max(8, items), seed=9820)
    reconciler = RecipeParityReconciler()
    replay = reconciler.run_fault_replay(records, cutoff_ts=1740000000)
    memory = reconciler.run_memory_probe(small_items=60, large_items=240)
    return {
        "command": "fault-replay",
        "fault_replay": replay.to_dict(),
        "memory_probe": memory.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for castable_brick_rank."""
    parser = argparse.ArgumentParser(
        prog="castable_brick_rank",
        description="Refractory castable & furnace brick recipe ranking alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    demo_p = sub.add_parser("demo", help="Run structured refractory alignment diagnostics")
    demo_p.add_argument("--sample", type=str, default="", help="Optional path to campaign JSON")

    bench_p = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and memory")
    bench_p.add_argument("--items", type=int, default=240, help="Total candidate recipes")
    bench_p.add_argument("--batches", type=int, default=8, help="Number of committed batches")

    fr_p = sub.add_parser("fault-replay", help="Run parity and fault-injection replay")
    fr_p.add_argument("--items", type=int, default=24, help="Candidate recipes for fault replay")

    srv_p = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer API")
    srv_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address")
    srv_p.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    srv_p.add_argument(
        "--db",
        type=str,
        default=os.environ.get("REFRAC_DB_PATH", ":memory:"),
        help="SQLite checkpoint database path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for python3 -m castable_brick_rank.cli."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.subcommand == "demo":
        sample = Path(args.sample) if args.sample else None
        output = run_demo(sample)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.subcommand == "bench":
        output = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.subcommand == "fault-replay":
        output = run_fault_replay(items=args.items)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.subcommand == "serve":
        pipeline = RefractoryRankingPipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    parser.error(f"unsupported subcommand: {args.subcommand}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
