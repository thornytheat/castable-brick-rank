"""Acceptance regressions for withdrawn distortion batches.

Covers the operational contract from the recovery incident:

* retracting a distorted test batch rebuilds fine-ranking weights and campaign
  steps exactly like a clean rerun over the still-valid batches;
* the rebuilt result is identical across micro-batch sizes;
* rolling back to a version that contains the withdrawn batch never resurrects
  it, while confirmed valid batches of the same version are restored;
* concurrent retract/rollback converges to the clean-rerun state;
* re-uploading a withdrawn batch under its original batch_key is explicitly
  rejected (pipeline and HTTP API, stable ``retracted_batch_key`` code);
* at the shipped stress scale (240 items / 8 batches) recovery tail latency
  and peak memory stay inside the clean-rerun envelope.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import tracemalloc
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from castable_brick_rank.http_api import RefractoryApiRouter
from castable_brick_rank.lining_req_batch.contracts import RecipeCandidate
from castable_brick_rank.pipeline import RefractoryRankingPipeline
from castable_brick_rank.recipe_reconciler.service import (
    RecipeParityReconciler,
    generate_synthetic_campaign,
)
from castable_brick_rank.refrac_ckpt_log.contracts import (
    IdempotencyConflictError,
    RetractedBatchError,
)
from castable_brick_rank.refrac_ckpt_log.service import RefractoryCheckpointLog

CUTOFF_TS = 1740000000


def build_recovery_campaign(good_per_chunk: int = 12, waste_items: int = 8):
    """Return (three valid chunks, one distorted waste batch) at fixed seed."""
    total_good = good_per_chunk * 3
    records = generate_synthetic_campaign(total_good + waste_items, seed=9820, cutoff_ts=CUTOFF_TS)
    good = records[:total_good]
    chunks = [
        good[0:good_per_chunk],
        good[good_per_chunk:2 * good_per_chunk],
        good[2 * good_per_chunk:3 * good_per_chunk],
    ]
    waste: list[RecipeCandidate] = []
    for idx in range(waste_items):
        base = records[total_good + idx]
        waste.append(
            RecipeCandidate(
                recipe_id=f"DISTORT-TEST-{idx:03d}",
                furnace_id=f"LF-{(idx % 3) + 1:02d}",
                zone_id=base.zone_id,
                shard_id=f"shard-distort-{idx % 3}",
                campaign_ts=CUTOFF_TS - 100 + idx,
                seq_no=9000 + idx,
                alumina_magnesia_ratio=120.0 + idx,
                thermal_shock_cycles=1200.0 + idx * 37,
                slag_basicity_index=9.5,
                cold_crushing_strength=5.0,
                spall_resistance_label=0.02,
                status="active",
                is_padding=False,
                sample_weight=1.0,
            )
        )
    return chunks, waste


def commit_valid_chunks(pipeline: RefractoryRankingPipeline, chunks, micro_batch_size: int) -> None:
    for idx, chunk in enumerate(chunks):
        pipeline.commit_candidates(
            f"good-{idx}", chunk, CUTOFF_TS, micro_batch_size=micro_batch_size
        )


def clean_reference_state(chunks, micro_batch_size: int):
    reference = RefractoryRankingPipeline(":memory:")
    try:
        commit_valid_chunks(reference, chunks, micro_batch_size)
        return reference.get_active_state()["active_epoch"]
    finally:
        reference.close()


class TestRetractionRecoveryParity(unittest.TestCase):
    """Withdrawn-batch recovery must equal a clean valid-batch rerun."""

    def test_retract_rebuild_matches_clean_rerun_for_every_micro_batch_size(self) -> None:
        chunks, waste = build_recovery_campaign()
        for micro_batch_size in (1, 2, 4, 8):
            with self.subTest(micro_batch_size=micro_batch_size):
                pipeline = RefractoryRankingPipeline(":memory:")
                try:
                    commit_valid_chunks(pipeline, chunks, micro_batch_size)
                    pipeline.commit_candidates(
                        "waste-distort", waste, CUTOFF_TS, micro_batch_size=micro_batch_size
                    )

                    result = pipeline.retract_batch("waste-distort", reason="distortion_test_withdrawn")
                    recovered = pipeline.get_active_state()["active_epoch"]
                    reference = clean_reference_state(chunks, micro_batch_size)

                    self.assertFalse(result["retraction"]["already_retracted"])
                    self.assertEqual(
                        result["retraction"]["rebuilt_campaign_step"],
                        reference["campaign_step"],
                    )
                    self.assertEqual(recovered["campaign_step"], reference["campaign_step"])
                    self.assertEqual(list(recovered["weights"]), list(reference["weights"]))
                    self.assertEqual(
                        recovered["fixed_weight_sum"], reference["fixed_weight_sum"]
                    )
                    self.assertEqual(
                        recovered["fixed_score_sum"], reference["fixed_score_sum"]
                    )
                    self.assertEqual(
                        list(recovered["fixed_grad_sums"]),
                        list(reference["fixed_grad_sums"]),
                    )
                finally:
                    pipeline.close()

    def test_recovered_state_is_invariant_to_micro_batch_size(self) -> None:
        chunks, waste = build_recovery_campaign()
        signatures = {}
        for micro_batch_size in (1, 3, 7, 16):
            pipeline = RefractoryRankingPipeline(":memory:")
            try:
                commit_valid_chunks(pipeline, chunks, micro_batch_size)
                pipeline.commit_candidates(
                    "waste-distort", waste, CUTOFF_TS, micro_batch_size=micro_batch_size
                )
                pipeline.retract_batch("waste-distort")
                active = pipeline.get_active_state()["active_epoch"]
                signatures[micro_batch_size] = (
                    active["campaign_step"],
                    tuple(active["weights"]),
                    active["fixed_weight_sum"],
                    active["fixed_score_sum"],
                    tuple(active["fixed_grad_sums"]),
                )
            finally:
                pipeline.close()
        baseline = signatures[1]
        for micro_batch_size, signature in signatures.items():
            with self.subTest(micro_batch_size=micro_batch_size):
                self.assertEqual(signature, baseline)

    def test_retract_receipt_carries_rebuilt_weights_and_step(self) -> None:
        chunks, waste = build_recovery_campaign()
        pipeline = RefractoryRankingPipeline(":memory:")
        try:
            commit_valid_chunks(pipeline, chunks, 2)
            pipeline.commit_candidates("waste-distort", waste, CUTOFF_TS, micro_batch_size=2)
            receipt = pipeline.retract_batch("waste-distort")["retraction"]
            active = pipeline.get_active_state()["active_epoch"]
            self.assertEqual(receipt["rebuilt_weights"], list(active["weights"]))
            self.assertEqual(receipt["rebuilt_campaign_step"], active["campaign_step"])
            self.assertEqual(receipt["retracted_items"], len(waste))
        finally:
            pipeline.close()


class TestRetractedKeyReuploadRejection(unittest.TestCase):
    """A withdrawn batch key is a permanent tombstone."""

    def setUp(self) -> None:
        self.chunks, self.waste = build_recovery_campaign()
        self.pipeline = RefractoryRankingPipeline(":memory:")
        commit_valid_chunks(self.pipeline, self.chunks, 2)
        self.pipeline.commit_candidates("waste-distort", self.waste, CUTOFF_TS, micro_batch_size=2)
        self.pipeline.retract_batch("waste-distort")
        self.router = RefractoryApiRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_pipeline_rejects_original_key_reupload(self) -> None:
        # Dedicated error, also surfaced as an idempotency/conflict failure.
        with self.assertRaises(RetractedBatchError) as ctx:
            self.pipeline.commit_candidates(
                "waste-distort", self.waste, CUTOFF_TS, micro_batch_size=2
            )
        self.assertEqual(ctx.exception.batch_key, "waste-distort")
        self.assertIsInstance(ctx.exception, IdempotencyConflictError)

        # Even a byte-identical replay must not receive the old receipt.
        with self.assertRaises(RetractedBatchError):
            self.pipeline.commit_candidates(
                "waste-distort", list(self.waste), CUTOFF_TS, micro_batch_size=2
            )

    def test_http_reupload_returns_explicit_409_error_code(self) -> None:
        body = json.dumps(
            {
                "batch_key": "waste-distort",
                "window_cutoff_ts": CUTOFF_TS,
                "micro_batch_size": 2,
                "records": [c.to_dict() for c in self.waste],
            }
        ).encode("utf-8")
        status, payload = self.router.dispatch("POST", "/api/v1/refrac/commit", body)
        self.assertEqual(status, 409)
        self.assertEqual(payload["error_code"], "retracted_batch_key")
        self.assertEqual(payload["batch_key"], "waste-distort")
        self.assertIn("retracted", payload["error"])

    def test_second_retract_is_idempotent_and_keeps_rebuilt_state(self) -> None:
        before = self.pipeline.get_active_state()["active_epoch"]
        again = self.pipeline.retract_batch("waste-distort")
        after = self.pipeline.get_active_state()["active_epoch"]
        self.assertTrue(again["retraction"]["already_retracted"])
        self.assertEqual(after["epoch_id"], before["epoch_id"])
        self.assertEqual(list(after["weights"]), list(before["weights"]))
        self.assertEqual(after["campaign_step"], before["campaign_step"])


class TestRollbackKeepsWasteExcluded(unittest.TestCase):
    """Rollback must not restore a version that contains the withdrawn batch."""

    def test_rollback_to_waste_epoch_rebuilds_valid_only_state(self) -> None:
        chunks, waste = build_recovery_campaign()
        pipeline = RefractoryRankingPipeline(":memory:")
        try:
            commit_valid_chunks(pipeline, chunks, 2)
            last_good_epoch = pipeline.get_active_state()["active_epoch"]["epoch_id"]
            pipeline.commit_candidates("waste-distort", waste, CUTOFF_TS, micro_batch_size=2)
            waste_epoch = pipeline.get_active_state()["active_epoch"]["epoch_id"]
            pipeline.retract_batch("waste-distort")

            # Target the very epoch created by the waste commit: old behavior
            # would copy its contaminated weights back into the fence.
            rb = pipeline.rollback_to_epoch(waste_epoch, reason="rollback_to_waste_version")
            active = pipeline.get_active_state()["active_epoch"]
            reference = clean_reference_state(chunks, 2)
            self.assertEqual(rb["rollback"]["restored_campaign_step"], reference["campaign_step"])
            self.assertEqual(list(active["weights"]), list(reference["weights"]))
            self.assertEqual(active["campaign_step"], reference["campaign_step"])
            waste_row = pipeline._ckpt_log._conn.execute(  # noqa: SLF001
                "SELECT retracted FROM lining_commits WHERE batch_key = ?", ("waste-distort",)
            ).fetchone()
            self.assertEqual(int(waste_row["retracted"]), 1)

            # Rolling back one more step to the last confirmed good version is
            # equally clean and keeps all three valid batches.
            pipeline.rollback_to_epoch(last_good_epoch, reason="rollback_to_last_good")
            active2 = pipeline.get_active_state()["active_epoch"]
            self.assertEqual(list(active2["weights"]), list(reference["weights"]))
            self.assertEqual(active2["campaign_step"], reference["campaign_step"])
        finally:
            pipeline.close()


class TestConcurrentRecovery(unittest.TestCase):
    """Concurrent retract/rollback/re-upload must linearize to the clean state."""

    def test_shared_pipeline_concurrent_retract_and_rollback(self) -> None:
        chunks, waste = build_recovery_campaign(good_per_chunk=10, waste_items=6)
        for round_idx in range(6):
            with self.subTest(round=round_idx):
                pipeline = RefractoryRankingPipeline(":memory:")
                try:
                    commit_valid_chunks(pipeline, chunks, 2)
                    last_good_epoch = pipeline.get_active_state()["active_epoch"]["epoch_id"]
                    pipeline.commit_candidates(
                        "waste-distort", waste, CUTOFF_TS, micro_batch_size=2
                    )
                    waste_epoch = pipeline.get_active_state()["active_epoch"]["epoch_id"]
                    barrier = threading.Barrier(5)
                    errors: list[BaseException] = []

                    def retract_worker() -> None:
                        barrier.wait()
                        pipeline.retract_batch("waste-distort", reason=f"race-{round_idx}")

                    def rollback_worker(target: int) -> None:
                        barrier.wait()
                        pipeline.rollback_to_epoch(target, reason=f"race-rb-{target}")

                    def reupload_worker() -> None:
                        barrier.wait()
                        try:
                            outcome = pipeline.commit_candidates(
                                "waste-distort", waste, CUTOFF_TS, micro_batch_size=2
                            )
                        except RetractedBatchError:
                            # Re-upload linearized after the tombstone: explicitly rejected.
                            return
                        # If this replay linearized before the retract it is the
                        # existing-key idempotent dedupe: it must never create a
                        # new commit or advance the epoch.
                        if not outcome["commit"]["duplicate"]:
                            errors.append(AssertionError("retracted key re-upload created a new commit"))

                    with ThreadPoolExecutor(max_workers=5) as pool:
                        futures = [
                            pool.submit(retract_worker),
                            pool.submit(rollback_worker, waste_epoch),
                            pool.submit(rollback_worker, waste_epoch),
                            pool.submit(rollback_worker, last_good_epoch),
                            pool.submit(reupload_worker),
                        ]
                        for future in futures:
                            future.result(timeout=30)
                    self.assertEqual(errors, [])

                    # After the concurrent round settles, the original key is
                    # permanently tombstoned and re-upload is explicitly rejected.
                    with self.assertRaises(RetractedBatchError):
                        pipeline.commit_candidates(
                            "waste-distort", waste, CUTOFF_TS, micro_batch_size=2
                        )

                    active = pipeline.get_active_state()["active_epoch"]
                    reference = clean_reference_state(chunks, 2)
                    self.assertEqual(active["campaign_step"], reference["campaign_step"])
                    self.assertEqual(list(active["weights"]), list(reference["weights"]))
                    waste_flag = pipeline._ckpt_log._conn.execute(  # noqa: SLF001
                        "SELECT retracted FROM lining_commits WHERE batch_key = ?",
                        ("waste-distort",),
                    ).fetchone()
                    self.assertEqual(int(waste_flag["retracted"]), 1)
                finally:
                    pipeline.close()

    def test_file_backed_log_concurrent_writers_stay_consistent(self) -> None:
        chunks, waste = build_recovery_campaign(good_per_chunk=8, waste_items=4)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "recovery.sqlite3"
            seed = RefractoryRankingPipeline(str(db_path))
            try:
                commit_valid_chunks(seed, chunks, 2)
                seed.commit_candidates("waste-distort", waste, CUTOFF_TS, micro_batch_size=2)
            finally:
                seed.close()

            barrier = threading.Barrier(5)
            errors: list[BaseException] = []

            def worker(idx: int) -> None:
                barrier.wait()
                log = RefractoryCheckpointLog(str(db_path))
                try:
                    if idx == 0:
                        log.retract_batch("waste-distort", reason="file-race-retract")
                    elif idx < 4:
                        log.rollback_to_epoch(4, reason=f"file-race-rb-{idx}")
                    else:
                        try:
                            log.retract_batch("waste-distort")
                        except Exception as exc:  # noqa: BLE001
                            errors.append(exc)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                finally:
                    log.close()

            with ThreadPoolExecutor(max_workers=5) as pool:
                list(pool.map(worker, range(5)))
            self.assertEqual(errors, [])

            checker = RefractoryCheckpointLog(str(db_path))
            try:
                row = checker._conn.execute(  # noqa: SLF001
                    "SELECT retracted FROM lining_commits WHERE batch_key = ?",
                    ("waste-distort",),
                ).fetchone()
                self.assertEqual(int(row["retracted"]), 1)
                with self.assertRaises(RetractedBatchError):
                    checker.commit_batch(
                        "waste-distort", 99, "digest", None, []  # type: ignore[arg-type]
                    )
                active = checker.get_active_epoch()
                self.assertEqual(len(active.weights), 4)
            finally:
                checker.close()


class TestFaultReplayReportsRecoveryInvariants(unittest.TestCase):
    def test_fault_replay_flags_rebuild_and_rejection(self) -> None:
        reconciler = RecipeParityReconciler()
        records = generate_synthetic_campaign(16, seed=9820, cutoff_ts=CUTOFF_TS)
        report = reconciler.run_fault_replay(records, cutoff_ts=CUTOFF_TS)
        self.assertTrue(report.retraction_rebuild_matches_clean_rerun)
        self.assertTrue(report.retracted_key_recommit_rejected)
        self.assertTrue(report.all_passed())


class TestRecoveryResourceEnvelope(unittest.TestCase):
    """Recovery at the shipped bench scale must not exceed the clean rerun envelope."""

    def test_recovery_latency_and_memory_within_clean_rerun(self) -> None:
        items, batches = 240, 8
        per_batch = items // batches
        records = generate_synthetic_campaign(items, seed=9820, cutoff_ts=CUTOFF_TS)
        chunks = [records[i * per_batch:(i + 1) * per_batch] for i in range(batches)]
        waste = generate_synthetic_campaign(per_batch, seed=777, cutoff_ts=CUTOFF_TS)

        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            reference = RefractoryRankingPipeline(":memory:")
            for idx, chunk in enumerate(chunks):
                reference.commit_candidates(
                    f"bench-batch-{idx:04d}", chunk, CUTOFF_TS,
                    micro_batch_size=max(1, per_batch // 2),
                )
            clean_rerun_ms = (time.perf_counter() - t0) * 1000.0
            _, clean_peak_bytes = tracemalloc.get_traced_memory()
            reference.close()

            pipeline = RefractoryRankingPipeline(":memory:")
            try:
                for idx, chunk in enumerate(chunks):
                    pipeline.commit_candidates(
                        f"bench-batch-{idx:04d}", chunk, CUTOFF_TS,
                        micro_batch_size=max(1, per_batch // 2),
                    )
                pipeline.commit_candidates(
                    "waste-distort", waste, CUTOFF_TS,
                    micro_batch_size=max(1, per_batch // 2),
                )
                tracemalloc.reset_peak()
                t0 = time.perf_counter()
                pipeline.retract_batch("waste-distort")
                recovery_ms = (time.perf_counter() - t0) * 1000.0
                _, recovery_peak_bytes = tracemalloc.get_traced_memory()

                active = pipeline.get_active_state()["active_epoch"]
                reference_state = clean_reference_state(chunks, max(1, per_batch // 2))
                self.assertEqual(active["campaign_step"], reference_state["campaign_step"])
                self.assertEqual(list(active["weights"]), list(reference_state["weights"]))
            finally:
                pipeline.close()
        finally:
            tracemalloc.stop()

        # Generous CI-safe ceilings; measured values are ~1 ms / ~15 KB versus
        # ~44 ms / ~190 KB for the clean rerun at this scale.
        self.assertLess(recovery_ms, 100.0)
        self.assertLess(recovery_peak_bytes, 512 * 1024)
        self.assertLess(recovery_ms, clean_rerun_ms * 10 + 50.0)
        self.assertLessEqual(recovery_peak_bytes, max(clean_peak_bytes, 256 * 1024))


if __name__ == "__main__":
    unittest.main()
