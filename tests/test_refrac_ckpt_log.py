"""Tests for refrac_ckpt_log SQLite WAL locking, dedupe, retraction, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from castable_brick_rank.formula_rank_step.contracts import (
    RankOptimizerConfig,
    RankStepReceipt,
    StaleEpochError,
)
from castable_brick_rank.formula_rank_step.service import FormulaRankStepper
from castable_brick_rank.furnace_shard_fold.contracts import (
    DEFAULT_RANK_WEIGHTS,
    SCALE_FACTOR,
    ShardFoldLedger,
)
from castable_brick_rank.refrac_ckpt_log.contracts import (
    EpochConflictError,
    IdempotencyConflictError,
)
from castable_brick_rank.refrac_ckpt_log.service import (
    RefractoryCheckpointLog,
    compute_payload_digest,
)
from castable_brick_rank.spall_drift_fence.contracts import SpallHoldRecord
from castable_brick_rank.spall_drift_fence.service import SpallDriftFence


def _sample_ledger(shard_id: str, epoch_id: int, score_units: int, grad_units: int) -> ShardFoldLedger:
    return ShardFoldLedger(
        shard_id=shard_id,
        zone_id="slag_line",
        epoch_id=epoch_id,
        item_count=2,
        fixed_weight_sum=2 * SCALE_FACTOR,
        fixed_score_sum=score_units * SCALE_FACTOR,
        fixed_loss_sum=SCALE_FACTOR // 10,
        fixed_grad_sums=(grad_units * SCALE_FACTOR, 0, 0, 0),
        max_abs_grad_fixed=abs(grad_units * SCALE_FACTOR),
    )


def _sample_step(prev_epoch: int, step_no: int, next_w0: float) -> RankStepReceipt:
    return RankStepReceipt(
        prev_epoch=prev_epoch,
        next_epoch=prev_epoch + 1,
        campaign_step=step_no,
        effective_lr=0.08,
        raw_grad_norm=0.25,
        clipped_grad_norm=0.25,
        was_clipped=False,
        items_processed=2,
        micro_batches_folded=1,
        mean_gradients=(0.25, 0.0, 0.0, 0.0),
        clipped_gradients=(0.25, 0.0, 0.0, 0.0),
        prev_weights=DEFAULT_RANK_WEIGHTS,
        next_weights=(next_w0, 0.28, 0.18, 0.20),
    )


class TestRefracCkptLog(unittest.TestCase):
    """Verify WAL persistence, optimistic locking, idempotency, retraction, and rollback."""

    def setUp(self) -> None:
        self.config = RankOptimizerConfig()
        self.log = RefractoryCheckpointLog(":memory:", optimizer_config=self.config)

    def tearDown(self) -> None:
        self.log.close()

    def test_idempotent_dedupe_and_epoch_conflict_locking(self) -> None:
        digest = compute_payload_digest({"batch": "k1", "items": 2})
        ledger = _sample_ledger("s1", epoch_id=0, score_units=3, grad_units=1)
        step = _sample_step(prev_epoch=0, step_no=1, next_w0=0.32)

        first = self.log.commit_batch("batch-k1", 0, digest, step, [ledger])
        self.assertFalse(first.duplicate)
        self.assertEqual(first.epoch_id, 1)

        # Identical replay returns cached receipt without advancing epoch or double-counting.
        replay = self.log.commit_batch("batch-k1", 0, digest, step, [ledger])
        self.assertTrue(replay.duplicate)
        self.assertEqual(replay.epoch_id, 1)
        self.assertEqual(self.log.get_active_epoch().fixed_score_sum, 3 * SCALE_FACTOR)

        # Conflicting digest on same batch_key fails.
        with self.assertRaises(IdempotencyConflictError):
            self.log.commit_batch("batch-k1", 1, "different-digest", step, [ledger])

        # Stale expected_epoch fails optimistic lock check.
        with self.assertRaises(EpochConflictError) as ctx:
            self.log.commit_batch("batch-k2", 0, "digest-k2", step, [ledger])
        self.assertEqual(ctx.exception.expected_epoch, 0)
        self.assertEqual(ctx.exception.active_epoch, 1)

    def test_rollback_and_late_retraction_isolate_stale_accumulators(self) -> None:
        stepper = FormulaRankStepper(config=self.config, epoch_id=0, campaign_step=0)
        fence = SpallDriftFence(active_epoch=0)

        # Canonical step receipts produced by the same deterministic stepper the
        # recovery replay uses, so retraction rebuild must reproduce epoch 1.
        l1 = _sample_ledger("s1", epoch_id=0, score_units=4, grad_units=2)
        stepper.accumulate_ledger(l1)
        s1 = stepper.apply_accumulated_step(expected_epoch=0)
        c1 = self.log.commit_batch("b1", 0, compute_payload_digest({"b": 1}), s1, [l1])
        epoch1 = self.log.get_active_epoch()

        l2 = _sample_ledger("s2", epoch_id=1, score_units=7, grad_units=5)
        stepper.accumulate_ledger(l2)
        s2 = stepper.apply_accumulated_step(expected_epoch=1)
        c2 = self.log.commit_batch("b2", 1, compute_payload_digest({"b": 2}), s2, [l2])
        self.assertEqual(c2.epoch_id, 2)

        # Late retraction subtracts exact integer ledger b2 -> matches epoch 1 sums exactly,
        # and the rebuilt weights/campaign step equal a clean rerun over b1 only.
        ret = self.log.retract_batch("b2", reason="late_zone_sensor_fault")
        self.assertFalse(ret.already_retracted)
        self.assertEqual(ret.remaining_fixed_score_sum, epoch1.fixed_score_sum)
        self.assertEqual(ret.remaining_fixed_grad_sums, epoch1.fixed_grad_sums)
        self.assertEqual(ret.rebuilt_weights, epoch1.weights)
        self.assertEqual(ret.rebuilt_campaign_step, epoch1.campaign_step)
        rebuilt_epoch = self.log.get_active_epoch()
        self.assertEqual(rebuilt_epoch.weights, epoch1.weights)
        self.assertEqual(rebuilt_epoch.campaign_step, epoch1.campaign_step)

        # Rollback to epoch 1 mints fresh fence epoch (> ret.new_epoch) isolating stale workers.
        rb = self.log.rollback_to_epoch(c1.epoch_id, reason="restore_clean_campaign")
        self.assertGreater(rb.new_fence_epoch, ret.new_epoch)
        self.assertEqual(rb.restored_weights, epoch1.weights)
        self.assertEqual(rb.restored_campaign_step, epoch1.campaign_step)

        stepper.reset_to_checkpoint(rb.new_fence_epoch, rb.restored_weights, rb.restored_campaign_step)
        fence.sync_epoch(rb.new_fence_epoch)

        # Stale ledger carrying epoch_id=1 is rejected by both drift fence and rank stepper.
        verdict = fence.arbitrate_shards([l2])
        self.assertEqual(verdict.rejected_stale_count, 1)
        with self.assertRaises(StaleEpochError):
            stepper.accumulate_ledger(l2)

    def test_file_backed_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "refrac_wal.sqlite3"
            disk_log = RefractoryCheckpointLog(db_file)
            try:
                mode_row = disk_log._conn.execute("PRAGMA journal_mode").fetchone()  # noqa: SLF001
                self.assertIsNotNone(mode_row)
                self.assertEqual(str(mode_row[0]).lower(), "wal")
            finally:
                disk_log.close()

    def test_spall_holds_are_persisted_atomically_with_commit(self) -> None:
        hold = SpallHoldRecord(
            shard_id="shard-bad",
            zone_id="slag_line",
            epoch_id=0,
            expected_epoch=0,
            reason="spall_outlier_quarantined",
            grad_norm=15.2,
            attenuation_factor=0.0,
        )
        ledger = _sample_ledger("s-good", epoch_id=0, score_units=2, grad_units=1)
        step = _sample_step(prev_epoch=0, step_no=1, next_w0=0.33)
        res = self.log.commit_batch("b-hold", 0, "dig-hold", step, [ledger], holds=[hold])
        self.assertEqual(res.holds_recorded, 1)
        holds = self.log.list_spall_holds()
        self.assertEqual(len(holds), 1)
        self.assertEqual(holds[0]["shard_id"], "shard-bad")

    def test_retract_twice_is_idempotent(self) -> None:
        ledger = _sample_ledger("s1", epoch_id=0, score_units=5, grad_units=2)
        step = _sample_step(prev_epoch=0, step_no=1, next_w0=0.31)
        self.log.commit_batch("b-ret", 0, "dig-ret", step, [ledger])

        first = self.log.retract_batch("b-ret")
        second = self.log.retract_batch("b-ret")
        self.assertFalse(first.already_retracted)
        self.assertTrue(second.already_retracted)
        self.assertEqual(first.new_epoch, second.new_epoch)

    def test_unknown_batch_retraction_and_unknown_rollback_raise_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.log.retract_batch("non-existent-key")
        with self.assertRaises(KeyError):
            self.log.rollback_to_epoch(999)

    def test_list_epochs_returns_descending_history(self) -> None:
        for step_idx in range(3):
            ledger = _sample_ledger(f"s-{step_idx}", epoch_id=step_idx, score_units=1, grad_units=1)
            step = _sample_step(prev_epoch=step_idx, step_no=step_idx + 1, next_w0=0.33 - 0.01 * step_idx)
            self.log.commit_batch(f"b-{step_idx}", step_idx, f"dig-{step_idx}", step, [ledger])
        epochs = self.log.list_epochs(limit=10)
        self.assertEqual([e.epoch_id for e in epochs], [3, 2, 1, 0])


if __name__ == "__main__":
    unittest.main()
