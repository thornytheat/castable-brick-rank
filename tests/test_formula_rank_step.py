"""Tests for formula_rank_step micro-batch accumulation, L2 norm cap, and epoch fencing."""

from __future__ import annotations

import math
import unittest

from castable_brick_rank.alumina_feat_align.contracts import AlignedRecipeVector
from castable_brick_rank.formula_rank_step.contracts import (
    RankOptimizerConfig,
    StaleEpochError,
)
from castable_brick_rank.formula_rank_step.service import (
    FormulaRankStepper,
    clip_gradient_l2,
    scheduled_learning_rate,
)
from castable_brick_rank.furnace_shard_fold.contracts import (
    SCALE_FACTOR,
    ShardFoldLedger,
)
from castable_brick_rank.furnace_shard_fold.service import FurnaceShardFolder


def _vec(recipe_id: str, feats: tuple[float, float, float, float], label: float) -> AlignedRecipeVector:
    return AlignedRecipeVector(
        recipe_id=recipe_id,
        furnace_id="LF-02",
        zone_id="slag_line",
        shard_id="shard-a",
        campaign_ts=1739150000,
        seq_no=1,
        aligned_features=feats,
        thermal_shock_weight=0.25,
        spall_resistance_label=label,
        sample_weight=1.0,
    )


class TestFormulaRankStep(unittest.TestCase):
    """Verify micro-batch gradient parity, L2 clipping, decay schedule, and fencing."""

    def setUp(self) -> None:
        self.folder = FurnaceShardFolder()
        self.cfg = RankOptimizerConfig(
            base_lr=0.1,
            min_lr=0.01,
            campaign_decay_rate=0.2,
            max_grad_norm=0.75,
            l2_weight_decay=0.002,
        )

    def test_micro_batch_matches_full_batch_with_norm_cap(self) -> None:
        vectors = [
            _vec("R1", (2.5, -1.8, 1.4, 2.2), 0.1),
            _vec("R2", (-2.1, 2.4, -1.5, 1.9), 0.95),
            _vec("R3", (3.2, 2.8, -2.2, -1.7), 0.05),
            _vec("R4", (-1.9, -2.5, 2.9, 2.6), 0.92),
        ]
        stepper_full = FormulaRankStepper(config=self.cfg, epoch_id=0, campaign_step=0)
        stepper_micro = FormulaRankStepper(config=self.cfg, epoch_id=0, campaign_step=0)

        full_ledger = self.folder.fold_shard("full", vectors, stepper_full.weights, epoch_id=0)
        stepper_full.accumulate_ledger(full_ledger)
        rec_full = stepper_full.apply_accumulated_step(expected_epoch=0)

        for idx, vec in enumerate(vectors):
            micro_ledger = self.folder.fold_shard(f"mb-{idx}", [vec], stepper_micro.weights, epoch_id=0)
            stepper_micro.accumulate_ledger(micro_ledger)
        rec_micro = stepper_micro.apply_accumulated_step(expected_epoch=0)

        self.assertEqual(rec_full.mean_gradients, rec_micro.mean_gradients)
        self.assertEqual(rec_full.clipped_gradients, rec_micro.clipped_gradients)
        self.assertEqual(rec_full.next_weights, rec_micro.next_weights)
        self.assertTrue(rec_micro.was_clipped)
        self.assertLessEqual(rec_micro.clipped_grad_norm, self.cfg.max_grad_norm + 1e-9)

    def test_l2_gradient_clipping_bounds_large_vectors(self) -> None:
        clipped, raw_norm, clipped_norm, flag = clip_gradient_l2((3.0, 4.0, 0.0, 0.0), max_norm=1.0)
        self.assertTrue(flag)
        self.assertAlmostEqual(raw_norm, 5.0, places=9)
        self.assertAlmostEqual(clipped_norm, 1.0, places=9)
        self.assertAlmostEqual(clipped[0], 0.6, places=9)
        self.assertAlmostEqual(clipped[1], 0.8, places=9)

    def test_campaign_decay_schedule_respects_min_lr_floor(self) -> None:
        lr0 = scheduled_learning_rate(0, base_lr=0.1, decay_rate=0.5, min_lr=0.02)
        lr2 = scheduled_learning_rate(2, base_lr=0.1, decay_rate=0.5, min_lr=0.02)
        lr100 = scheduled_learning_rate(100, base_lr=0.1, decay_rate=0.5, min_lr=0.02)
        self.assertAlmostEqual(lr0, 0.1, places=12)
        self.assertAlmostEqual(lr2, 0.05, places=12)
        self.assertAlmostEqual(lr100, 0.02, places=12)

    def test_stale_epoch_ledger_raises_fence_error(self) -> None:
        stepper = FormulaRankStepper(config=self.cfg, epoch_id=3, campaign_step=3)
        stale_ledger = ShardFoldLedger(
            shard_id="stale-s1",
            zone_id="slag_line",
            epoch_id=2,
            item_count=2,
            fixed_weight_sum=2 * SCALE_FACTOR,
            fixed_score_sum=SCALE_FACTOR,
            fixed_loss_sum=SCALE_FACTOR // 10,
            fixed_grad_sums=(SCALE_FACTOR // 5, 0, 0, 0),
        )
        with self.assertRaises(StaleEpochError) as ctx:
            stepper.accumulate_ledger(stale_ledger)
        self.assertEqual(ctx.exception.expected_epoch, 3)
        self.assertEqual(ctx.exception.actual_epoch, 2)

    def test_reset_to_checkpoint_clears_pending_buffer_and_advances_fence(self) -> None:
        stepper = FormulaRankStepper(config=self.cfg, epoch_id=1, campaign_step=1)
        ledger = ShardFoldLedger(
            shard_id="s1",
            zone_id="slag_line",
            epoch_id=1,
            item_count=1,
            fixed_weight_sum=SCALE_FACTOR,
            fixed_score_sum=SCALE_FACTOR,
            fixed_loss_sum=SCALE_FACTOR // 10,
            fixed_grad_sums=(SCALE_FACTOR // 2, 0, 0, 0),
        )
        stepper.accumulate_ledger(ledger)
        self.assertEqual(stepper.snapshot().total_items, 1)

        snap = stepper.reset_to_checkpoint(epoch_id=5, weights=(0.25, 0.25, 0.25, 0.25), campaign_step=2)
        self.assertEqual(snap.epoch_id, 5)
        self.assertEqual(snap.total_items, 0)
        self.assertEqual(snap.fixed_grad_sums, (0, 0, 0, 0))
        with self.assertRaises(StaleEpochError):
            stepper.accumulate_ledger(ledger)

    def test_empty_step_keeps_weights_finite_and_increments_epoch(self) -> None:
        stepper = FormulaRankStepper(config=self.cfg, epoch_id=0, campaign_step=0)
        initial = stepper.weights
        receipt = stepper.apply_accumulated_step(expected_epoch=0)
        self.assertEqual(receipt.next_weights, initial)
        self.assertEqual(receipt.next_epoch, 1)
        self.assertFalse(receipt.was_clipped)
        self.assertTrue(all(math.isfinite(w) for w in receipt.next_weights))

    def test_apply_step_with_wrong_expected_epoch_raises(self) -> None:
        stepper = FormulaRankStepper(config=self.cfg, epoch_id=2, campaign_step=2)
        with self.assertRaises(StaleEpochError):
            stepper.apply_accumulated_step(expected_epoch=1)


if __name__ == "__main__":
    unittest.main()
