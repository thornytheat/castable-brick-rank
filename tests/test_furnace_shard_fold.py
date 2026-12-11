"""Tests for furnace_shard_fold fixed-scale 10^11 exact integer canonical reduction."""

from __future__ import annotations

import random
import unittest

from castable_brick_rank.alumina_feat_align.contracts import AlignedRecipeVector
from castable_brick_rank.furnace_shard_fold.contracts import (
    DEFAULT_RANK_WEIGHTS,
    SCALE_FACTOR,
    ShardFoldLedger,
)
from castable_brick_rank.furnace_shard_fold.service import (
    FurnaceShardFolder,
    from_fixed_int,
    to_fixed_int,
)


def _vec(
    recipe_id: str,
    zone_id: str,
    shard_id: str,
    feats: tuple[float, float, float, float],
    label: float = 0.85,
    weight: float = 1.0,
) -> AlignedRecipeVector:
    return AlignedRecipeVector(
        recipe_id=recipe_id,
        furnace_id="LF-01",
        zone_id=zone_id,
        shard_id=shard_id,
        campaign_ts=1739150000,
        seq_no=1,
        aligned_features=feats,
        thermal_shock_weight=0.25,
        spall_resistance_label=label,
        sample_weight=weight,
    )


class TestFurnaceShardFold(unittest.TestCase):
    """Verify exact 10^11 integer associativity, ranking stability, and retraction."""

    def setUp(self) -> None:
        self.folder = FurnaceShardFolder(scale_factor=SCALE_FACTOR)
        self.vectors = [
            _vec("R-01", "slag_line", "s1", (1.23456789123, -0.45678912345, 0.88123456789, 0.33333333333), 0.91),
            _vec("R-02", "slag_line", "s1", (-0.91234567891, 1.12345678912, -0.34567891234, 0.77777777777), 0.74),
            _vec("R-03", "impact_pad", "s2", (0.55555555555, 0.66666666666, 1.11111111111, -0.99999999999), 0.88),
            _vec("R-04", "impact_pad", "s2", (-0.12345678901, -0.87654321098, 0.24681357911, 1.41421356237), 0.62),
            _vec("R-05", "hearth_bottom", "s3", (0.71828182845, 0.31415926535, -0.57721566490, 0.27182818284), 0.83),
            _vec("R-06", "hearth_bottom", "s3", (-1.05050505051, 0.19191919192, 0.42424242424, -0.61616161616), 0.55),
        ]

    def test_fixed_scale_roundtrip_and_non_finite_guard(self) -> None:
        val = 0.12345678901
        fixed = to_fixed_int(val)
        self.assertEqual(fixed, 12_345_678_901)
        self.assertAlmostEqual(from_fixed_int(fixed), val, places=11)
        with self.assertRaises(ValueError):
            to_fixed_int(float("nan"))

    def test_order_and_batch_size_bit_exact_integer_parity(self) -> None:
        full_ledger = self.folder.fold_shard("full", self.vectors, DEFAULT_RANK_WEIGHTS)
        full_state = self.folder.merge_ledgers([full_ledger])

        single_ledgers = [
            self.folder.fold_shard(f"single-{idx}", [vec], DEFAULT_RANK_WEIGHTS)
            for idx, vec in enumerate(self.vectors)
        ]
        single_state = self.folder.merge_ledgers(single_ledgers)

        shuffled = list(self.vectors)
        random.Random(77).shuffle(shuffled)
        micro_ledgers = [
            self.folder.fold_shard(f"micro-{idx}", shuffled[idx : idx + 2], DEFAULT_RANK_WEIGHTS)
            for idx in range(0, len(shuffled), 2)
        ]
        micro_state = self.folder.merge_ledgers(list(reversed(micro_ledgers)))

        self.assertEqual(full_state.fixed_weight_sum, single_state.fixed_weight_sum)
        self.assertEqual(full_state.fixed_score_sum, single_state.fixed_score_sum)
        self.assertEqual(full_state.fixed_grad_sums, single_state.fixed_grad_sums)
        self.assertEqual(full_state.fixed_score_sum, micro_state.fixed_score_sum)
        self.assertEqual(full_state.fixed_grad_sums, micro_state.fixed_grad_sums)

    def test_exact_late_shard_retraction_leaves_zero_residual(self) -> None:
        s1 = self.folder.fold_shard("s1", self.vectors[:2], DEFAULT_RANK_WEIGHTS)
        s2 = self.folder.fold_shard("s2", self.vectors[2:4], DEFAULT_RANK_WEIGHTS)
        s3 = self.folder.fold_shard("s3", self.vectors[4:], DEFAULT_RANK_WEIGHTS)

        all_three = self.folder.merge_ledgers([s1, s2, s3])
        only_two = self.folder.merge_ledgers([s1, s3])
        retracted = self.folder.retract_shard(all_three, s2, next_epoch_id=2)

        self.assertEqual(retracted.total_items, only_two.total_items)
        self.assertEqual(retracted.fixed_weight_sum, only_two.fixed_weight_sum)
        self.assertEqual(retracted.fixed_score_sum, only_two.fixed_score_sum)
        self.assertEqual(retracted.fixed_loss_sum, only_two.fixed_loss_sum)
        self.assertEqual(retracted.fixed_grad_sums, only_two.fixed_grad_sums)
        self.assertEqual(retracted.epoch_id, 2)

    def test_zero_weight_vectors_skipped_cleanly(self) -> None:
        padded = self.vectors + [
            _vec("ZERO-W", "slag_line", "s-pad", (99.0, 99.0, 99.0, 99.0), 1.0, weight=0.0)
        ]
        l_clean = self.folder.fold_shard("clean", self.vectors, DEFAULT_RANK_WEIGHTS)
        l_pad = self.folder.fold_shard("pad", padded, DEFAULT_RANK_WEIGHTS)
        self.assertEqual(l_clean.item_count, l_pad.item_count)
        self.assertEqual(l_clean.fixed_score_sum, l_pad.fixed_score_sum)
        self.assertEqual(l_clean.fixed_grad_sums, l_pad.fixed_grad_sums)

    def test_deterministic_candidate_ranking_tie_break(self) -> None:
        tied = [
            _vec("R-B", "slag_line", "s1", (1.0, 1.0, 1.0, 1.0)),
            _vec("R-A", "slag_line", "s1", (1.0, 1.0, 1.0, 1.0)),
            _vec("R-TOP", "impact_pad", "s2", (2.0, 2.0, 2.0, 2.0)),
        ]
        ranked = self.folder.rank_candidates(tied, DEFAULT_RANK_WEIGHTS)
        self.assertEqual([r.recipe_id for r in ranked], ["R-TOP", "R-A", "R-B"])

    def test_ledger_serialization_roundtrip_exact(self) -> None:
        ledger = self.folder.fold_shard("s1", self.vectors[:3], DEFAULT_RANK_WEIGHTS, epoch_id=4)
        restored = ShardFoldLedger.from_dict(ledger.to_dict())
        self.assertEqual(ledger, restored)

    def test_retract_exceeding_items_raises_value_error(self) -> None:
        empty = self.folder.empty_state(epoch_id=0)
        s1 = self.folder.fold_shard("s1", self.vectors[:2], DEFAULT_RANK_WEIGHTS)
        with self.assertRaises(ValueError):
            self.folder.retract_shard(empty, s1)


if __name__ == "__main__":
    unittest.main()
