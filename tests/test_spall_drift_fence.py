"""Tests for spall_drift_fence outlier quarantine, extreme logits, and stale epoch rejection."""

from __future__ import annotations

import math
import unittest

from castable_brick_rank.furnace_shard_fold.contracts import (
    SCALE_FACTOR,
    ShardFoldLedger,
)
from castable_brick_rank.spall_drift_fence.contracts import FencePolicy
from castable_brick_rank.spall_drift_fence.service import (
    SpallDriftFence,
    normalize_extreme_logits,
    shard_gradient_norm,
)


def _ledger(
    shard_id: str,
    grad_x: float,
    epoch_id: int = 1,
    zone_id: str = "slag_line",
) -> ShardFoldLedger:
    return ShardFoldLedger(
        shard_id=shard_id,
        zone_id=zone_id,
        epoch_id=epoch_id,
        item_count=4,
        fixed_weight_sum=4 * SCALE_FACTOR,
        fixed_score_sum=2 * SCALE_FACTOR,
        fixed_loss_sum=SCALE_FACTOR // 4,
        fixed_grad_sums=(int(round(grad_x * 4 * SCALE_FACTOR)), 0, 0, 0),
        max_abs_grad_fixed=int(abs(round(grad_x * SCALE_FACTOR))),
    )


class TestSpallDriftFence(unittest.TestCase):
    """Verify outlier shard quarantine/attenuation, safe logits, and epoch fencing."""

    def setUp(self) -> None:
        self.policy = FencePolicy(
            attenuate_norm_cap=2.0,
            hard_quarantine_norm=6.0,
            mad_attenuate_factor=3.0,
            mad_quarantine_factor=6.0,
            min_scale_floor=0.25,
        )
        self.fence = SpallDriftFence(policy=self.policy, active_epoch=1)

    def test_extreme_logits_avoid_overflow_and_underflow(self) -> None:
        pos = normalize_extreme_logits([1200.0, 1202.0, 1198.0], temperature=1.0)
        neg = normalize_extreme_logits([-1200.0, -1198.0, -1202.0], temperature=1.0)

        self.assertTrue(math.isfinite(pos.log_partition))
        self.assertTrue(math.isfinite(neg.log_partition))
        self.assertAlmostEqual(sum(pos.weights), 1.0, places=12)
        self.assertAlmostEqual(sum(neg.weights), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in pos.weights))
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in neg.weights))
        self.assertAlmostEqual(pos.weights[1], neg.weights[1], places=12)

    def test_severe_spalling_outlier_shard_is_quarantined(self) -> None:
        ledgers = [
            _ledger("s1", 0.3),
            _ledger("s2", 0.35),
            _ledger("s3", 0.4),
            _ledger("s-outlier", 18.0),
        ]
        verdict = self.fence.arbitrate_shards(ledgers, expected_epoch=1)
        self.assertEqual(verdict.quarantined_count, 1)
        self.assertEqual(len(verdict.accepted_ledgers), 3)
        self.assertEqual(len(verdict.holds), 1)
        self.assertEqual(verdict.holds[0].shard_id, "s-outlier")
        self.assertIn("spall_outlier_quarantined", verdict.holds[0].reason)

    def test_moderate_spalling_spike_is_attenuated_deterministically(self) -> None:
        ledgers = [
            _ledger("s1", 0.4),
            _ledger("s2", 0.5),
            _ledger("s3", 0.45),
            _ledger("s-spike", 1.8),
        ]
        verdict = self.fence.arbitrate_shards(ledgers, expected_epoch=1)
        self.assertEqual(verdict.quarantined_count, 0)
        self.assertEqual(verdict.attenuated_count, 1)
        self.assertEqual(len(verdict.accepted_ledgers), 4)
        spike_decision = next(d for d in verdict.decisions if d.shard_id == "s-spike")
        self.assertEqual(spike_decision.status, "attenuated")
        self.assertLess(spike_decision.attenuation_factor, 1.0)
        self.assertIsNotNone(spike_decision.effective_ledger)
        assert spike_decision.effective_ledger is not None
        self.assertLess(shard_gradient_norm(spike_decision.effective_ledger), 1.8)

    def test_stale_epoch_shard_rejected_and_logged_to_holds(self) -> None:
        ledgers = [
            _ledger("s-fresh", 0.4, epoch_id=1),
            _ledger("s-stale", 0.4, epoch_id=0),
            _ledger("s-future", 0.4, epoch_id=3),
        ]
        verdict = self.fence.arbitrate_shards(ledgers, expected_epoch=1)
        self.assertEqual(verdict.rejected_stale_count, 2)
        self.assertEqual(len(verdict.accepted_ledgers), 1)
        self.assertEqual(verdict.accepted_ledgers[0].shard_id, "s-fresh")
        self.assertEqual(len(verdict.holds), 2)

    def test_sync_epoch_updates_fence_boundary(self) -> None:
        self.fence.sync_epoch(4)
        self.assertEqual(self.fence.active_epoch, 4)
        verdict = self.fence.arbitrate_shards([_ledger("s1", 0.3, epoch_id=1)])
        self.assertEqual(verdict.rejected_stale_count, 1)
        self.assertEqual(len(verdict.accepted_ledgers), 0)

    def test_accepted_shard_weights_sum_to_one(self) -> None:
        ledgers = [_ledger("s1", 0.2), _ledger("s2", 0.6), _ledger("s3", 0.4)]
        verdict = self.fence.arbitrate_shards(ledgers, expected_epoch=1)
        self.assertAlmostEqual(sum(verdict.shard_weights.values()), 1.0, places=12)
        self.assertGreater(verdict.shard_weights["s1"], verdict.shard_weights["s2"])

    def test_empty_and_non_finite_logits_handling(self) -> None:
        empty = normalize_extreme_logits([])
        self.assertEqual(empty.weights, ())
        with self.assertRaises(ValueError):
            normalize_extreme_logits([1.0, float("inf")])


if __name__ == "__main__":
    unittest.main()
