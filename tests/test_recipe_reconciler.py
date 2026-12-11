"""Tests for recipe_reconciler multi-schedule parity, fault replay, and memory probe."""

from __future__ import annotations

from pathlib import Path
import unittest

from castable_brick_rank.lining_req_batch.service import load_campaign_payload
from castable_brick_rank.recipe_reconciler.service import (
    RecipeParityReconciler,
    generate_synthetic_campaign,
)


class TestRecipeReconciler(unittest.TestCase):
    """Verify six-schedule exact parity, tracemalloc O(N) scaling, and fault replay."""

    def setUp(self) -> None:
        self.reconciler = RecipeParityReconciler()
        self.candidates = generate_synthetic_campaign(24, seed=9820, cutoff_ts=1740000000)

    def test_six_schedule_exact_parity_probe(self) -> None:
        report = self.reconciler.run_parity_probe(
            self.candidates,
            cutoff_ts=1740000000,
            micro_batch_size=3,
            shuffle_seed=101,
        )
        self.assertTrue(report.all_exact_match, msg=f"mismatches: {report.mismatches}")
        self.assertEqual(report.max_weight_drift, 0.0)
        self.assertEqual(report.max_fixed_grad_diff, 0)
        self.assertTrue(report.ranking_order_match)
        self.assertEqual(
            set(report.outcomes.keys()),
            {
                "full_batch",
                "single_item",
                "micro_batch",
                "shuffled",
                "multi_zone_shard",
                "padded_masked",
            },
        )

    def test_parity_probe_on_bundled_hearth_brick_sample(self) -> None:
        sample = Path(__file__).resolve().parents[1] / "sample_data" / "hearth_brick_candidates.json"
        spec, records = load_campaign_payload(sample)
        report = self.reconciler.run_parity_probe(records, cutoff_ts=spec.window_cutoff_ts, micro_batch_size=2)
        self.assertTrue(report.all_exact_match)
        self.assertEqual(report.outcomes["padded_masked"].active_items, 6)

    def test_memory_probe_obeys_linear_tracemalloc_bound(self) -> None:
        mem = self.reconciler.run_memory_probe(small_items=60, large_items=240)
        self.assertTrue(mem.linear_bound_ok)
        self.assertGreater(mem.peak_kb_small, 0.0)
        self.assertGreater(mem.peak_kb_large, 0.0)
        self.assertGreater(mem.bytes_per_item_large, 0.0)

    def test_fault_replay_passes_all_invariants(self) -> None:
        replay = self.reconciler.run_fault_replay(self.candidates, cutoff_ts=1740000000)
        self.assertTrue(replay.all_passed())
        self.assertTrue(replay.parity_exact)
        self.assertTrue(replay.duplicate_deduped)
        self.assertTrue(replay.stale_shard_blocked)
        self.assertTrue(replay.retraction_zero_residual)
        self.assertTrue(replay.rollback_isolated_stale_stepper)
        self.assertGreaterEqual(replay.holds_logged, 1)

    def test_synthetic_campaign_is_deterministic_for_same_seed(self) -> None:
        a = generate_synthetic_campaign(12, seed=2026)
        b = generate_synthetic_campaign(12, seed=2026)
        self.assertEqual(a, b)

    def test_parity_probe_different_shuffle_seeds_produce_identical_weights(self) -> None:
        r1 = self.reconciler.run_parity_probe(self.candidates, cutoff_ts=1740000000, shuffle_seed=7)
        r2 = self.reconciler.run_parity_probe(self.candidates, cutoff_ts=1740000000, shuffle_seed=99)
        self.assertEqual(
            r1.outcomes["shuffled"].next_weights,
            r2.outcomes["shuffled"].next_weights,
        )
        self.assertEqual(
            r1.outcomes["shuffled"].fixed_grad_sums,
            r2.outcomes["shuffled"].fixed_grad_sums,
        )

    def test_memory_probe_invalid_bounds_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.reconciler.run_memory_probe(small_items=100, large_items=100)


if __name__ == "__main__":
    unittest.main()
