"""Tests for alumina_feat_align shifted standardization and shock weighting."""

from __future__ import annotations

import math
import unittest

from castable_brick_rank.alumina_feat_align.service import (
    AluminaFeatureAligner,
    compute_safe_shock_weights,
    merge_zone_profiles,
)
from castable_brick_rank.lining_req_batch.contracts import RecipeCandidate


def _cand(
    recipe_id: str,
    zone_id: str,
    al_mg: float,
    shock: float,
    basicity: float,
    ccs: float,
    status: str = "active",
    is_padding: bool = False,
) -> RecipeCandidate:
    return RecipeCandidate(
        recipe_id=recipe_id,
        furnace_id="EAF-01",
        zone_id=zone_id,
        shard_id=f"shard-{zone_id}",
        campaign_ts=1739150000,
        seq_no=1,
        alumina_magnesia_ratio=al_mg,
        thermal_shock_cycles=shock,
        slag_basicity_index=basicity,
        cold_crushing_strength=ccs,
        spall_resistance_label=0.85,
        status=status,
        is_padding=is_padding,
    )


class TestAluminaFeatAlign(unittest.TestCase):
    """Verify cancellation-safe shifted moments, zero-variance guards, and shock weights."""

    def setUp(self) -> None:
        self.aligner = AluminaFeatureAligner(shock_temperature=10.0)

    def test_large_offset_shift_invariance_and_zero_variance_guard(self) -> None:
        offset = 1e9
        base_records = [
            _cand("B1", "slag_line", 1.0, 20.0, 2.0, 100.0),
            _cand("B2", "slag_line", 2.0, 30.0, 2.0, 110.0),
            _cand("B3", "slag_line", 3.0, 40.0, 2.0, 120.0),
        ]
        shifted_records = [
            _cand("S1", "slag_line", offset + 1.0, offset + 20.0, 5.0, offset + 100.0),
            _cand("S2", "slag_line", offset + 2.0, offset + 30.0, 5.0, offset + 110.0),
            _cand("S3", "slag_line", offset + 3.0, offset + 40.0, 5.0, offset + 120.0),
        ]

        rep_base = self.aligner.align_batch(base_records)
        rep_shift = self.aligner.align_batch(shifted_records)

        prof_base = rep_base.zone_profiles["slag_line"]
        prof_shift = rep_shift.zone_profiles["slag_line"]

        self.assertAlmostEqual(prof_base.stds[0], prof_shift.stds[0], places=10)
        self.assertAlmostEqual(prof_base.stds[1], prof_shift.stds[1], places=10)
        self.assertTrue(prof_base.zero_variance_mask[2])
        self.assertTrue(prof_shift.zero_variance_mask[2])
        self.assertEqual(prof_shift.stds[2], 0.0)

        for vb, vs in zip(rep_base.aligned_vectors, rep_shift.aligned_vectors):
            self.assertEqual(vb.aligned_features, vs.aligned_features)
            self.assertEqual(vs.aligned_features[2], 0.0)
            self.assertTrue(all(math.isfinite(x) for x in vs.aligned_features))

    def test_empty_zone_guard_returns_finite_zeros(self) -> None:
        records = [
            _cand("PAD-1", "tap_hole", 10.0, 30.0, 2.0, 100.0, is_padding=True),
            _cand("OLD-1", "tap_hole", 12.0, 35.0, 2.5, 110.0, status="discontinued"),
        ]
        report = self.aligner.align_batch(records, expected_zones=("tap_hole", "slag_line"))
        self.assertEqual(report.active_count, 0)
        self.assertEqual(report.empty_zones, ("slag_line", "tap_hole"))
        self.assertTrue(report.zone_profiles["tap_hole"].is_empty)
        self.assertEqual(report.zone_profiles["tap_hole"].stds, (0.0, 0.0, 0.0, 0.0))

    def test_associative_profile_merge_matches_full_zone_profile(self) -> None:
        records = [
            _cand("R1", "hearth_bottom", 1e8 + 1.5, 22.0, 2.1, 95.0),
            _cand("R2", "hearth_bottom", 1e8 + 4.5, 29.0, 2.8, 115.0),
            _cand("R3", "hearth_bottom", 1e8 + 7.5, 41.0, 3.2, 130.0),
            _cand("R4", "hearth_bottom", 1e8 + 9.5, 48.0, 3.6, 142.0),
            _cand("R5", "hearth_bottom", 1e8 + 2.5, 25.0, 2.4, 102.0),
        ]
        full = self.aligner.build_zone_profile("hearth_bottom", records)
        left = self.aligner.build_zone_profile("hearth_bottom", records[:2])
        right = self.aligner.build_zone_profile("hearth_bottom", records[2:])
        merged = merge_zone_profiles(left, right)

        self.assertEqual(merged.count, full.count)
        for dim in range(4):
            self.assertAlmostEqual(merged.means[dim], full.means[dim], places=9)
            self.assertAlmostEqual(merged.stds[dim], full.stds[dim], places=9)

    def test_extreme_thermal_shock_weights_remain_finite_and_normalized(self) -> None:
        high_weights = compute_safe_shock_weights([1200.0, 1201.0, 1199.0], temperature=1.0)
        low_weights = compute_safe_shock_weights([-1200.0, -1199.0, -1201.0], temperature=1.0)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in high_weights))
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in low_weights))
        self.assertAlmostEqual(sum(high_weights), 1.0, places=12)
        self.assertAlmostEqual(sum(low_weights), 1.0, places=12)
        self.assertGreater(high_weights[1], high_weights[0])
        self.assertGreater(low_weights[1], low_weights[0])

    def test_masked_rows_never_affect_zone_moments(self) -> None:
        clean = [
            _cand("C1", "slag_line", 8.0, 20.0, 2.2, 95.0),
            _cand("C2", "slag_line", 12.0, 40.0, 3.0, 125.0),
        ]
        noisy = clean + [
            _cand("__PAD__", "slag_line", 1e6, 1e6, 1e6, 1e6, is_padding=True),
            _cand("RET-1", "slag_line", -1e6, -1e6, -1e6, -1e6, status="discontinued"),
        ]
        rep_clean = self.aligner.align_batch(clean)
        rep_noisy = self.aligner.align_batch(noisy)
        self.assertEqual(rep_clean.zone_profiles["slag_line"], rep_noisy.zone_profiles["slag_line"])
        self.assertEqual(rep_clean.aligned_vectors, rep_noisy.aligned_vectors)

    def test_single_item_zone_triggers_zero_variance_safely(self) -> None:
        solo = [_cand("SOLO-1", "tuyere_ring", 13.4, 44.0, 3.1, 134.0)]
        report = self.aligner.align_batch(solo)
        self.assertEqual(report.zero_variance_zones, ("tuyere_ring",))
        self.assertEqual(report.aligned_vectors[0].aligned_features, (0.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(report.aligned_vectors[0].thermal_shock_weight, 1.0, places=12)

    def test_merge_different_zones_raises_value_error(self) -> None:
        p1 = self.aligner.build_zone_profile("slag_line", [_cand("A", "slag_line", 10, 30, 2, 100)])
        p2 = self.aligner.build_zone_profile("tap_hole", [_cand("B", "tap_hole", 11, 31, 2, 101)])
        with self.assertRaises(ValueError):
            merge_zone_profiles(p1, p2)


if __name__ == "__main__":
    unittest.main()
