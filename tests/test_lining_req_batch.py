"""Tests for lining_req_batch causal cutoff, mask isolation, and canonical ordering."""

from __future__ import annotations

from pathlib import Path
import random
import unittest

from castable_brick_rank.lining_req_batch.contracts import (
    CampaignWindowSpec,
    RecipeCandidate,
)
from castable_brick_rank.lining_req_batch.service import (
    LiningRequestBatcher,
    load_campaign_payload,
)


def _make_candidate(
    recipe_id: str,
    zone_id: str = "slag_line",
    campaign_ts: int = 1739150000,
    seq_no: int = 1,
    status: str = "active",
    is_padding: bool = False,
    al_mg: float = 10.5,
    shard_id: str = "shard-a",
) -> RecipeCandidate:
    return RecipeCandidate(
        recipe_id=recipe_id,
        furnace_id="LF-01",
        zone_id=zone_id,
        shard_id=shard_id,
        campaign_ts=campaign_ts,
        seq_no=seq_no,
        alumina_magnesia_ratio=al_mg,
        thermal_shock_cycles=32.0,
        slag_basicity_index=2.6,
        cold_crushing_strength=112.0,
        spall_resistance_label=0.84,
        status=status,
        is_padding=is_padding,
    )


class TestLiningReqBatch(unittest.TestCase):
    """Verify causal windowing, mask exclusion, and canonical slicing invariants."""

    def setUp(self) -> None:
        self.batcher = LiningRequestBatcher()

    def test_causal_campaign_cutoff_blocks_future_trials(self) -> None:
        cutoff = 1739200000
        records = [
            _make_candidate("R-PAST", campaign_ts=cutoff - 600, seq_no=1),
            _make_candidate("R-EDGE", campaign_ts=cutoff, seq_no=2),
            _make_candidate("R-FUTURE-1", campaign_ts=cutoff + 1, seq_no=3),
            _make_candidate("R-FUTURE-2", campaign_ts=cutoff + 86400, seq_no=4),
        ]
        spec = CampaignWindowSpec(window_cutoff_ts=cutoff, micro_batch_size=2)
        ordered, stats = self.batcher.filter_and_order(records, spec)
        self.assertEqual([c.recipe_id for c in ordered], ["R-EDGE", "R-PAST"])
        self.assertEqual(stats.future_rejected, 2)
        self.assertEqual(stats.active_kept, 2)

    def test_padding_and_discontinued_masks_zero_contribution(self) -> None:
        cutoff = 1739200000
        base = [
            _make_candidate("R-01", zone_id="slag_line", seq_no=1),
            _make_candidate("R-02", zone_id="impact_pad", seq_no=2),
        ]
        padded = self.batcher.build_padded_stream(
            base,
            padding_slots=5,
            discontinued_slots=3,
            cutoff_ts=cutoff,
        )
        padded.append(_make_candidate("PAD", status="active", is_padding=False, seq_no=99))
        spec = CampaignWindowSpec(window_cutoff_ts=cutoff, micro_batch_size=2)

        base_slices = self.batcher.slice_micro_batches(base, spec)
        pad_slices = self.batcher.slice_micro_batches(padded, spec)

        self.assertEqual(len(base_slices), len(pad_slices))
        self.assertEqual(base_slices[0].canonical_digest, pad_slices[0].canonical_digest)
        self.assertEqual(pad_slices[0].exclusion_stats.padding_masked, 6)
        self.assertEqual(pad_slices[0].exclusion_stats.discontinued_masked, 3)

    def test_canonical_furnace_zone_ordering_ignores_input_shuffle(self) -> None:
        cutoff = 1739200000
        records = [
            _make_candidate("R-TAP", zone_id="tap_hole", seq_no=4),
            _make_candidate("R-SLAG-B", zone_id="slag_line", seq_no=2),
            _make_candidate("R-HEARTH", zone_id="hearth_bottom", seq_no=3),
            _make_candidate("R-SLAG-A", zone_id="slag_line", seq_no=1),
            _make_candidate("R-PAD", zone_id="impact_pad", seq_no=5),
        ]
        shuffled = list(records)
        random.Random(19).shuffle(shuffled)
        spec = CampaignWindowSpec(window_cutoff_ts=cutoff, micro_batch_size=2)

        ordered_a, _ = self.batcher.filter_and_order(records, spec)
        ordered_b, _ = self.batcher.filter_and_order(shuffled, spec)
        self.assertEqual(ordered_a, ordered_b)
        self.assertEqual(
            [c.recipe_id for c in ordered_a],
            ["R-SLAG-A", "R-SLAG-B", "R-PAD", "R-HEARTH", "R-TAP"],
        )

    def test_non_finite_and_zero_weight_records_rejected(self) -> None:
        cutoff = 1739200000
        records = [
            _make_candidate("R-OK", al_mg=11.0, seq_no=1),
            _make_candidate("R-NAN", al_mg=float("nan"), seq_no=2),
            _make_candidate("R-INF", al_mg=float("inf"), seq_no=3),
            RecipeCandidate(
                recipe_id="R-ZERO-WT",
                furnace_id="LF-01",
                zone_id="slag_line",
                shard_id="shard-a",
                campaign_ts=cutoff - 10,
                seq_no=4,
                alumina_magnesia_ratio=10.0,
                thermal_shock_cycles=25.0,
                slag_basicity_index=2.2,
                cold_crushing_strength=100.0,
                sample_weight=0.0,
            ),
        ]
        spec = CampaignWindowSpec(window_cutoff_ts=cutoff)
        ordered, stats = self.batcher.filter_and_order(records, spec)
        self.assertEqual([c.recipe_id for c in ordered], ["R-OK"])
        self.assertEqual(stats.non_finite_rejected, 3)

    def test_window_start_and_allowed_zones_filtering(self) -> None:
        spec = CampaignWindowSpec(
            window_cutoff_ts=2000,
            window_start_ts=1000,
            allowed_zones=("slag_line",),
            micro_batch_size=3,
        )
        records = [
            _make_candidate("R-OLD", zone_id="slag_line", campaign_ts=999, seq_no=1),
            _make_candidate("R-ZONE-OTHER", zone_id="tap_hole", campaign_ts=1500, seq_no=2),
            _make_candidate("R-GOOD", zone_id="slag_line", campaign_ts=1500, seq_no=3),
        ]
        ordered, stats = self.batcher.filter_and_order(records, spec)
        self.assertEqual([c.recipe_id for c in ordered], ["R-GOOD"])
        self.assertEqual(stats.before_window_rejected, 1)
        self.assertEqual(stats.zone_filtered, 1)

    def test_partition_by_zone_shards_preserves_canonical_order(self) -> None:
        cutoff = 1739200000
        records = [
            _make_candidate("R-2", zone_id="slag_line", shard_id="shard-b", seq_no=2),
            _make_candidate("R-1", zone_id="slag_line", shard_id="shard-a", seq_no=1),
            _make_candidate("R-3", zone_id="impact_pad", shard_id="shard-a", seq_no=3),
        ]
        spec = CampaignWindowSpec(window_cutoff_ts=cutoff, micro_batch_size=2)
        shards, stats = self.batcher.partition_by_zone_shards(records, spec)
        self.assertEqual(stats.active_kept, 3)
        self.assertEqual(list(shards.keys()), ["shard-a", "shard-b"])
        self.assertEqual([c.recipe_id for c in shards["shard-a"]], ["R-1", "R-3"])

    def test_load_bundled_ladle_sample_file(self) -> None:
        sample = Path(__file__).resolve().parents[1] / "sample_data" / "ladle_lining_candidates.json"
        spec, records = load_campaign_payload(sample)
        ordered, stats = self.batcher.filter_and_order(records, spec)
        self.assertEqual(stats.active_kept, 4)
        self.assertEqual(stats.future_rejected, 1)
        self.assertEqual(stats.padding_masked, 1)
        self.assertEqual(stats.discontinued_masked, 1)
        self.assertEqual(len(ordered), 4)


if __name__ == "__main__":
    unittest.main()
