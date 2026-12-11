"""Causal campaign window slicing, mask isolation, and canonical zone ordering."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from castable_brick_rank.lining_req_batch.contracts import (
    INACTIVE_STATUSES, SENTINEL_RECIPE_IDS, BatchSlice,
    CampaignWindowSpec, ExclusionStats, RecipeCandidate,
)

ZONE_PRIORITY: dict[str, int] = {
    "slag_line": 10, "impact_pad": 20, "hearth_bottom": 30,
    "tuyere_ring": 40, "tap_hole": 50, "barrel_wall": 60, "roof_delta": 70,
}


def canonical_candidate_key(candidate: RecipeCandidate) -> tuple[int, str, str, str, int, int, str]:
    """Build deterministic furnace-zone sort key independent of arrival order."""
    return (
        ZONE_PRIORITY.get(candidate.zone_id, 999),
        candidate.zone_id, candidate.furnace_id, candidate.recipe_id,
        candidate.campaign_ts, candidate.seq_no, candidate.shard_id,
    )


def _compute_canonical_digest(items: Sequence[RecipeCandidate], cutoff_ts: int) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"cutoff:{cutoff_ts}|count:{len(items)}".encode("utf-8"))
    for item in items:
        row = (
            item.zone_id, item.furnace_id, item.recipe_id, item.shard_id, item.campaign_ts, item.seq_no,
            f"{item.alumina_magnesia_ratio:.12g}", f"{item.thermal_shock_cycles:.12g}",
            f"{item.slag_basicity_index:.12g}", f"{item.cold_crushing_strength:.12g}",
            f"{item.spall_resistance_label:.12g}", f"{item.sample_weight:.12g}",
        )
        hasher.update(json.dumps(row, separators=(",", ":")).encode("utf-8"))
    return hasher.hexdigest()[:24]


def load_campaign_payload(path: str | Path) -> tuple[CampaignWindowSpec, list[RecipeCandidate]]:
    """Load refractory campaign candidate records from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    start_raw = raw.get("window_start_ts")
    spec = CampaignWindowSpec(
        window_cutoff_ts=int(raw["window_cutoff_ts"]),
        micro_batch_size=int(raw.get("micro_batch_size", 4)),
        allowed_zones=tuple(str(z) for z in raw.get("allowed_zones", ())),
        window_start_ts=int(start_raw) if start_raw is not None else None,
    )
    return spec, [RecipeCandidate.from_dict(entry) for entry in raw.get("records", ())]


class LiningRequestBatcher:
    """Enforces causal cutoffs, mask exclusion, and canonical furnace-zone ordering."""

    def evaluate_eligibility(self, candidate: RecipeCandidate, spec: CampaignWindowSpec) -> tuple[bool, str]:
        """Classify whether a candidate is active inside the causal campaign window."""
        if candidate.is_padding or candidate.recipe_id.strip() in SENTINEL_RECIPE_IDS:
            return False, "padding_masked"
        normalized_status = candidate.status.strip().lower()
        if normalized_status in INACTIVE_STATUSES or normalized_status != "active":
            return False, "discontinued_masked"
        if candidate.campaign_ts > spec.window_cutoff_ts:
            return False, "future_rejected"
        if spec.window_start_ts is not None and candidate.campaign_ts < spec.window_start_ts:
            return False, "before_window_rejected"
        if spec.allowed_zones and candidate.zone_id not in spec.allowed_zones:
            return False, "zone_filtered"
        numeric_fields = (*candidate.feature_vector(), candidate.spall_resistance_label, candidate.sample_weight)
        if not all(math.isfinite(val) for val in numeric_fields) or candidate.sample_weight <= 0.0:
            return False, "non_finite_rejected"
        return True, "active"

    def filter_and_order(
        self, candidates: Iterable[RecipeCandidate], spec: CampaignWindowSpec
    ) -> tuple[list[RecipeCandidate], ExclusionStats]:
        """Filter inactive/future records and sort active recipes canonically."""
        counts = {
            "total_received": 0, "active_kept": 0, "future_rejected": 0,
            "before_window_rejected": 0, "padding_masked": 0,
            "discontinued_masked": 0, "non_finite_rejected": 0, "zone_filtered": 0,
        }
        kept: list[RecipeCandidate] = []
        for candidate in candidates:
            counts["total_received"] += 1
            eligible, reason = self.evaluate_eligibility(candidate, spec)
            if eligible:
                kept.append(candidate)
                counts["active_kept"] += 1
            else:
                counts[reason] += 1
        kept.sort(key=canonical_candidate_key)
        return kept, ExclusionStats(**counts)

    def slice_micro_batches(
        self, candidates: Iterable[RecipeCandidate], spec: CampaignWindowSpec
    ) -> list[BatchSlice]:
        """Partition canonically ordered active candidates into deterministic micro-batches."""
        ordered, stats = self.filter_and_order(candidates, spec)
        if not ordered:
            return [
                BatchSlice(0, 1, spec.window_cutoff_ts, (), stats, {}, _compute_canonical_digest((), spec.window_cutoff_ts))
            ]
        step = spec.micro_batch_size
        chunks = [tuple(ordered[i : i + step]) for i in range(0, len(ordered), step)]
        slices: list[BatchSlice] = []
        for idx, chunk in enumerate(chunks):
            zone_counts: dict[str, int] = {}
            for item in chunk:
                zone_counts[item.zone_id] = zone_counts.get(item.zone_id, 0) + 1
            slices.append(
                BatchSlice(
                    slice_index=idx, total_slices=len(chunks), window_cutoff_ts=spec.window_cutoff_ts,
                    active_items=chunk, exclusion_stats=stats, zone_counts=zone_counts,
                    canonical_digest=_compute_canonical_digest(chunk, spec.window_cutoff_ts),
                )
            )
        return slices

    def partition_by_zone_shards(
        self, candidates: Iterable[RecipeCandidate], spec: CampaignWindowSpec
    ) -> tuple[dict[str, tuple[RecipeCandidate, ...]], ExclusionStats]:
        """Group active candidates by shard identifier while keeping canonical order."""
        ordered, stats = self.filter_and_order(candidates, spec)
        grouped: dict[str, list[RecipeCandidate]] = {}
        for item in ordered:
            grouped.setdefault(item.shard_id, []).append(item)
        return {sid: tuple(grouped[sid]) for sid in sorted(grouped)}, stats

    def build_padded_stream(
        self, candidates: Sequence[RecipeCandidate], padding_slots: int,
        discontinued_slots: int = 0, cutoff_ts: int = 0,
    ) -> list[RecipeCandidate]:
        """Create a stream with explicit padding and discontinued rows for parity checks."""
        augmented = list(candidates)
        base_ts = cutoff_ts if cutoff_ts > 0 else max((c.campaign_ts for c in candidates), default=1)
        for idx in range(padding_slots):
            augmented.append(
                RecipeCandidate(
                    "__PAD__", "PAD-FURNACE", "slag_line", "shard-pad", base_ts,
                    900000 + idx, 9999.0, -500.0, 42.0, 99999.0, 1.0, "active", True,
                )
            )
        for idx in range(discontinued_slots):
            augmented.append(
                RecipeCandidate(
                    f"DISCONT-{idx:03d}", "OLD-KILN", "impact_pad", "shard-legacy", base_ts,
                    950000 + idx, 1.0, 1.0, 0.2, 5.0, 0.0, "discontinued", False,
                )
            )
        return augmented
