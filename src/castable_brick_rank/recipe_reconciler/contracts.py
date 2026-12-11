"""Contracts for multi-schedule parity reconciliation and linear-memory probes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ScheduleOutcome:
    """Captured exact numerical outputs for one execution schedule."""

    schedule_name: str
    active_items: int
    fixed_weight_sum: int
    fixed_score_sum: int
    fixed_grad_sums: tuple[int, int, int, int]
    next_weights: tuple[float, float, float, float]
    ranked_recipe_ids: tuple[str, ...]
    ranked_fixed_scores: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize schedule outcome for JSON diagnostics."""
        data = asdict(self)
        data["fixed_grad_sums"] = list(self.fixed_grad_sums)
        data["next_weights"] = list(self.next_weights)
        data["ranked_recipe_ids"] = list(self.ranked_recipe_ids)
        data["ranked_fixed_scores"] = list(self.ranked_fixed_scores)
        return data


@dataclass(frozen=True)
class ParityProbeReport:
    """Cross-schedule parity verdict comparing all schedules against full-batch baseline."""

    baseline_schedule: str
    all_exact_match: bool
    max_weight_drift: float
    max_fixed_grad_diff: int
    ranking_order_match: bool
    outcomes: dict[str, ScheduleOutcome] = field(default_factory=dict)
    mismatches: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize full parity probe verdict."""
        return {
            "baseline_schedule": self.baseline_schedule,
            "all_exact_match": self.all_exact_match,
            "max_weight_drift": self.max_weight_drift,
            "max_fixed_grad_diff": self.max_fixed_grad_diff,
            "ranking_order_match": self.ranking_order_match,
            "mismatches": list(self.mismatches),
            "outcomes": {k: v.to_dict() for k, v in self.outcomes.items()},
        }


@dataclass(frozen=True)
class MemoryProbeReport:
    """Linear O(N) memory scaling telemetry captured via stdlib tracemalloc."""

    small_items: int
    large_items: int
    peak_kb_small: float
    peak_kb_large: float
    bytes_per_item_large: float
    scaling_ratio: float
    linear_bound_ok: bool
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize memory telemetry into JSON primitives."""
        return {
            "small_items": self.small_items, "large_items": self.large_items,
            "peak_kb_small": round(self.peak_kb_small, 3), "peak_kb_large": round(self.peak_kb_large, 3),
            "bytes_per_item_large": round(self.bytes_per_item_large, 2),
            "scaling_ratio": round(self.scaling_ratio, 3),
            "linear_bound_ok": self.linear_bound_ok, "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Combined parity, stale-epoch, duplicate-replay, retraction, and rollback probe."""

    parity_exact: bool
    duplicate_deduped: bool
    stale_shard_blocked: bool
    retraction_zero_residual: bool
    rollback_isolated_stale_stepper: bool
    active_epoch_after_replay: int
    holds_logged: int
    parity_summary: dict[str, Any] = field(default_factory=dict)
    retraction_rebuild_matches_clean_rerun: bool = True
    retracted_key_recommit_rejected: bool = True

    def all_passed(self) -> bool:
        """Return True only when every invariant in the fault replay holds."""
        return (
            self.parity_exact and self.duplicate_deduped and self.stale_shard_blocked
            and self.retraction_zero_residual and self.rollback_isolated_stale_stepper
            and self.retraction_rebuild_matches_clean_rerun
            and self.retracted_key_recommit_rejected
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault replay report."""
        data = asdict(self)
        data["all_passed"] = self.all_passed()
        return data
