"""Contracts for fixed-scale 10^11 exact integer shard folding and retraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCALE_FACTOR: int = 100_000_000_000  # 10^11 fixed-point precision
DEFAULT_RANK_WEIGHTS: tuple[float, float, float, float] = (0.34, 0.28, 0.18, 0.20)


@dataclass(frozen=True)
class RankedRecipeEntry:
    """Deterministically scored and ranked refractory recipe candidate."""

    recipe_id: str
    furnace_id: str
    zone_id: str
    shard_id: str
    fixed_score: int
    score: float
    spall_resistance_label: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranked entry to JSON-safe fields."""
        return asdict(self)


@dataclass(frozen=True)
class ShardFoldLedger:
    """Exact 10^11 integer contribution ledger for a single furnace-zone shard."""

    shard_id: str
    zone_id: str
    epoch_id: int
    item_count: int
    fixed_weight_sum: int
    fixed_score_sum: int
    fixed_loss_sum: int
    fixed_grad_sums: tuple[int, int, int, int]
    max_abs_grad_fixed: int = 0
    retracted: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize shard ledger preserving exact integer values."""
        data = asdict(self)
        data["fixed_grad_sums"] = list(self.fixed_grad_sums)
        return data

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ShardFoldLedger:
        """Reconstruct a ShardFoldLedger from serialized JSON fields."""
        grads = tuple(int(v) for v in payload["fixed_grad_sums"])
        if len(grads) != 4:
            raise ValueError("fixed_grad_sums must contain exactly 4 integers")
        return cls(
            shard_id=str(payload["shard_id"]), zone_id=str(payload["zone_id"]),
            epoch_id=int(payload.get("epoch_id", 0)), item_count=int(payload["item_count"]),
            fixed_weight_sum=int(payload["fixed_weight_sum"]),
            fixed_score_sum=int(payload["fixed_score_sum"]),
            fixed_loss_sum=int(payload["fixed_loss_sum"]),
            fixed_grad_sums=grads,  # type: ignore[arg-type]
            max_abs_grad_fixed=int(payload.get("max_abs_grad_fixed", 0)),
            retracted=bool(payload.get("retracted", False)),
        )


@dataclass(frozen=True)
class CanonicalFoldState:
    """Associative global integer accumulator across all active furnace shards."""

    epoch_id: int
    total_items: int
    fixed_weight_sum: int
    fixed_score_sum: int
    fixed_loss_sum: int
    fixed_grad_sums: tuple[int, int, int, int]
    shard_ids: tuple[str, ...] = ()
    zone_item_counts: dict[str, int] = field(default_factory=dict)

    def mean_score(self) -> float:
        """Return exact-ratio mean candidate score across folded items."""
        return 0.0 if self.fixed_weight_sum <= 0 else self.fixed_score_sum / self.fixed_weight_sum

    def mean_gradients(self) -> tuple[float, float, float, float]:
        """Return exact-ratio mean gradient vector across folded items."""
        if self.fixed_weight_sum <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        denom = float(self.fixed_weight_sum)
        return tuple(g / denom for g in self.fixed_grad_sums)  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        """Serialize global fold state for checkpoints and diagnostics."""
        data = asdict(self)
        data["fixed_grad_sums"] = list(self.fixed_grad_sums)
        data["shard_ids"] = list(self.shard_ids)
        return data
