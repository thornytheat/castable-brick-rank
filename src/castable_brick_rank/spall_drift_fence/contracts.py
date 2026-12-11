"""Contracts for thermal-spalling outlier attenuation, quarantine, and epoch fencing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from castable_brick_rank.furnace_shard_fold.contracts import ShardFoldLedger


@dataclass(frozen=True)
class FencePolicy:
    """Thresholds controlling outlier shard attenuation and quarantine."""

    attenuate_norm_cap: float = 2.5
    hard_quarantine_norm: float = 8.0
    mad_attenuate_factor: float = 3.5
    mad_quarantine_factor: float = 6.5
    min_scale_floor: float = 0.25
    logit_temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.attenuate_norm_cap <= 0.0:
            raise ValueError("attenuate_norm_cap must be positive")
        if self.hard_quarantine_norm <= self.attenuate_norm_cap:
            raise ValueError("hard_quarantine_norm must exceed attenuate_norm_cap")
        if self.logit_temperature <= 0.0:
            raise ValueError("logit_temperature must be positive")


@dataclass(frozen=True)
class SpallHoldRecord:
    """Quarantined or rejected shard event persisted to spall_holds."""

    shard_id: str
    zone_id: str
    epoch_id: int
    expected_epoch: int
    reason: str
    grad_norm: float
    attenuation_factor: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize hold record for storage or HTTP diagnostics."""
        return {
            "shard_id": self.shard_id,
            "zone_id": self.zone_id,
            "epoch_id": self.epoch_id,
            "expected_epoch": self.expected_epoch,
            "reason": self.reason,
            "grad_norm": self.grad_norm,
            "attenuation_factor": self.attenuation_factor,
        }


@dataclass(frozen=True)
class ShardFenceDecision:
    """Arbitration verdict for a single incoming furnace shard ledger."""

    shard_id: str
    status: str  # accepted | attenuated | quarantined | stale_epoch_rejected
    grad_norm: float
    attenuation_factor: float
    reason: str
    effective_ledger: ShardFoldLedger | None


@dataclass(frozen=True)
class LogitNormalizationResult:
    """Finite normalized shard weights and log-partition from extreme logits."""

    weights: tuple[float, ...]
    log_partition: float
    max_logit: float
    temperature: float


@dataclass(frozen=True)
class FenceVerdictReport:
    """Batch arbitration result separating clean/attenuated shards from holds."""

    active_epoch: int
    accepted_ledgers: tuple[ShardFoldLedger, ...] = ()
    decisions: tuple[ShardFenceDecision, ...] = ()
    holds: tuple[SpallHoldRecord, ...] = ()
    median_norm: float = 0.0
    mad_scale: float = 0.0
    rejected_stale_count: int = 0
    quarantined_count: int = 0
    attenuated_count: int = 0
    shard_weights: dict[str, float] = field(default_factory=dict)
