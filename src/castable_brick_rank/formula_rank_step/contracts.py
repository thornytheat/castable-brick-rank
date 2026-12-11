"""Contracts for micro-batch recipe-ranking gradient accumulation and step receipts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from castable_brick_rank.furnace_shard_fold.contracts import DEFAULT_RANK_WEIGHTS


class StaleEpochError(RuntimeError):
    """Raised when an update or micro-batch arrives from a superseded ranking epoch."""

    def __init__(self, expected_epoch: int, actual_epoch: int) -> None:
        self.expected_epoch = expected_epoch
        self.actual_epoch = actual_epoch
        super().__init__(
            f"ranking epoch fence violation: expected {expected_epoch}, got {actual_epoch}"
        )


@dataclass(frozen=True)
class RankOptimizerConfig:
    """Hyperparameters for micro-batch refractory recipe ranking updates."""

    base_lr: float = 0.08
    min_lr: float = 0.005
    campaign_decay_rate: float = 0.06
    max_grad_norm: float = 1.5
    l2_weight_decay: float = 0.001
    initial_weights: tuple[float, float, float, float] = DEFAULT_RANK_WEIGHTS

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0:
            raise ValueError("base_lr must be positive")
        if self.min_lr <= 0.0 or self.min_lr > self.base_lr:
            raise ValueError("min_lr must satisfy 0 < min_lr <= base_lr")
        if self.campaign_decay_rate < 0.0:
            raise ValueError("campaign_decay_rate must be non-negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if len(self.initial_weights) != 4:
            raise ValueError("initial_weights must have 4 dimensions")


@dataclass(frozen=True)
class AccumulatorSnapshot:
    """Immutable view of pending fixed-scale micro-batch gradient accumulation."""

    epoch_id: int
    campaign_step: int
    micro_batches_folded: int
    total_items: int
    fixed_weight_sum: int
    fixed_grad_sums: tuple[int, int, int, int]
    weights: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot to JSON-compatible primitives."""
        return {
            "epoch_id": self.epoch_id,
            "campaign_step": self.campaign_step,
            "micro_batches_folded": self.micro_batches_folded,
            "total_items": self.total_items,
            "fixed_weight_sum": self.fixed_weight_sum,
            "fixed_grad_sums": list(self.fixed_grad_sums),
            "weights": list(self.weights),
        }


@dataclass(frozen=True)
class RankStepReceipt:
    """Deterministic audit record of one committed recipe-ranking weight update."""

    prev_epoch: int
    next_epoch: int
    campaign_step: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    items_processed: int
    micro_batches_folded: int
    mean_gradients: tuple[float, float, float, float]
    clipped_gradients: tuple[float, float, float, float]
    prev_weights: tuple[float, float, float, float]
    next_weights: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize step receipt into plain JSON primitives."""
        return {
            "prev_epoch": self.prev_epoch,
            "next_epoch": self.next_epoch,
            "campaign_step": self.campaign_step,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "items_processed": self.items_processed,
            "micro_batches_folded": self.micro_batches_folded,
            "mean_gradients": list(self.mean_gradients),
            "clipped_gradients": list(self.clipped_gradients),
            "prev_weights": list(self.prev_weights),
            "next_weights": list(self.next_weights),
        }
