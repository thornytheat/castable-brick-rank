"""Thermal-spalling outlier shard quarantine, stable logit normalization, and epoch fencing."""

from castable_brick_rank.spall_drift_fence.contracts import (
    FencePolicy,
    FenceVerdictReport,
    LogitNormalizationResult,
    ShardFenceDecision,
    SpallHoldRecord,
)
from castable_brick_rank.spall_drift_fence.service import (
    SpallDriftFence,
    normalize_extreme_logits,
    shard_gradient_norm,
)

__all__ = [
    "FencePolicy",
    "FenceVerdictReport",
    "LogitNormalizationResult",
    "ShardFenceDecision",
    "SpallDriftFence",
    "SpallHoldRecord",
    "normalize_extreme_logits",
    "shard_gradient_norm",
]
