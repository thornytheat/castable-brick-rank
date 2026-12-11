"""Micro-batch gradient accumulation, L2 norm capping, decay schedule, and epoch fencing."""

from castable_brick_rank.formula_rank_step.contracts import (
    AccumulatorSnapshot,
    RankOptimizerConfig,
    RankStepReceipt,
    StaleEpochError,
)
from castable_brick_rank.formula_rank_step.service import (
    FormulaRankStepper,
    clip_gradient_l2,
    scheduled_learning_rate,
)

__all__ = [
    "AccumulatorSnapshot",
    "FormulaRankStepper",
    "RankOptimizerConfig",
    "RankStepReceipt",
    "StaleEpochError",
    "clip_gradient_l2",
    "scheduled_learning_rate",
]
