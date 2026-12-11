"""Micro-batch recipe-ranking gradient accumulator with L2 cap and epoch fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import math
from typing import Iterable

from castable_brick_rank.formula_rank_step.contracts import (
    AccumulatorSnapshot, RankOptimizerConfig, RankStepReceipt, StaleEpochError,
)
from castable_brick_rank.furnace_shard_fold.contracts import CanonicalFoldState, ShardFoldLedger
from castable_brick_rank.spall_drift_fence.contracts import FenceVerdictReport

_WEIGHT_QUANT = Decimal("0.00000000001")  # 10^-11 deterministic quantization
_DIM = 4


def scheduled_learning_rate(campaign_step: int, base_lr: float, decay_rate: float, min_lr: float) -> float:
    """Compute inverse-time campaign decay learning rate bounded below by min_lr."""
    if campaign_step < 0:
        raise ValueError("campaign_step must be non-negative")
    return max(min_lr, base_lr / (1.0 + decay_rate * float(campaign_step)))


def clip_gradient_l2(
    gradients: tuple[float, float, float, float], max_norm: float
) -> tuple[tuple[float, float, float, float], float, float, bool]:
    """Clip a 4D gradient vector to a strict L2 norm ceiling."""
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive")
    raw_norm = math.sqrt(sum(g * g for g in gradients))
    if not math.isfinite(raw_norm):
        raise ValueError("gradient norm is non-finite")
    if raw_norm <= max_norm or raw_norm == 0.0:
        return gradients, raw_norm, raw_norm, False
    scale = max_norm / raw_norm
    clipped = tuple(g * scale for g in gradients)
    return clipped, raw_norm, math.sqrt(sum(g * g for g in clipped)), True  # type: ignore[return-value]


class FormulaRankStepper:
    """Accumulates exact 10^11 micro-batch gradients and applies fenced rank updates."""

    def __init__(
        self, config: RankOptimizerConfig | None = None, epoch_id: int = 0, campaign_step: int = 0
    ) -> None:
        self._config = config or RankOptimizerConfig()
        self._epoch_id = int(epoch_id)
        self._campaign_step = int(campaign_step)
        self._weights: tuple[float, float, float, float] = tuple(float(w) for w in self._config.initial_weights)  # type: ignore[assignment]
        self._pending_micro_batches = 0
        self._pending_items = 0
        self._pending_weight_sum = 0
        self._pending_grad_sums = [0, 0, 0, 0]

    @property
    def epoch_id(self) -> int:
        """Return currently active ranking epoch."""
        return self._epoch_id

    @property
    def campaign_step(self) -> int:
        """Return monotonically tracked campaign update step."""
        return self._campaign_step

    @property
    def weights(self) -> tuple[float, float, float, float]:
        """Return current 4D refractory ranking weights."""
        return self._weights

    def snapshot(self) -> AccumulatorSnapshot:
        """Capture an immutable snapshot of pending micro-batch state."""
        return AccumulatorSnapshot(
            self._epoch_id, self._campaign_step, self._pending_micro_batches,
            self._pending_items, self._pending_weight_sum,
            (self._pending_grad_sums[0], self._pending_grad_sums[1], self._pending_grad_sums[2], self._pending_grad_sums[3]),
            self._weights,
        )

    def accumulate_ledger(self, ledger: ShardFoldLedger) -> AccumulatorSnapshot:
        """Fold one shard micro-batch into the exact integer gradient accumulator."""
        if ledger.epoch_id != self._epoch_id:
            raise StaleEpochError(self._epoch_id, ledger.epoch_id)
        if ledger.retracted or ledger.item_count <= 0 or ledger.fixed_weight_sum <= 0:
            return self.snapshot()
        self._pending_micro_batches += 1
        self._pending_items += ledger.item_count
        self._pending_weight_sum += ledger.fixed_weight_sum
        for idx in range(_DIM):
            self._pending_grad_sums[idx] += ledger.fixed_grad_sums[idx]
        return self.snapshot()

    def accumulate_verdict(self, verdict: FenceVerdictReport) -> AccumulatorSnapshot:
        """Fold all accepted shard ledgers from a drift-fence arbitration verdict."""
        if verdict.active_epoch != self._epoch_id:
            raise StaleEpochError(self._epoch_id, verdict.active_epoch)
        for ledger in verdict.accepted_ledgers:
            self.accumulate_ledger(ledger)
        return self.snapshot()

    def accumulate_fold_state(self, fold_state: CanonicalFoldState) -> AccumulatorSnapshot:
        """Fold an already-merged CanonicalFoldState directly into the accumulator."""
        if fold_state.epoch_id != self._epoch_id:
            raise StaleEpochError(self._epoch_id, fold_state.epoch_id)
        if fold_state.total_items <= 0 or fold_state.fixed_weight_sum <= 0:
            return self.snapshot()
        self._pending_micro_batches += max(1, len(fold_state.shard_ids))
        self._pending_items += fold_state.total_items
        self._pending_weight_sum += fold_state.fixed_weight_sum
        for idx in range(_DIM):
            self._pending_grad_sums[idx] += fold_state.fixed_grad_sums[idx]
        return self.snapshot()

    def apply_accumulated_step(self, expected_epoch: int | None = None) -> RankStepReceipt:
        """Apply L2-clipped campaign-decayed gradient update and advance epoch."""
        if expected_epoch is not None and expected_epoch != self._epoch_id:
            raise StaleEpochError(self._epoch_id, expected_epoch)
        prev_epoch, prev_weights = self._epoch_id, self._weights
        effective_lr = scheduled_learning_rate(
            self._campaign_step, self._config.base_lr, self._config.campaign_decay_rate, self._config.min_lr
        )

        if self._pending_weight_sum <= 0 or self._pending_items <= 0:
            mean_grads = clipped_grads = (0.0, 0.0, 0.0, 0.0)
            raw_norm = clipped_norm = 0.0
            was_clipped = False
            next_weights = prev_weights
        else:
            denom_dec = Decimal(self._pending_weight_sum)
            wd_dec = Decimal(str(self._config.l2_weight_decay))
            mean_grads = tuple(
                float((Decimal(self._pending_grad_sums[i]) / denom_dec + wd_dec * Decimal(str(prev_weights[i]))).quantize(_WEIGHT_QUANT, rounding=ROUND_HALF_EVEN))
                for i in range(_DIM)
            )  # type: ignore[assignment]
            clipped_grads, raw_norm, clipped_norm, was_clipped = clip_gradient_l2(mean_grads, self._config.max_grad_norm)
            lr_dec = Decimal(str(effective_lr))
            next_weights = tuple(
                float((Decimal(str(prev_weights[i])) - lr_dec * Decimal(str(clipped_grads[i]))).quantize(_WEIGHT_QUANT, rounding=ROUND_HALF_EVEN))
                for i in range(_DIM)
            )  # type: ignore[assignment]

        items_processed, micro_batches = self._pending_items, self._pending_micro_batches
        next_epoch = prev_epoch + 1
        self._weights, self._epoch_id, self._campaign_step = next_weights, next_epoch, self._campaign_step + 1
        self._clear_buffer()
        return RankStepReceipt(
            prev_epoch, next_epoch, self._campaign_step, effective_lr, raw_norm, clipped_norm,
            was_clipped, items_processed, micro_batches, mean_grads, clipped_grads, prev_weights, next_weights,
        )

    def reset_to_checkpoint(self, epoch_id: int, weights: Iterable[float], campaign_step: int) -> AccumulatorSnapshot:
        """Discard stale pending buffers and align stepper to a restored checkpoint epoch."""
        weight_tuple = tuple(float(w) for w in weights)
        if len(weight_tuple) != _DIM:
            raise ValueError("checkpoint weights must have exactly 4 elements")
        if epoch_id < 0 or campaign_step < 0:
            raise ValueError("epoch_id and campaign_step must be non-negative")
        self._clear_buffer()
        self._epoch_id, self._campaign_step, self._weights = int(epoch_id), int(campaign_step), weight_tuple  # type: ignore[assignment]
        return self.snapshot()

    def _clear_buffer(self) -> None:
        self._pending_micro_batches = self._pending_items = self._pending_weight_sum = 0
        self._pending_grad_sums = [0, 0, 0, 0]
