"""Thermal-spalling outlier shard gate, stable logit normalization, and epoch fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import math
import statistics
from typing import Sequence

from castable_brick_rank.furnace_shard_fold.contracts import ShardFoldLedger
from castable_brick_rank.spall_drift_fence.contracts import (
    FencePolicy, FenceVerdictReport, LogitNormalizationResult,
    ShardFenceDecision, SpallHoldRecord,
)


def shard_gradient_norm(ledger: ShardFoldLedger) -> float:
    """Compute L2 norm of the mean gradient vector stored in a shard ledger."""
    if ledger.fixed_weight_sum <= 0 or ledger.item_count <= 0:
        return 0.0
    denom = float(ledger.fixed_weight_sum)
    return math.sqrt(sum((g / denom) ** 2 for g in ledger.fixed_grad_sums))


def normalize_extreme_logits(logits: Sequence[float], temperature: float = 1.0) -> LogitNormalizationResult:
    """Normalize arbitrary-magnitude logits without exp overflow or 0/0 underflow."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be a positive finite scalar")
    if not logits:
        return LogitNormalizationResult((), 0.0, 0.0, temperature)
    scaled = [float(v) / temperature for v in logits]
    if not all(math.isfinite(v) for v in scaled):
        raise ValueError("all shard logits must be finite")

    max_val = max(scaled)
    exps = [math.exp(v - max_val) if (v - max_val) > -745.0 else 0.0 for v in scaled]
    sum_exp = math.fsum(exps)
    if sum_exp <= 0.0 or not math.isfinite(sum_exp):
        return LogitNormalizationResult(
            tuple(1.0 / len(scaled) for _ in scaled), max_val + math.log(len(scaled)), max_val, temperature
        )
    return LogitNormalizationResult(
        tuple(val / sum_exp for val in exps), max_val + math.log(sum_exp), max_val, temperature
    )


def _scale_ledger_gradients(ledger: ShardFoldLedger, factor: float) -> ShardFoldLedger:
    factor_dec = Decimal(str(factor))
    scaled_grads = tuple(
        int((Decimal(g) * factor_dec).to_integral_value(rounding=ROUND_HALF_EVEN))
        for g in ledger.fixed_grad_sums
    )
    scaled_max = int((Decimal(ledger.max_abs_grad_fixed) * factor_dec).to_integral_value(rounding=ROUND_HALF_EVEN))
    return ShardFoldLedger(
        ledger.shard_id, ledger.zone_id, ledger.epoch_id, ledger.item_count,
        ledger.fixed_weight_sum, ledger.fixed_score_sum, ledger.fixed_loss_sum,
        scaled_grads, scaled_max, ledger.retracted,  # type: ignore[arg-type]
    )


class SpallDriftFence:
    """Enforces ranking-epoch fencing and thermal-spalling outlier shard attenuation."""

    def __init__(self, policy: FencePolicy | None = None, active_epoch: int = 0) -> None:
        self._policy = policy or FencePolicy()
        self._active_epoch = int(active_epoch)

    @property
    def active_epoch(self) -> int:
        """Return currently fenced ranking epoch."""
        return self._active_epoch

    @property
    def policy(self) -> FencePolicy:
        """Return active outlier fence policy."""
        return self._policy

    def sync_epoch(self, epoch_id: int) -> None:
        """Synchronize fence epoch during commit progression or checkpoint rollback."""
        if epoch_id < 0:
            raise ValueError("epoch_id must be non-negative")
        self._active_epoch = int(epoch_id)

    def arbitrate_shards(
        self, ledgers: Sequence[ShardFoldLedger], expected_epoch: int | None = None
    ) -> FenceVerdictReport:
        """Screen shards for stale epochs, extreme spalling drift, and attenuation."""
        target_epoch = self._active_epoch if expected_epoch is None else int(expected_epoch)
        eligible: list[tuple[ShardFoldLedger, float]] = []
        decisions: list[ShardFenceDecision] = []
        holds: list[SpallHoldRecord] = []
        stale_count = 0

        for ledger in ledgers:
            norm = shard_gradient_norm(ledger)
            if ledger.epoch_id != target_epoch:
                stale_count += 1
                reason = f"stale_epoch:{ledger.epoch_id}!={target_epoch}"
                decisions.append(ShardFenceDecision(ledger.shard_id, "stale_epoch_rejected", norm, 0.0, reason, None))
                holds.append(SpallHoldRecord(ledger.shard_id, ledger.zone_id, ledger.epoch_id, target_epoch, reason, norm, 0.0))
                continue
            eligible.append((ledger, norm))

        norms = [norm for _, norm in eligible]
        median_norm = statistics.median(norms) if norms else 0.0
        raw_mad = statistics.median([abs(n - median_norm) for n in norms]) if norms else 0.0
        mad_scale = max(self._policy.min_scale_floor, 1.4826 * raw_mad)

        attenuate_limit = min(self._policy.attenuate_norm_cap, median_norm + self._policy.mad_attenuate_factor * mad_scale)
        quarantine_limit = min(self._policy.hard_quarantine_norm, median_norm + self._policy.mad_quarantine_factor * mad_scale)
        if quarantine_limit <= attenuate_limit:
            quarantine_limit = max(self._policy.hard_quarantine_norm, attenuate_limit * 2.0)

        accepted_ledgers: list[ShardFoldLedger] = []
        quarantined_count = attenuated_count = 0

        for ledger, norm in eligible:
            if norm > quarantine_limit:
                quarantined_count += 1
                reason = f"spall_outlier_quarantined:norm={norm:.4f}>limit={quarantine_limit:.4f}"
                decisions.append(ShardFenceDecision(ledger.shard_id, "quarantined", norm, 0.0, reason, None))
                holds.append(SpallHoldRecord(ledger.shard_id, ledger.zone_id, ledger.epoch_id, target_epoch, reason, norm, 0.0))
            elif norm > attenuate_limit and norm > 0.0:
                attenuated_count += 1
                factor = round(attenuate_limit / norm, 8)
                damped = _scale_ledger_gradients(ledger, factor)
                accepted_ledgers.append(damped)
                decisions.append(ShardFenceDecision(ledger.shard_id, "attenuated", norm, factor, f"spall_spike_attenuated:{factor:.6f}", damped))
            else:
                accepted_ledgers.append(ledger)
                decisions.append(ShardFenceDecision(ledger.shard_id, "accepted", norm, 1.0, "clean_shard", ledger))

        shard_weights: dict[str, float] = {}
        if accepted_ledgers:
            norm_res = normalize_extreme_logits([-shard_gradient_norm(item) for item in accepted_ledgers], self._policy.logit_temperature)
            shard_weights = {item.shard_id: w for item, w in zip(accepted_ledgers, norm_res.weights)}

        return FenceVerdictReport(
            active_epoch=target_epoch, accepted_ledgers=tuple(accepted_ledgers), decisions=tuple(decisions),
            holds=tuple(holds), median_norm=median_norm, mad_scale=mad_scale,
            rejected_stale_count=stale_count, quarantined_count=quarantined_count,
            attenuated_count=attenuated_count, shard_weights=shard_weights,
        )
