"""Exact fixed-scale 10^11 canonical integer reduction and late-shard retraction."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import math
from typing import Iterable, Sequence

from castable_brick_rank.alumina_feat_align.contracts import AlignedRecipeVector
from castable_brick_rank.furnace_shard_fold.contracts import (
    DEFAULT_RANK_WEIGHTS, SCALE_FACTOR, CanonicalFoldState,
    RankedRecipeEntry, ShardFoldLedger,
)

_SCALE_DECIMAL = Decimal(SCALE_FACTOR)
_DIM = 4


def to_fixed_int(value: float) -> int:
    """Convert a finite float into an exact 10^11 fixed-point signed integer."""
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    return int((Decimal(str(value)) * _SCALE_DECIMAL).to_integral_value(rounding=ROUND_HALF_EVEN))


def from_fixed_int(fixed_val: int) -> float:
    """Convert a 10^11 fixed-point signed integer back to IEEE-754 float."""
    return float(Decimal(fixed_val) / _SCALE_DECIMAL)


def _fixed_dot_score(
    features: tuple[float, float, float, float], weights: tuple[float, float, float, float]
) -> int:
    acc = sum((Decimal(str(f)) * Decimal(str(w)) for f, w in zip(features, weights)), Decimal(0))
    return int((acc * _SCALE_DECIMAL).to_integral_value(rounding=ROUND_HALF_EVEN))


def _fixed_item_contribution(
    vector: AlignedRecipeVector, weights: tuple[float, float, float, float]
) -> tuple[int, int, int, tuple[int, int, int, int]]:
    w_dec = Decimal(str(vector.sample_weight))
    if w_dec <= 0:
        return 0, 0, 0, (0, 0, 0, 0)
    feat_decs = [Decimal(str(x)) for x in vector.aligned_features]
    pred_dec = sum((x_d * Decimal(str(wt)) for x_d, wt in zip(feat_decs, weights)), Decimal(0))
    err_dec = pred_dec - Decimal(str(vector.spall_resistance_label))
    loss_dec = Decimal("0.5") * err_dec * err_dec * w_dec
    fixed_w = int((w_dec * _SCALE_DECIMAL).to_integral_value(rounding=ROUND_HALF_EVEN))
    fixed_score = int((pred_dec * w_dec * _SCALE_DECIMAL).to_integral_value(rounding=ROUND_HALF_EVEN))
    fixed_loss = int((loss_dec * _SCALE_DECIMAL).to_integral_value(rounding=ROUND_HALF_EVEN))
    grads = tuple(
        int((err_dec * x_d * w_dec * _SCALE_DECIMAL).to_integral_value(rounding=ROUND_HALF_EVEN))
        for x_d in feat_decs
    )
    return fixed_w, fixed_score, fixed_loss, grads  # type: ignore[return-value]


class FurnaceShardFolder:
    """Order-, batch-size-, and shard-invariant 10^11 fixed-point reducer."""

    def __init__(self, scale_factor: int = SCALE_FACTOR) -> None:
        if scale_factor != SCALE_FACTOR:
            raise ValueError(f"canonical reducer requires fixed scale {SCALE_FACTOR}")
        self._scale = scale_factor

    def empty_state(self, epoch_id: int = 0) -> CanonicalFoldState:
        """Return an empty integer fold accumulator for a given ranking epoch."""
        return CanonicalFoldState(epoch_id, 0, 0, 0, 0, (0, 0, 0, 0), (), {})

    def fold_shard(
        self,
        shard_id: str,
        vectors: Iterable[AlignedRecipeVector],
        weights: tuple[float, float, float, float] = DEFAULT_RANK_WEIGHTS,
        epoch_id: int = 0,
    ) -> ShardFoldLedger:
        """Reduce all aligned vectors in one shard using exact integer accumulation."""
        vec_list = list(vectors)
        zone_id = vec_list[0].zone_id if vec_list else "empty"
        item_count = fixed_weight_sum = fixed_score_sum = fixed_loss_sum = max_abs_grad = 0
        grad_acc = [0, 0, 0, 0]

        for vec in vec_list:
            if vec.sample_weight <= 0.0:
                continue
            fw, fs, fl, fg = _fixed_item_contribution(vec, weights)
            item_count += 1
            fixed_weight_sum += fw
            fixed_score_sum += fs
            fixed_loss_sum += fl
            for idx in range(_DIM):
                grad_acc[idx] += fg[idx]
                if abs(fg[idx]) > max_abs_grad:
                    max_abs_grad = abs(fg[idx])

        return ShardFoldLedger(
            shard_id=shard_id, zone_id=zone_id, epoch_id=epoch_id, item_count=item_count,
            fixed_weight_sum=fixed_weight_sum, fixed_score_sum=fixed_score_sum, fixed_loss_sum=fixed_loss_sum,
            fixed_grad_sums=(grad_acc[0], grad_acc[1], grad_acc[2], grad_acc[3]),
            max_abs_grad_fixed=max_abs_grad, retracted=False,
        )

    def merge_ledgers(
        self,
        ledgers: Iterable[ShardFoldLedger],
        base_state: CanonicalFoldState | None = None,
        epoch_id: int | None = None,
    ) -> CanonicalFoldState:
        """Associatively merge shard ledgers in exact 10^11 integer arithmetic."""
        state = base_state if base_state is not None else self.empty_state(epoch_id or 0)
        target_epoch = state.epoch_id if epoch_id is None else epoch_id
        total_items = state.total_items
        fixed_weight_sum, fixed_score_sum, fixed_loss_sum = state.fixed_weight_sum, state.fixed_score_sum, state.fixed_loss_sum
        grad_acc = list(state.fixed_grad_sums)
        shard_set, zone_counts = set(state.shard_ids), dict(state.zone_item_counts)

        for ledger in ledgers:
            if ledger.retracted or ledger.item_count <= 0:
                continue
            total_items += ledger.item_count
            fixed_weight_sum += ledger.fixed_weight_sum
            fixed_score_sum += ledger.fixed_score_sum
            fixed_loss_sum += ledger.fixed_loss_sum
            for idx in range(_DIM):
                grad_acc[idx] += ledger.fixed_grad_sums[idx]
            shard_set.add(ledger.shard_id)
            zone_counts[ledger.zone_id] = zone_counts.get(ledger.zone_id, 0) + ledger.item_count

        return CanonicalFoldState(
            epoch_id=target_epoch, total_items=total_items, fixed_weight_sum=fixed_weight_sum,
            fixed_score_sum=fixed_score_sum, fixed_loss_sum=fixed_loss_sum,
            fixed_grad_sums=(grad_acc[0], grad_acc[1], grad_acc[2], grad_acc[3]),
            shard_ids=tuple(sorted(shard_set)), zone_item_counts=zone_counts,
        )

    def retract_shard(
        self, state: CanonicalFoldState, shard_ledger: ShardFoldLedger, next_epoch_id: int | None = None
    ) -> CanonicalFoldState:
        """Subtract a previously folded shard exactly with zero floating-point drift."""
        if shard_ledger.item_count <= 0:
            return state
        if shard_ledger.item_count > state.total_items:
            raise ValueError("cannot retract more items than currently folded")

        new_grads = tuple(state.fixed_grad_sums[i] - shard_ledger.fixed_grad_sums[i] for i in range(_DIM))
        zone_counts = dict(state.zone_item_counts)
        rem_zone = max(0, zone_counts.get(shard_ledger.zone_id, 0) - shard_ledger.item_count)
        if rem_zone == 0:
            zone_counts.pop(shard_ledger.zone_id, None)
        else:
            zone_counts[shard_ledger.zone_id] = rem_zone

        return CanonicalFoldState(
            epoch_id=state.epoch_id if next_epoch_id is None else next_epoch_id,
            total_items=state.total_items - shard_ledger.item_count,
            fixed_weight_sum=max(0, state.fixed_weight_sum - shard_ledger.fixed_weight_sum),
            fixed_score_sum=state.fixed_score_sum - shard_ledger.fixed_score_sum,
            fixed_loss_sum=max(0, state.fixed_loss_sum - shard_ledger.fixed_loss_sum),
            fixed_grad_sums=new_grads,  # type: ignore[arg-type]
            shard_ids=tuple(s for s in state.shard_ids if s != shard_ledger.shard_id),
            zone_item_counts=zone_counts,
        )

    def rank_candidates(
        self, vectors: Sequence[AlignedRecipeVector], weights: tuple[float, float, float, float] = DEFAULT_RANK_WEIGHTS
    ) -> list[RankedRecipeEntry]:
        """Rank candidates deterministically by exact 10^11 fixed score descending."""
        entries: list[RankedRecipeEntry] = []
        for vec in vectors:
            if vec.sample_weight <= 0.0:
                continue
            fixed_score = _fixed_dot_score(vec.aligned_features, weights)
            entries.append(
                RankedRecipeEntry(
                    vec.recipe_id, vec.furnace_id, vec.zone_id, vec.shard_id,
                    fixed_score, from_fixed_int(fixed_score), vec.spall_resistance_label,
                )
            )
        entries.sort(key=lambda item: (-item.fixed_score, item.zone_id, item.furnace_id, item.recipe_id))
        return entries
