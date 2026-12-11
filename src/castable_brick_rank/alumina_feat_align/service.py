"""Shifted centered standardization and stable thermal-shock weighting service."""

from __future__ import annotations

from decimal import Decimal, getcontext
import math
from typing import Iterable, Sequence

from castable_brick_rank.alumina_feat_align.contracts import (
    AlignedRecipeVector, AlignmentBatchReport, ZoneMomentProfile,
)
from castable_brick_rank.lining_req_batch.contracts import (
    INACTIVE_STATUSES, SENTINEL_RECIPE_IDS, RecipeCandidate,
)

getcontext().prec = 40
FEATURE_DIM = 4
ZERO_VAR_EPS = 1e-18


def _is_valid_active(candidate: RecipeCandidate) -> bool:
    if candidate.is_padding or candidate.recipe_id.strip() in SENTINEL_RECIPE_IDS:
        return False
    status = candidate.status.strip().lower()
    if status in INACTIVE_STATUSES or status != "active":
        return False
    return all(math.isfinite(v) for v in candidate.feature_vector()) and math.isfinite(candidate.sample_weight) and candidate.sample_weight > 0.0


def _empty_profile(zone_id: str) -> ZoneMomentProfile:
    zeros = (0.0, 0.0, 0.0, 0.0)
    return ZoneMomentProfile(zone_id, 0, zeros, zeros, zeros, zeros, zeros, (True, True, True, True), True)


def compute_safe_shock_weights(shock_scores: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute overflow/underflow-safe normalized thermal-shock weights in log space."""
    if not shock_scores:
        return ()
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be a positive finite number")
    scaled = [float(score) / temperature for score in shock_scores]
    if not all(math.isfinite(v) for v in scaled):
        raise ValueError("thermal shock scores must all be finite")
    max_val = max(scaled)
    shifted_exps = [math.exp(max(v - max_val, -745.0)) for v in scaled]
    denom = math.fsum(shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        return tuple(1.0 / len(shock_scores) for _ in shock_scores)
    return tuple(val / denom for val in shifted_exps)


def merge_zone_profiles(left: ZoneMomentProfile, right: ZoneMomentProfile) -> ZoneMomentProfile:
    """Associatively combine two shifted-anchor zone profiles without precision loss."""
    if left.zone_id != right.zone_id:
        raise ValueError(f"cannot merge different zones: {left.zone_id} vs {right.zone_id}")
    if left.is_empty or left.count == 0:
        return right
    if right.is_empty or right.count == 0:
        return left

    n_a, n_b = Decimal(left.count), Decimal(right.count)
    n_tot = n_a + n_b
    anchors, shifted_sums, centered_m2, means, stds, zero_flags = [], [], [], [], [], []

    for dim in range(FEATURE_DIM):
        anchor_a, anchor_b = Decimal(str(left.anchors[dim])), Decimal(str(right.anchors[dim]))
        new_anchor = min(anchor_a, anchor_b)
        sum_a = Decimal(str(left.shifted_sums[dim])) + n_a * (anchor_a - new_anchor)
        sum_b = Decimal(str(right.shifted_sums[dim])) + n_b * (anchor_b - new_anchor)
        combined_sum = sum_a + sum_b
        delta = (sum_b / n_b) - (sum_a / n_a)
        combined_m2 = Decimal(str(left.centered_m2[dim])) + Decimal(str(right.centered_m2[dim])) + (delta * delta) * (n_a * n_b) / n_tot

        var_flt = max(0.0, float(combined_m2 / n_tot))
        is_zero = var_flt <= ZERO_VAR_EPS
        anchors.append(float(new_anchor))
        shifted_sums.append(float(combined_sum))
        centered_m2.append(float(combined_m2))
        means.append(float(new_anchor + combined_sum / n_tot))
        stds.append(0.0 if is_zero else math.sqrt(var_flt))
        zero_flags.append(is_zero)

    return ZoneMomentProfile(
        zone_id=left.zone_id, count=left.count + right.count,
        anchors=tuple(anchors), shifted_sums=tuple(shifted_sums),  # type: ignore[arg-type]
        centered_m2=tuple(centered_m2), means=tuple(means),  # type: ignore[arg-type]
        stds=tuple(stds), zero_variance_mask=tuple(zero_flags), is_empty=False,  # type: ignore[arg-type]
    )


class AluminaFeatureAligner:
    """Standardizes refractory candidate features with shift-invariant moments."""

    def __init__(self, shock_temperature: float = 12.0, z_clip: float = 8.0) -> None:
        if shock_temperature <= 0.0 or z_clip <= 0.0:
            raise ValueError("shock_temperature and z_clip must be positive")
        self._shock_temperature = shock_temperature
        self._z_clip = z_clip

    def build_zone_profile(self, zone_id: str, candidates: Iterable[RecipeCandidate]) -> ZoneMomentProfile:
        """Compute cancellation-safe shifted centered moments for one furnace zone."""
        vectors = [c.feature_vector() for c in candidates if _is_valid_active(c)]
        count = len(vectors)
        if count == 0:
            return _empty_profile(zone_id)

        n_dec = Decimal(count)
        anchors, shifted_sums, centered_m2, means, stds, zero_flags = [], [], [], [], [], []
        for dim in range(FEATURE_DIM):
            col_dec = [Decimal(str(vec[dim])) for vec in vectors]
            anchor = min(col_dec)
            shifted = [val - anchor for val in col_dec]
            s_sum = sum(shifted, Decimal(0))
            shifted_mean = s_sum / n_dec
            m2 = sum((val - shifted_mean) * (val - shifted_mean) for val in shifted)
            var_flt = max(0.0, float(m2 / n_dec))
            is_zero = var_flt <= ZERO_VAR_EPS
            anchors.append(float(anchor))
            shifted_sums.append(float(s_sum))
            centered_m2.append(float(m2))
            means.append(float(anchor + shifted_mean))
            stds.append(0.0 if is_zero else math.sqrt(var_flt))
            zero_flags.append(is_zero)

        return ZoneMomentProfile(
            zone_id=zone_id, count=count, anchors=tuple(anchors),  # type: ignore[arg-type]
            shifted_sums=tuple(shifted_sums), centered_m2=tuple(centered_m2),  # type: ignore[arg-type]
            means=tuple(means), stds=tuple(stds), zero_variance_mask=tuple(zero_flags), is_empty=False,  # type: ignore[arg-type]
        )

    def fit_zone_profiles(
        self, candidates: Iterable[RecipeCandidate], expected_zones: Sequence[str] = ()
    ) -> dict[str, ZoneMomentProfile]:
        """Compute shifted profiles for every zone, guarding empty zones explicitly."""
        grouped: dict[str, list[RecipeCandidate]] = {z: [] for z in expected_zones}
        for candidate in candidates:
            if _is_valid_active(candidate):
                grouped.setdefault(candidate.zone_id, []).append(candidate)
        return {zone_id: self.build_zone_profile(zone_id, grouped[zone_id]) for zone_id in sorted(grouped)}

    def standardize_candidate(
        self, candidate: RecipeCandidate, profile: ZoneMomentProfile, shock_weight: float
    ) -> AlignedRecipeVector:
        """Apply shifted centered z-score standardization using a zone profile."""
        raw_vec = candidate.feature_vector()
        standardized: list[float] = []
        for dim in range(FEATURE_DIM):
            if profile.is_empty or profile.zero_variance_mask[dim] or profile.stds[dim] <= 0.0:
                standardized.append(0.0)
            else:
                anchor_dec = Decimal(str(profile.anchors[dim]))
                mean_shift = Decimal(str(profile.shifted_sums[dim])) / Decimal(profile.count)
                centered = float((Decimal(str(raw_vec[dim])) - anchor_dec) - mean_shift)
                z_val = max(-self._z_clip, min(self._z_clip, centered / profile.stds[dim]))
                standardized.append(round(z_val, 11))

        return AlignedRecipeVector(
            recipe_id=candidate.recipe_id, furnace_id=candidate.furnace_id, zone_id=candidate.zone_id,
            shard_id=candidate.shard_id, campaign_ts=candidate.campaign_ts, seq_no=candidate.seq_no,
            aligned_features=tuple(standardized), thermal_shock_weight=shock_weight,  # type: ignore[arg-type]
            spall_resistance_label=candidate.spall_resistance_label, sample_weight=candidate.sample_weight,
        )

    def align_batch(
        self,
        candidates: Sequence[RecipeCandidate],
        profiles: dict[str, ZoneMomentProfile] | None = None,
        expected_zones: Sequence[str] = (),
    ) -> AlignmentBatchReport:
        """Standardize all active candidates and attach safe thermal-shock weights."""
        active = [c for c in candidates if _is_valid_active(c)]
        resolved = profiles if profiles is not None else self.fit_zone_profiles(active, expected_zones)

        zone_members: dict[str, list[int]] = {}
        for idx, cand in enumerate(active):
            zone_members.setdefault(cand.zone_id, []).append(idx)

        weights_by_idx: dict[int, float] = {}
        for indices in zone_members.values():
            w_list = compute_safe_shock_weights([active[i].thermal_shock_cycles for i in indices], self._shock_temperature)
            for idx, weight in zip(indices, w_list):
                weights_by_idx[idx] = weight

        aligned_list = [
            self.standardize_candidate(cand, resolved.get(cand.zone_id) or _empty_profile(cand.zone_id), weights_by_idx.get(idx, 0.0))
            for idx, cand in enumerate(active)
        ]
        empty_zones = tuple(sorted(z for z, p in resolved.items() if p.is_empty))
        zero_var_zones = tuple(sorted(z for z, p in resolved.items() if not p.is_empty and any(p.zero_variance_mask)))
        return AlignmentBatchReport(resolved, tuple(aligned_list), len(aligned_list), empty_zones, zero_var_zones)
