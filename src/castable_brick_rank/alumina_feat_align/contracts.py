"""Contracts for shifted-anchor refractory feature standardization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ZoneMomentProfile:
    """Shifted-anchor centered moment statistics for one furnace lining zone."""

    zone_id: str
    count: int
    anchors: tuple[float, float, float, float]
    shifted_sums: tuple[float, float, float, float]
    centered_m2: tuple[float, float, float, float]
    means: tuple[float, float, float, float]
    stds: tuple[float, float, float, float]
    zero_variance_mask: tuple[bool, bool, bool, bool]
    is_empty: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize zone moment statistics into JSON-ready primitives."""
        return {
            "zone_id": self.zone_id,
            "count": self.count,
            "anchors": list(self.anchors),
            "means": list(self.means),
            "stds": list(self.stds),
            "zero_variance_mask": list(self.zero_variance_mask),
            "is_empty": self.is_empty,
        }


@dataclass(frozen=True)
class AlignedRecipeVector:
    """Standardized 4D refractory feature vector with thermal-shock weight."""

    recipe_id: str
    furnace_id: str
    zone_id: str
    shard_id: str
    campaign_ts: int
    seq_no: int
    aligned_features: tuple[float, float, float, float]
    thermal_shock_weight: float
    spall_resistance_label: float
    sample_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize aligned feature vector into a plain dictionary."""
        return {
            "recipe_id": self.recipe_id,
            "furnace_id": self.furnace_id,
            "zone_id": self.zone_id,
            "shard_id": self.shard_id,
            "campaign_ts": self.campaign_ts,
            "seq_no": self.seq_no,
            "aligned_features": list(self.aligned_features),
            "thermal_shock_weight": self.thermal_shock_weight,
            "spall_resistance_label": self.spall_resistance_label,
            "sample_weight": self.sample_weight,
        }


@dataclass(frozen=True)
class AlignmentBatchReport:
    """Output bundle containing zone profiles and standardized candidate vectors."""

    zone_profiles: dict[str, ZoneMomentProfile] = field(default_factory=dict)
    aligned_vectors: tuple[AlignedRecipeVector, ...] = ()
    active_count: int = 0
    empty_zones: tuple[str, ...] = ()
    zero_variance_zones: tuple[str, ...] = ()
