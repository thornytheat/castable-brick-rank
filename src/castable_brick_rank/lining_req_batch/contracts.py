"""Data contracts for refractory castable and brick recipe candidate slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "alumina_magnesia_ratio", "thermal_shock_cycles",
    "slag_basicity_index", "cold_crushing_strength",
)
SENTINEL_RECIPE_IDS: frozenset[str] = frozenset({"", "__PAD__", "__MASK__", "__SENTINEL__", "PAD", "NULL_RECIPE"})
INACTIVE_STATUSES: frozenset[str] = frozenset({"discontinued", "retired", "archived", "disabled", "deprecated", "obsolete"})


@dataclass(frozen=True)
class RecipeCandidate:
    """Single refractory castable or kiln brick candidate recipe observation."""

    recipe_id: str
    furnace_id: str
    zone_id: str
    shard_id: str
    campaign_ts: int
    seq_no: int
    alumina_magnesia_ratio: float
    thermal_shock_cycles: float
    slag_basicity_index: float
    cold_crushing_strength: float
    spall_resistance_label: float = 0.0
    status: str = "active"
    is_padding: bool = False
    sample_weight: float = 1.0

    def feature_vector(self) -> tuple[float, float, float, float]:
        """Return ordered 4-dimensional refractory material properties."""
        return (
            self.alumina_magnesia_ratio, self.thermal_shock_cycles,
            self.slag_basicity_index, self.cold_crushing_strength,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate into a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RecipeCandidate:
        """Construct a candidate record from raw JSON dictionary fields."""
        return cls(
            recipe_id=str(payload.get("recipe_id", "")),
            furnace_id=str(payload.get("furnace_id", "LF-01")),
            zone_id=str(payload.get("zone_id", "slag_line")),
            shard_id=str(payload.get("shard_id", "shard-default")),
            campaign_ts=int(payload.get("campaign_ts", 0)),
            seq_no=int(payload.get("seq_no", 0)),
            alumina_magnesia_ratio=float(payload.get("alumina_magnesia_ratio", 0.0)),
            thermal_shock_cycles=float(payload.get("thermal_shock_cycles", 0.0)),
            slag_basicity_index=float(payload.get("slag_basicity_index", 0.0)),
            cold_crushing_strength=float(payload.get("cold_crushing_strength", 0.0)),
            spall_resistance_label=float(payload.get("spall_resistance_label", 0.0)),
            status=str(payload.get("status", "active")),
            is_padding=bool(payload.get("is_padding", False)),
            sample_weight=float(payload.get("sample_weight", 1.0)),
        )


@dataclass(frozen=True)
class CampaignWindowSpec:
    """Causal campaign window and slicing policy for candidate retrieval."""

    window_cutoff_ts: int
    micro_batch_size: int = 4
    allowed_zones: tuple[str, ...] = ()
    window_start_ts: int | None = None

    def __post_init__(self) -> None:
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if self.window_start_ts is not None and self.window_start_ts > self.window_cutoff_ts:
            raise ValueError("window_start_ts cannot exceed window_cutoff_ts")


@dataclass(frozen=True)
class ExclusionStats:
    """Breakdown of candidates excluded prior to feature alignment."""

    total_received: int = 0
    active_kept: int = 0
    future_rejected: int = 0
    before_window_rejected: int = 0
    padding_masked: int = 0
    discontinued_masked: int = 0
    non_finite_rejected: int = 0
    zone_filtered: int = 0

    def to_dict(self) -> dict[str, int]:
        """Return counters as a plain integer dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class BatchSlice:
    """Deterministic micro-batch slice of active refractory recipe candidates."""

    slice_index: int
    total_slices: int
    window_cutoff_ts: int
    active_items: tuple[RecipeCandidate, ...]
    exclusion_stats: ExclusionStats
    zone_counts: dict[str, int] = field(default_factory=dict)
    canonical_digest: str = ""
