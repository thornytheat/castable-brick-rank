"""Refractory lining candidate batching, causal windowing, and mask isolation."""

from castable_brick_rank.lining_req_batch.contracts import (
    FEATURE_NAMES,
    INACTIVE_STATUSES,
    SENTINEL_RECIPE_IDS,
    BatchSlice,
    CampaignWindowSpec,
    ExclusionStats,
    RecipeCandidate,
)
from castable_brick_rank.lining_req_batch.service import (
    LiningRequestBatcher,
    canonical_candidate_key,
    load_campaign_payload,
)

__all__ = [
    "FEATURE_NAMES",
    "INACTIVE_STATUSES",
    "SENTINEL_RECIPE_IDS",
    "BatchSlice",
    "CampaignWindowSpec",
    "ExclusionStats",
    "LiningRequestBatcher",
    "RecipeCandidate",
    "canonical_candidate_key",
    "load_campaign_payload",
]
