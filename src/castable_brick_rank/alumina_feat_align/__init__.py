"""Shifted centered feature standardization and safe thermal-shock weighting."""

from castable_brick_rank.alumina_feat_align.contracts import (
    AlignedRecipeVector,
    AlignmentBatchReport,
    ZoneMomentProfile,
)
from castable_brick_rank.alumina_feat_align.service import (
    AluminaFeatureAligner,
    compute_safe_shock_weights,
    merge_zone_profiles,
)

__all__ = [
    "AlignedRecipeVector",
    "AlignmentBatchReport",
    "AluminaFeatureAligner",
    "ZoneMomentProfile",
    "compute_safe_shock_weights",
    "merge_zone_profiles",
]
