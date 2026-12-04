"""Geometry grammar and sampling for aero-deck design vectors."""

from .design import (
    AERO_SPEC, DESIGN_SPEC, FIELD_INDEX, N_FEATURES, N_RAW, RAW_FIELDS, RAW_INDEX,
    aero_features, channel_mask, control_max_deg, design_hash,
)
from .geometry import build_airplane, geometric_validity, layout_family
from .sampling import sample

__all__ = [
    "AERO_SPEC", "DESIGN_SPEC", "FIELD_INDEX", "N_FEATURES", "N_RAW", "RAW_FIELDS", "RAW_INDEX",
    "aero_features", "build_airplane", "channel_mask", "control_max_deg", "design_hash",
    "geometric_validity", "layout_family", "sample",
]
