"""Versioned component metadata and device-local numeric catalogue arrays."""

from functools import lru_cache

from aerodeck.grammar.design import FIELD_INDEX
from aerodeck.grammar.parts import part_manifest

from .apc import REFS, read_per3


class Catalogue:
    """Manufacturer rows with SI values. Missing values are represented by None."""

    def __init__(self, manifest):
        self.motors = tuple(manifest["motors"])
        self.props = tuple(manifest["props"])
        self.cells = tuple(manifest["cells"])
        self.servos = tuple(manifest["servos"])
        self.escs = tuple(manifest["escs"])
        self.avionics = tuple(manifest["avionics"])
        self.wiring = tuple(manifest["wiring"])

    @lru_cache(maxsize=128)
    def _column(self, group, field, device, dtype, missing):
        import torch

        return torch.tensor([
            missing if row.get(field) is None else row[field]
            for row in getattr(self, group)
        ], device=device, dtype=dtype)

    def column(self, group, field, like, *, missing=float("nan")):
        return self._column(group, field, like.device, like.dtype, missing)

    def select(self, raw, name, group, field, *, missing=float("nan")):
        index = raw[..., FIELD_INDEX[name]].long()
        values = self.column(group, field, raw, missing=missing)
        return values[index]

    def prop_curve(self, index):
        """Native RPM stations, each with an array of J, Ct and Cp knots."""
        return read_per3(REFS / self.props[index]["file"])


@lru_cache(maxsize=1)
def load():
    return Catalogue(part_manifest())
