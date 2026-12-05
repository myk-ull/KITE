"""A bank-seeded evolution strategy in raw aerodeck units."""

from math import ceil

import torch

from aerodeck.grammar.design import DESIGN_SPEC, RAW_FIELDS
from aerodeck.runtime.trust import LAYOUT_FAMILIES, layout_ids


def layout_mask(raw, layouts):
    allowed = torch.tensor([name in layouts for name in LAYOUT_FAMILIES], device=raw.device)
    return allowed[layout_ids(raw)]


class Search:
    def __init__(self, bank, trust, mutation_scale, elite_fraction, *, layouts=None):
        allowed = trust.allowed_layouts if layouts is None else set(trust.allowed_layouts).intersection(layouts)
        lo, hi = bank.new_tensor(trust.bounds).unbind(-1)
        self.bank = bank[layout_mask(bank, allowed) & ((bank >= lo) & (bank <= hi)).all(-1)]
        self.families = layout_ids(self.bank)
        self.layouts = [i for i, name in enumerate(LAYOUT_FAMILIES) if name in allowed]
        self.requested_layouts = layouts
        self.donors = {family: self.bank[self.families == family] for family in self.layouts}
        if not len(self.bank):
            raise ValueError("the training bank has no designs in the current trust box and layout allow-list")
        # Keep catalogued parts and UIUC foil fits intact. An absent surface
        # stays absent, and parent/donor interpolation preserves correlations.
        self.mutable = torch.tensor(
            [field.kind == "continuous" and field.group not in ("airfoils", "mission") for field in DESIGN_SPEC],
            device=bank.device,
        )
        self.presence = [
            i
            for i, field in enumerate(DESIGN_SPEC)
            if field.name == "second_area_ratio" or (field.name.endswith("_chord") and field.group == "controls")
        ]
        self.scale = mutation_scale
        self.elite_fraction = elite_fraction

    def propose(self, parents, population, generator):
        device = self.bank.device
        parent = parents[torch.randint(len(parents), (population,), device=device, generator=generator)]
        families = layout_ids(parent)
        donor = torch.empty_like(parent)
        for family in self.layouts:
            mask = families == family
            count = int(mask.sum())
            if count:
                rows = self.donors[family]
                if not len(rows):
                    rows = parents[layout_ids(parents) == family]
                donor[mask] = rows[torch.randint(len(rows), (count,), device=device, generator=generator)]
        # A single perturbation per vector preserves bank-derived correlations
        # across planform, fuselage, controls and powertrain geometry.
        fraction = torch.randn((population, 1), dtype=parent.dtype, device=device, generator=generator) * self.scale
        moved = parent + fraction * (donor - parent)
        moved = torch.where(self.mutable, moved, parent)
        moved[:, self.presence] = torch.where(parent[:, self.presence] == 0, 0, moved[:, self.presence])
        # Same-family donors do not guarantee the extrapolation stays in that family.
        return moved if self.requested_layouts is None else moved[layout_mask(moved, self.requested_layouts)]

    def select(self, parents, raw, fitness):
        layouts = layout_ids(raw)
        previous = layout_ids(parents)
        selected = []
        for family in self.layouts:
            previous_rows = parents[previous == family]
            rows = torch.where(layouts == family)[0]
            if len(rows):
                order = torch.argsort(fitness[rows], descending=True, stable=True)
                elites = raw[rows[order[: ceil(len(rows) * self.elite_fraction)]]]
                # Preserve each layout's sampling weight when shrinking to
                # within-layout elites. A newly scored layout contributes its elites.
                slots = torch.arange(max(len(previous_rows), len(elites)), device=raw.device)
                selected.append(elites[slots % len(elites)])
            else:
                selected.append(previous_rows)
        return torch.cat(selected)

    @staticmethod
    def mean(parents):
        return dict(zip(RAW_FIELDS, parents.mean(0).tolist(), strict=True))

    @staticmethod
    def layout_mix(parents):
        counts = layout_ids(parents).bincount(minlength=len(LAYOUT_FAMILIES))
        return {family: count / len(parents) for family, count in zip(LAYOUT_FAMILIES, counts.tolist(), strict=True)}
