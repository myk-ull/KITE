"""Bank-seeded mutation and recombination in calibrated trust-box units."""

from math import ceil

import torch

from aerodeck.grammar.design import CHANNELS, DESIGN_SPEC, FIELD_INDEX, RAW_FIELDS, channel_mask
from aerodeck.runtime.trust import LAYOUT_FAMILIES, layout_ids

DEFAULT_MUTATION_SCALE = 0.025  # OPEN: initial standard deviation per mutable trust-box coordinate.


def layout_mask(raw, layouts):
    allowed = torch.tensor([name in layouts for name in LAYOUT_FAMILIES], device=raw.device)
    return allowed[layout_ids(raw)]


class Search:
    def __init__(self, bank, trust, mutation_scale, elite_fraction, *, layouts=None):
        allowed = trust.allowed_layouts if layouts is None else set(trust.allowed_layouts).intersection(layouts)
        self.lo, self.hi = bank.new_tensor(trust.bounds).unbind(-1)
        self.width = self.hi - self.lo
        self.unit = torch.where(self.width > 0, self.width, 1)
        self.bank = bank[layout_mask(bank, allowed) & ((bank >= self.lo) & (bank <= self.hi)).all(-1)]
        self.layouts = [i for i, name in enumerate(LAYOUT_FAMILIES) if name in allowed]
        if not len(self.bank):
            raise ValueError("the training bank has no designs in the current trust box and layout allow-list")
        self.mutable = torch.tensor(
            [field.kind == "continuous" and field.group not in ("airfoils", "mission") for field in DESIGN_SPEC],
            device=bank.device,
        ) & (self.width > 0)
        self.second = [i for i, field in enumerate(DESIGN_SPEC) if field.group == "second"]
        self.fin = [i for i, field in enumerate(DESIGN_SPEC) if field.group == "vertical"]
        self.controls = [
            FIELD_INDEX[f"{channel}_{suffix}"]
            for channel in CHANNELS
            for suffix in ("chord", "start", "end", "max")
        ]
        self.presence = [FIELD_INDEX["second_area_ratio"], *self.controls[::4]]
        self.scale = mutation_scale
        self.elite_fraction = elite_fraction

    def active_fields(self, raw):
        """Preserve catalogue choices, foil fits, mission fields and absent geometry."""
        active = self.mutable.expand_as(raw).clone()
        active[:, self.second] &= raw[:, FIELD_INDEX["second_area_ratio"], None] > 0
        active[:, self.fin] &= raw[:, FIELD_INDEX["fin_count"], None] > 0
        active[:, self.controls] &= channel_mask(raw).repeat_interleave(4, dim=1)
        return active

    def distance(self, parent, child):
        """RMS change relative to the trust width of each active field."""
        active = self.active_fields(parent)
        delta = torch.where(active, (child - parent) / self.unit, 0)
        return (delta.square().sum(1) / active.sum(1).clamp_min(1)).sqrt()

    def propose(self, parents, population, generator):
        device = self.bank.device
        parent_ids = torch.randint(len(parents), (population,), device=device, generator=generator)
        parent = parents[parent_ids]
        parent_families = layout_ids(parents)
        families = parent_families[parent_ids]
        mate = torch.empty_like(parent)
        for family in self.layouts:
            mask = families == family
            count = int(mask.sum())
            if count:
                rows = parents[parent_families == family]
                mate[mask] = rows[torch.randint(len(rows), (count,), device=device, generator=generator)]

        active = self.active_fields(parent)
        parent_unit = (parent - self.lo) / self.unit
        direction = torch.where(active & self.active_fields(mate), (mate - parent) / self.unit, 0)
        rms = (direction.square().sum(1, keepdim=True) / active.sum(1, keepdim=True).clamp_min(1)).sqrt()
        # Convex recombination contributes at most one mutation sigma in RMS units.
        weight = torch.rand((population, 1), dtype=parent.dtype, device=device, generator=generator)
        center = parent_unit + weight * (self.scale / rms.clamp_min(self.scale)) * direction
        noise = torch.randn(parent.shape, dtype=parent.dtype, device=device, generator=generator)
        reflected = 1 - ((center + noise * self.scale).remainder(2) - 1).abs()
        moved = (self.lo + reflected * self.width).clamp(self.lo, self.hi)
        moved = torch.where(active, moved, parent)
        # Reflection can land exactly on the zero that encodes an absent surface.
        present_values = moved[:, self.presence]
        moved[:, self.presence] = torch.where(present_values > 0, present_values, parent[:, self.presence])

        same_layout = layout_ids(moved) == families
        moved, parent = moved[same_layout], parent[same_layout]
        if len(moved):
            mean_distance = self.distance(parent, moved).mean().item()
            print(
                f"proposals: {len(moved)}/{population} within parent layout, "
                f"mean normalized parent-to-child RMS {mean_distance:.4f}",
                flush=True,
            )
        return moved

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
                selected.append(elites)
            else:
                # Keep a parent for layouts absent from this scoring panel.
                selected.append(previous_rows[:1])
        return torch.cat(selected)

    @staticmethod
    def mean(parents):
        return dict(zip(RAW_FIELDS, parents.mean(0).tolist(), strict=True))

    @staticmethod
    def layout_mix(parents):
        counts = layout_ids(parents).bincount(minlength=len(LAYOUT_FAMILIES))
        return {family: count / len(parents) for family, count in zip(LAYOUT_FAMILIES, counts.tolist(), strict=True)}
