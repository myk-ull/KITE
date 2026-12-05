"""Ensemble mean, population spread, and geometry-space distance."""

from contextlib import nullcontext
from math import prod
from pathlib import Path

import torch
from torch import nn

from aerodeck import schema
from .model import AeroModel, CONTROL_HEAD_VERSION, TABLES

# Project choices: fixed landmark budget makes reset cost independent of corpus
# size; five neighbors are less sensitive to a single duplicate geometry.
LANDMARKS = 4096
NEIGHBORS = 5


class Ensemble(nn.Module):
    def __init__(self, members, landmarks, distance_threshold=float("inf"),
                 spread_threshold=float("inf"), *, grammar_metadata=True):
        super().__init__()
        if not members:
            raise ValueError("an ensemble needs at least one member")
        self.members = nn.ModuleList(members)
        self.grammar_metadata = grammar_metadata
        self.provenance = {}
        self.held_out = None
        self.register_buffer("landmarks", landmarks.float())
        self.register_buffer("distance_threshold", torch.as_tensor(distance_threshold).float())
        self.register_buffer("spread_threshold", torch.as_tensor(spread_threshold).float())

    def distance(self, features):
        if len(self.landmarks) == 0:
            return features.new_full((len(features),), float("inf"))
        # Matrix-multiply Euclidean distances in the grammar's normalized space.
        distances = torch.cdist(features.float(), self.landmarks,
                                compute_mode="use_mm_for_euclid_dist")
        return distances.topk(min(NEIGHBORS, len(self.landmarks)), largest=False).values.mean(-1)

    def forward(self, features, channel_mask=None, refs=None, *, uncertainty=True, table_std=True):
        if self.grammar_metadata and (channel_mask is None or refs is None):
            from .geometry import exact_metadata
            computed_mask, computed_refs = exact_metadata(features)
            channel_mask = computed_mask if channel_mask is None else channel_mask
            refs = computed_refs if refs is None else refs
        mean, moment, mask_votes = {}, {}, None
        # Project choice: bf16 matrix products on Ampere, matching training.
        # The coefficient predictions, moments and normalization stay fp32.
        autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if features.is_cuda and torch.cuda.is_bf16_supported() else nullcontext())
        with autocast:
            for count, model in enumerate(self.members, 1):
                output = model.predict_packed(features, channel_mask, refs)
                if channel_mask is None:
                    vote = output["mask"].to(torch.int32)
                    mask_votes = vote if mask_votes is None else mask_votes + vote
                for key in TABLES:
                    value = output[key]
                    if count == 1:
                        mean[key] = value
                    else:
                        if uncertainty:
                            delta = value - mean[key]
                            fraction = (count - 1) / count
                            moment[key] = (delta.square() * fraction if count == 2 else
                                           moment[key].addcmul(delta, delta, value=fraction))
                            mean[key] = mean[key].add(delta, alpha=1 / count)
                        else:
                            mean[key] = mean[key].lerp(value, 1 / count)
                if refs is None:
                    mean["refs"] = (output["refs"] if count == 1 else
                                    mean["refs"] + (output["refs"] - mean["refs"]) / count)
        first = self.members[0]
        if refs is not None:
            mean["refs"] = refs
        mean["mask"] = channel_mask.bool() if channel_mask is not None else 2 * mask_votes > len(self.members)
        mean["static"] = first.unpack_static(mean["static"])
        packed_controls = mean["controls"]
        mean["controls"] = first.unpack_controls(packed_controls)
        if channel_mask is None:
            mean["controls"] = mean["controls"] * mean["mask"][..., None, None, None, None]
        if uncertainty:
            normalized = []
            std = {}
            for key, extra in (("static", 3), ("rates", 2), ("controls", 3)):
                if len(self.members) == 1:
                    normalized.append(features.new_zeros((len(features),)))
                    if table_std:
                        std[key] = torch.zeros_like(mean[key])
                    continue
                variance = (moment[key] / len(self.members)).clamp_min(0)  # roundoff only
                scale = getattr(first, f"{key}_scale")
                if key == "static":
                    variance = first.unpack_static(variance, dispersion=True)
                if key == "controls":
                    scale = scale[first.packed_channels, first.packed_coeffs]
                    # Count both signs for each reflected entry. Zero deflection
                    # and forbidden pairs have zero variance but remain in the denominator.
                    weight = first.packed_multiplicity / scale.square()
                    value = (variance * weight[:, None, None, None]).flatten(1).sum(-1)
                else:
                    value = (variance / scale[(...,) + (None,) * extra].square()).flatten(1).sum(-1)
                sample_count = prod(mean[key].shape[1:])
                normalized.append(value / sample_count)
                if table_std:
                    deviation = variance.sqrt()
                    std[key] = first.unpack_controls(deviation, dispersion=True) if key == "controls" else deviation
            spread = torch.stack(normalized, dim=-1).mean(-1).sqrt()
            distance = self.distance(features)
            mean.update(std=std, spread=spread, distance=distance,
                        ood=(distance > self.distance_threshold) | (spread > self.spread_threshold))
        return mean


def validate_checkpoint(checkpoint):
    if checkpoint["schema_version"] != schema.SCHEMA_VERSION:
        raise ValueError("checkpoint uses a different aero-deck schema")
    if checkpoint.get("control_head_version") != CONTROL_HEAD_VERSION:
        raise ValueError("checkpoint predates the full control-coefficient head; train a new checkpoint")


def load_ensemble(ckpt, device="cpu"):
    checkpoint = torch.load(Path(ckpt), map_location="cpu", weights_only=True)
    validate_checkpoint(checkpoint)
    members = []
    for state in checkpoint["members"]:
        model = AeroModel(**checkpoint["model"])
        model.load_state_dict(state)
        members.append(model)
    ensemble = Ensemble(members, checkpoint["landmarks"], checkpoint["distance_threshold"],
                        checkpoint["spread_threshold"]).to(device).eval()
    ensemble.provenance.update(checkpoint.get("provenance", {}))
    ensemble.held_out = checkpoint.get("held_out")
    ensemble.split_policy = checkpoint.get("split_policy", "ood-holdouts")
    ensemble.split_layout_counts = checkpoint.get("split_layout_counts")
    return ensemble
