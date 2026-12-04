"""Structured aerodynamic heads. Tensor axis order follows schema.py."""

from math import prod

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aerodeck import schema

TABLES = ("static", "rates", "controls")
LONG = tuple(schema.COEFFS.index(x) for x in ("CL", "CD", "Cm"))
LAT = tuple(schema.COEFFS.index(x) for x in ("CY", "Cl", "Cn"))
# Section 7.3 and Appendix A.3. At beta=0 the same parity as the
# antisymmetric channels applies to a centered rudder or a mirror-symmetric
# twin-fin rudder pair: reflecting the aircraft reverses rudder deflection.
SYMMETRIC_CHANNELS = (0, 2, 5)
CONTROL_COEFFS = tuple(LONG if c in SYMMETRIC_CHANNELS else tuple(range(len(schema.COEFFS)))
                       for c in range(len(schema.CHANNELS)))
CONTROL_PAIRS = tuple((c, k) for c, coeffs in enumerate(CONTROL_COEFFS) for k in coeffs)
SYMMETRIC_PAIRS = tuple(pair for pair in CONTROL_PAIRS if pair[0] in SYMMETRIC_CHANNELS)
# Store positive deflections for all pairs, plus independent negative deflections
# for symmetric channels. Within each half the index increases with |delta|.
PACKED_PAIRS = CONTROL_PAIRS + SYMMETRIC_PAIRS
BETA_ZERO = len(schema.BETA_RAD) // 2
DRAG = schema.COEFFS.index("CD")
DELTA_ZERO = len(schema.DELTA_NORM) // 2
ALPHA_ZERO_RIGHT = int(np.searchsorted(schema.ALPHA_RAD, 0))
ALPHA_DX = float(np.diff(schema.ALPHA_RAD)[ALPHA_ZERO_RIGHT - 1])
ALPHA_ZERO_FRACTION = -float(schema.ALPHA_RAD[ALPHA_ZERO_RIGHT - 1]) / ALPHA_DX
STATIC_HALF = (len(schema.COEFFS), len(schema.ALPHA_RAD), BETA_ZERO + 1, len(schema.V_MS))
CONTROL_PACKED = (len(PACKED_PAIRS), DELTA_ZERO, *schema.CONTROLS_SHAPE[-2:])
CONTROL_HEAD_VERSION = 2  # Project choice: reject the incompatible three-coefficient head.


def control_structure(device=None):
    """Allowed channel/coefficient pairs for controls, in schema order."""
    return torch.tensor([[k in coeffs for k in range(len(schema.COEFFS))]
                         for coeffs in CONTROL_COEFFS], device=device)


def even_controls(device=None):
    """Pairs whose leading local response is even in deflection."""
    return torch.tensor([[c not in SYMMETRIC_CHANNELS and k in LONG
                          for k in range(len(schema.COEFFS))]
                         for c in range(len(schema.CHANNELS))], device=device)


def _control_layout():
    indices, signs = [], []
    for c, coeffs in enumerate(CONTROL_COEFFS):
        for k in range(len(schema.COEFFS)):
            for d in range(-DELTA_ZERO, DELTA_ZERO + 1):
                if k not in coeffs or d == 0:
                    indices.append(0)
                    signs.append(0)
                    continue
                pair = (c, k)
                if d < 0 and c in SYMMETRIC_CHANNELS:
                    row = len(CONTROL_PAIRS) + SYMMETRIC_PAIRS.index(pair)
                else:
                    row = CONTROL_PAIRS.index(pair)
                indices.append(row * DELTA_ZERO + abs(d) - 1)
                signs.append(-1 if d < 0 and k in LAT else 1)
    return torch.tensor(indices), torch.tensor(signs, dtype=torch.float32)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                   nn.SiLU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.block(x)


class FieldHead(nn.Module):
    """Coordinate decoder with a learned separable geometry/coordinate interaction."""

    def __init__(self, width, rank, groups, n_coeff, axes):
        super().__init__()
        self.groups = groups
        self.n_coeff = n_coeff
        self.rank = rank
        self.geometry = nn.Linear(width, groups * n_coeff * rank)
        self.coordinates = nn.Sequential(nn.Linear(len(axes), width), nn.SiLU(),
                                         nn.Linear(width, width), nn.SiLU(),
                                         nn.Linear(width, rank))
        self.register_buffer("grid", torch.stack(torch.meshgrid(
            *(torch.as_tensor(axis, dtype=torch.float32) for axis in axes), indexing="ij"
        ), dim=-1), persistent=False)

    def forward(self, latent, points=None):
        points = self.grid if points is None else points
        basis = self.coordinates(points.reshape(-1, points.shape[-1]))
        geom = self.geometry(latent).reshape(-1, self.groups * self.n_coeff, self.rank)
        values = geom @ basis.T
        return values.reshape(latent.shape[0], self.groups, self.n_coeff, *points.shape[:-1])


class AeroModel(nn.Module):
    """A residual geometry encoder with fixed-grid or coordinate-conditioned heads."""

    # Project choice: size balances expressivity against throughput on the 3090.
    def __init__(self, features, width=192, depth=3, kind="grid", field_rank=48,
                 local_static=False, log_drag=False):
        super().__init__()
        self.config = dict(features=features, width=width, depth=depth, kind=kind,
                           field_rank=field_rank, local_static=local_static, log_drag=log_drag)
        if local_static and kind != "grid":
            raise ValueError("the local static basis requires the fixed grid")
        if log_drag and kind != "grid":
            raise ValueError("the log-drag reference requires the fixed grid")
        self.encoder = nn.Sequential(nn.Linear(features, width), nn.SiLU(),
                                     *(Residual(width) for _ in range(depth)), nn.LayerNorm(width))
        if kind == "grid":
            self.static_head = nn.Linear(width, prod(STATIC_HALF))
            self.rates_head = nn.Linear(width, prod(schema.RATES_SHAPE))
            self.controls_head = nn.Linear(width, prod(CONTROL_PACKED))
        elif kind == "field":
            # Project choice: keep coordinate inputs order-one for the MLP.
            alpha = schema.ALPHA_RAD / max(schema.ALPHA_RAD)
            beta = schema.BETA_RAD[BETA_ZERO:] / max(schema.BETA_RAD)
            speeds = schema.V_MS / max(schema.V_MS)
            self.static_head = FieldHead(width, field_rank, 1, len(schema.COEFFS),
                                         (alpha, beta, speeds))
            self.rates_head = FieldHead(width, field_rank, 1, len(schema.RATE_COEFFS),
                                        (alpha, speeds))
            self.controls_head = FieldHead(width, field_rank, 1, len(CONTROL_PAIRS),
                                           (schema.DELTA_NORM, alpha, speeds))
        else:
            raise ValueError(f"unknown architecture {kind!r}")
        self.meta = nn.Linear(width, len(schema.CHANNELS) + len(schema.REF_FIELDS))
        self.register_buffer("lateral", torch.tensor([i in LAT for i in range(len(schema.COEFFS))]))
        if local_static:
            self.register_buffer("local_coeff", torch.tensor([key in ("CL", "Cm") for key in schema.COEFFS]),
                                 persistent=False)
        indices, signs = _control_layout()
        self.register_buffer("control_index", indices, persistent=False)
        self.register_buffer("control_sign", signs, persistent=False)
        self.register_buffer("allowed", control_structure(), persistent=False)
        self.register_buffer("even", even_controls(), persistent=False)
        self.register_buffer("packed_channels", torch.tensor([c for c, _ in PACKED_PAIRS]), persistent=False)
        self.register_buffer("packed_coeffs", torch.tensor([k for _, k in PACKED_PAIRS]), persistent=False)
        self.register_buffer("packed_multiplicity", torch.tensor(
            [1 if c in SYMMETRIC_CHANNELS else 2 for c, _ in PACKED_PAIRS]), persistent=False)
        if kind == "field":
            self.register_buffer("field_index", torch.tensor([
                CONTROL_PAIRS.index((c, k)) if k in coeffs else 0
                for c, coeffs in enumerate(CONTROL_COEFFS) for k in range(len(schema.COEFFS))
            ]), persistent=False)
            self.register_buffer("field_symmetric", torch.tensor([
                c in SYMMETRIC_CHANNELS for c, _ in CONTROL_PAIRS
            ]), persistent=False)
            self.register_buffer("field_lateral", torch.tensor([
                k in LAT for _, k in CONTROL_PAIRS
            ]), persistent=False)
            self.register_buffer("field_negative", torch.tensor([
                CONTROL_PAIRS.index(pair) for pair in SYMMETRIC_PAIRS
            ]), persistent=False)
        for key, shape in (("static", (len(schema.COEFFS),)),
                           ("rates", (len(schema.RATE_COEFFS),)),
                           ("controls", schema.CONTROLS_SHAPE[:2]), ("refs", schema.REFS_SHAPE)):
            self.register_buffer(f"{key}_scale", torch.ones(shape))
        if log_drag:
            self.register_buffer("packed_drag_rows", torch.tensor([
                i for i, (_, k) in enumerate(PACKED_PAIRS) if k == DRAG
            ]), persistent=False)
            # Project choice: center the log head on the training geometric mean
            # at each grid point. This separates the typical polar from its
            # design-specific variation without imposing a drag floor.
            self.register_buffer("drag_reference", torch.ones(STATIC_HALF[1:]))
            # Project choice: one residual block lets the drag head learn its
            # own geometry features alongside the stability representation.
            self.drag_head = nn.Sequential(
                nn.Linear(features + width, width), nn.SiLU(), Residual(width),
                nn.LayerNorm(width),
                nn.Linear(width, prod(STATIC_HALF[1:]) + len(self.packed_drag_rows) * prod(CONTROL_PACKED[1:])),
            )
            self.register_buffer("static_drag_index", torch.tensor([DRAG]), persistent=False)

    def set_scales(self, scales):
        for key, value in scales.items():
            getattr(self, f"{key}_scale").copy_(value)

    def set_drag_reference(self, reference):
        self.drag_reference.copy_(reference)

    @staticmethod
    def _positive_drag(static):
        cl, cd, cy, roll, cm, cn = static.unbind(dim=1)
        return torch.stack((cl, F.softplus(cd), cy, roll, cm, cn), dim=1)

    def query(self, features, table, *, alpha, speed, beta=None, delta_norm=None,
              channel_mask=None):
        """Query a field ablation at shared, broadcastable physical coordinates.

        Angles are in radians, speed in m/s, and controls use normalized
        deflections. All channels are returned in schema order.
        """
        if self.config["kind"] != "field":
            raise ValueError("arbitrary coordinates require the field architecture")
        latent = self.encoder(features)
        a_max = max(schema.ALPHA_RAD)
        b_max = max(schema.BETA_RAD)
        v_max = max(schema.V_MS)
        device = features.device

        def coordinates(*values):
            tensors = [torch.as_tensor(value, device=device, dtype=features.dtype) for value in values]
            return torch.stack(torch.broadcast_tensors(*tensors), dim=-1)

        a = torch.as_tensor(alpha, device=device) / a_max
        v = torch.as_tensor(speed, device=device) / v_max
        if table == "static":
            if beta is None:
                raise ValueError("a static field query requires beta")
            beta = torch.as_tensor(beta, device=device)
            samples = coordinates(a, beta.abs() / b_max, v)
            zero = torch.cat((samples[..., :1], torch.zeros_like(samples[..., 1:2]), samples[..., 2:]), -1)
            raw = self.static_head(latent, samples)[:, 0].float()
            baseline = self.static_head(latent, zero)[:, 0].float()
            dims = (None,) * (raw.ndim - 2)
            lateral = self.lateral[(None, slice(None), *dims)]
            sign = torch.broadcast_to(beta.sign(), raw.shape[2:])
            positive = self._positive_drag(raw)
            return torch.where(lateral, (raw - baseline) * sign, positive) * self.static_scale[(..., *dims)]
        if table == "rates":
            raw = self.rates_head(latent, coordinates(a, v))[:, 0].float()
            return raw * self.rates_scale[(...,) + (None,) * (raw.ndim - 2)]
        if table == "controls":
            if delta_norm is None:
                raise ValueError("a controls field query requires delta_norm")
            delta = torch.as_tensor(delta_norm, device=device, dtype=features.dtype)
            points = torch.stack((coordinates(delta, a, v), coordinates(delta.abs(), a, v),
                                  coordinates(torch.zeros_like(delta), a, v)))
            signed, positive, zero = self.controls_head(latent, points)[:, 0].float().unbind(2)
            dims = (None,) * (signed.ndim - 2)
            sign = torch.where(self.field_lateral[(None, ..., *dims)], delta.sign(), 1)
            values = torch.where(self.field_symmetric[(None, ..., *dims)],
                                 signed - zero, (positive - zero) * sign)
            values = values.index_select(1, self.field_index).unflatten(1, schema.CONTROLS_SHAPE[:2])
            mask = channel_mask
            if mask is None:
                mask = self.meta(latent)[:, :len(schema.CHANNELS)] >= 0
            valid = (mask[:, :, None].bool() & self.allowed[None])[(..., *dims)]
            valid = valid & (delta != 0)
            return (values * self.controls_scale[(..., *dims)]).masked_fill(~valid, 0)
        raise ValueError(f"unknown table {table!r}")

    def unpack_static(self, static, *, dispersion=False):
        zero = static[:, :, :, :1] * (~self.lateral)[None, :, None, None, None]
        positive = static[:, :, :, 1:]
        sign = 1 if dispersion else torch.where(self.lateral, -1, 1)[None, :, None, None, None]
        return torch.cat((positive.flip(3) * sign, zero, positive), dim=3)

    def unpack_controls(self, packed, *, dispersion=False):
        values = packed.flatten(1, 2).index_select(1, self.control_index)
        sign = self.control_sign[None, :, None, None]
        if dispersion:
            sign = sign.abs()
        values = (values * sign).masked_fill(sign == 0, 0)
        return values.unflatten(1, schema.CONTROLS_SHAPE[:3])

    def _decode_local_static(self, static):
        # Project choice: encode the value at alpha zero and the local slope
        # in separate logits. A slope of four normalized units per radian
        # initializes the difference at the order of one attached-flow step.
        right = ALPHA_ZERO_RIGHT
        base, slope = static[:, :, right - 1:right + 1].unbind(2)
        increment = (4 * ALPHA_DX) * slope
        local = self.local_coeff[None, :, None, None]
        lo = torch.where(local, base - ALPHA_ZERO_FRACTION * increment, base)
        hi = torch.where(local, base + (1 - ALPHA_ZERO_FRACTION) * increment, slope)
        return torch.cat((static[:, :, :right - 1], lo.unsqueeze(2), hi.unsqueeze(2),
                          static[:, :, right + 1:]), dim=2)

    def predict_packed(self, features, channel_mask=None, refs=None, *, training_tables=False):
        latent = self.encoder(features)
        n = len(features)
        # Physical transforms and the loss stay in float32 under autocast.
        static = self.static_head(latent).reshape(n, *STATIC_HALF).float()
        if self.config["local_static"]:
            static = self._decode_local_static(static)
        static = self._positive_drag(static)
        if self.config["kind"] == "field":
            static = torch.where(self.lateral[None, :, None, None, None],
                                 static - static[:, :, :, :1], static)
        static = static * self.static_scale[:, None, None, None]
        rates = self.rates_head(latent).reshape(n, *schema.RATES_SHAPE).float()
        controls = self.controls_head(latent).float()
        if self.config["kind"] == "field":
            controls = controls[:, 0]
            controls = controls - controls[:, :, DELTA_ZERO:DELTA_ZERO + 1]
            packed = torch.cat((controls[:, :, DELTA_ZERO + 1:],
                                controls[:, :, :DELTA_ZERO].index_select(1, self.field_negative).flip(2)), 1)
        else:
            # Fixed-grid weights directly predict differences from the neutral
            # reference, whose value is fixed at zero when unpacking.
            packed = controls.reshape(n, *CONTROL_PACKED)
        mask_logits, refs_normalized = self.meta(latent).float().split(
            (len(schema.CHANNELS), len(schema.REF_FIELDS)), dim=-1
        )
        # Runtime supplies the exact grammar mask. The feature-only fallback
        # uses the classifier's project-choice probability threshold of 0.5.
        mask = (mask_logits >= 0) if channel_mask is None else channel_mask.bool()
        refs_pred = refs_normalized * self.refs_scale
        scale = self.controls_scale[self.packed_channels, self.packed_coeffs]
        active = mask.index_select(1, self.packed_channels)[..., None, None, None]
        controls = (packed * scale[..., None, None, None]).masked_fill(~active, 0)
        legacy_drag = None
        if self.config["log_drag"]:
            if training_tables:
                legacy_drag = dict(static=static, controls=controls)
            # Keep the stability loss's training gradients. Inference still
            # supports differentiating drag with respect to the geometry.
            shared = latent.detach() if training_tables else latent
            logits = self.drag_head(torch.cat((features, shared), dim=-1)).float()
            log_cd, log_ratio = logits.split(
                (prod(STATIC_HALF[1:]), len(self.packed_drag_rows) * prod(CONTROL_PACKED[1:])), dim=-1
            )
            cd = log_cd.reshape(n, *STATIC_HALF[1:]).exp() * self.drag_reference
            static = static.index_copy(1, self.static_drag_index, cd[:, None])
            log_ratio = log_ratio.reshape(n, len(self.packed_drag_rows), *CONTROL_PACKED[1:])
            # Section 6.2 expresses control drag as a signed increment at
            # beta=0. Reconstruct it from a log ratio of deflected to neutral
            # drag, preserving positivity for each single-control polar.
            neutral_cd = cd[:, None, None, :, 0]
            log_ratio = log_ratio.masked_fill(~active.index_select(1, self.packed_drag_rows), 0)
            drag_delta = neutral_cd * log_ratio.expm1()
            controls = controls.index_copy(1, self.packed_drag_rows, drag_delta)
        output = dict(static=static, rates=rates * self.rates_scale[:, None, None],
                      controls=controls, mask=mask, refs=refs_pred if refs is None else refs,
                      mask_logits=mask_logits, refs_pred=refs_pred)
        if legacy_drag is not None:
            output["legacy_drag"] = legacy_drag
        return output

    def forward(self, features, channel_mask=None, refs=None, *, training_tables=False):
        out = self.predict_packed(features, channel_mask, refs, training_tables=training_tables)
        out["static"] = self.unpack_static(out["static"])
        out["controls"] = self.unpack_controls(out["controls"])
        if "legacy_drag" in out:
            legacy = out["legacy_drag"]
            legacy["static"] = self.unpack_static(legacy["static"])
            legacy["controls"] = self.unpack_controls(legacy["controls"])
        return out
