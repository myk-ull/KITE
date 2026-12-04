"""Table and stability-quantity objectives from sections 7.4 and 11."""

import numpy as np
import torch
from torch.nn import functional as F

from aerodeck import schema
from .model import ALPHA_DX, ALPHA_ZERO_FRACTION, ALPHA_ZERO_RIGHT, BETA_ZERO, DELTA_ZERO, DRAG

# Section 6.2 and A.2 identify the dense alpha samples as the attached-flow grid.
ATTACHED = (schema.ALPHA_DEG >= -10) & (schema.ALPHA_DEG <= 20)
ATTACHED_SLICE = slice(np.flatnonzero(ATTACHED)[0], np.flatnonzero(ATTACHED)[-1] + 1)
BETA_DX = float(schema.BETA_RAD[BETA_ZERO + 1])
DELTA_DX = float(schema.DELTA_NORM[DELTA_ZERO + 1])
# Project choice: regularize training ratios near zero lift slope and drag.
LIFT_REG = 0.05
DRAG_REG = 0.005
# Project choice: characteristic L/D used to scale the Section 7.4 residual.
LD_UNIT = 10


def at_alpha_zero(table):
    right = ALPHA_ZERO_RIGHT
    return torch.lerp(table[..., right - 1, :], table[..., right, :], ALPHA_ZERO_FRACTION)


def alpha_slopes(static):
    centre = static[:, :, :, BETA_ZERO]
    return (centre[:, :, ALPHA_ZERO_RIGHT] - centre[:, :, ALPHA_ZERO_RIGHT - 1]) / ALPHA_DX


def local_quantities(tables, deflection=None):
    """Local derivatives near alpha=beta=delta=0, independently at each grid speed."""
    static = tables["static"]
    slopes = alpha_slopes(static)
    beta = (static[:, :, :, BETA_ZERO + 1] - static[:, :, :, BETA_ZERO - 1]) / (2 * BETA_DX)
    controls = tables["controls"]
    minus, zero, plus = at_alpha_zero(controls[:, :, :, DELTA_ZERO - 1:DELTA_ZERO + 2]).unbind(3)
    power = (plus - minus) / (2 * DELTA_DX)
    # Section 7.3: an even response has zero centered slope. Its leading
    # local term is measured by the centered second difference at the knots.
    curvature = (plus + minus - 2 * zero) / DELTA_DX ** 2
    if deflection is not None:
        divisor = torch.where(deflection > 0, deflection, 1)[:, :, None, None]
        power = power / divisor
        curvature = curvature / divisor.square()
    return slopes, at_alpha_zero(beta), power, curvature


def derived(tables, *, for_training=False, deflection=None):
    slopes, beta, power, curvature = local_quantities(tables, deflection)
    lift, pitch = slopes[:, 0], slopes[:, 4]
    polar = tables["static"][:, :, :, BETA_ZERO]
    cd = polar[:, 1]
    if for_training:
        # Project choice: Tikhonov reciprocals keep gradients bounded near singular
        # slopes or drag. Acceptance/runtime use the unregularized physical formulas.
        inverse_lift = lift / (lift.square() + LIFT_REG ** 2)
        ratio = polar[:, 0] * cd / (cd.square() + DRAG_REG ** 2)
    else:
        inverse_lift = torch.where(lift != 0, lift.reciprocal(), torch.nan)
        ratio = torch.where(cd > 0, polar[:, 0] / cd, -torch.inf)
    return dict(CL_alpha=lift, Cm_alpha=pitch, neutral_chords=pitch * inverse_lift,
                Cn_beta=beta[:, 5], Cl_beta=beta[:, 3], power=power, curvature=curvature,
                CLmax=polar[:, 0].amax(dim=1), max_LD=ratio.amax(dim=1))


def _weight(table, attached, axis):
    shape = [1] * table.ndim
    shape[axis] = len(ATTACHED)
    # Project choice: weight dense-grid samples 4:1 for near-trim fidelity.
    return (1 + 3 * attached).reshape(shape)


def _drag_loss(model, prediction, target, attached):
    cd, truth = prediction["static"][:, DRAG], target["static"][:, DRAG]
    positive = truth > 0
    log_cd = cd.log()
    log_truth = torch.where(positive, truth, 1).log()
    weights = _weight(cd, attached, 1) * positive
    pointwise = F.smooth_l1_loss(log_cd, log_truth, reduction="none")
    log_error = (pointwise * weights).sum() / weights.sum().clamp_min(1)

    # Section 7.4: use the same neutral-control attached polar as the envelope.
    # Supervise CD where the truth polar attains its minimum and its best L/D,
    # and also discourage spurious L/D maxima elsewhere in the prediction.
    neutral_truth = truth[:, :, BETA_ZERO]
    neutral_positive = positive[:, :, BETA_ZERO]
    neutral = (slice(None), ATTACHED_SLICE, BETA_ZERO)
    cd, truth, positive = cd[neutral], truth[neutral], positive[neutral]
    log_cd, log_truth = log_cd[neutral], log_truth[neutral]
    truth_ld = target["static"][:, 0, ATTACHED_SLICE, BETA_ZERO] / torch.where(positive, truth, 1)
    pred_lift = prediction["static"][:, 0, ATTACHED_SLICE, BETA_ZERO].detach()
    pred_ld = pred_lift / cd
    valid = positive.any(dim=1)
    min_cd = truth.masked_fill(~positive, torch.inf).argmin(dim=1, keepdim=True)
    max_ld = truth_ld.masked_fill(~positive, -torch.inf).argmax(dim=1, keepdim=True)
    picks = torch.cat((min_cd, max_ld), dim=1)
    extremes = F.smooth_l1_loss(log_cd.gather(1, picks), log_truth.gather(1, picks), reduction="none")
    extreme_error = (extremes * valid[:, None]).sum() / (valid.sum().clamp_min(1) * picks.shape[1])
    truth_peak = torch.where(valid, truth_ld.masked_fill(~positive, -torch.inf).amax(dim=1), 0)
    pred_peak = torch.where(valid, pred_ld.masked_fill(~positive, -torch.inf).amax(dim=1), 0)
    peak = F.smooth_l1_loss(pred_peak / LD_UNIT, truth_peak / LD_UNIT, reduction="none")
    peak_error = (peak * valid).sum() / valid.sum().clamp_min(1)

    # Section 6.2 stores signed increments. Compare them in units of the
    # neutral drag at the same knot so low-drag errors remain visible.
    pred_delta = prediction["controls"][:, :, DRAG]
    delta_cd = pred_delta - target["controls"][:, :, DRAG]
    scaled = delta_cd / torch.where(neutral_positive, neutral_truth, 1)[:, None, None]
    valid_delta = target["mask"][:, :, None, None, None] & neutral_positive[:, None, None]
    # The exact zero-deflection knot adds no supervision to this mean.
    nonzero = torch.arange(len(schema.DELTA_NORM), device=cd.device) != DELTA_ZERO
    valid_delta = valid_delta & nonzero[None, None, :, None, None]
    weights = _weight(delta_cd, attached, 3) * valid_delta
    delta_error = (F.smooth_l1_loss(scaled, torch.zeros_like(scaled), reduction="none")
                   * weights).sum() / weights.sum().clamp_min(1)
    # Section 7.4 also supervises control response near neutral. Use the
    # original absolute CD power scale alongside the relative grid loss.
    lo, hi = at_alpha_zero(delta_cd[:, :, DELTA_ZERO - 1:DELTA_ZERO + 2:2]).unbind(2)
    response = torch.where(model.even[:, DRAG, None], 0.5 * (hi + lo), 0.5 * (hi - lo))
    response = response / model.controls_scale[:, DRAG, None]
    power_loss = F.smooth_l1_loss(response, torch.zeros_like(response), reduction="none")
    power_error = (power_loss * target["mask"][..., None]).sum() / (
        target["mask"].sum().clamp_min(1) * response.shape[-1])
    # Project choice: retain stability supervision while emphasizing the
    # drag polar. Give the signed control increments a smaller extra weight.
    return log_error + 0.5 * extreme_error + peak_error + 0.25 * delta_error + power_error


def loss_terms(model, prediction, target, attached, *, objective="legacy"):
    drag_error = None
    if objective == "drag":
        drag_error = _drag_loss(model, prediction, target, attached)
        # Keep every gradient into the original encoder and heads identical
        # to the stability recipe. Only the dedicated head learns this loss.
        prediction = prediction | prediction["legacy_drag"]
    table_loss = 0
    for key, alpha_axis, extra in (("static", 2, 3), ("rates", 2, 2), ("controls", 4, 3)):
        scale = getattr(model, f"{key}_scale")[(...,) + (None,) * extra]
        square = ((prediction[key] - target[key]) / scale).square()
        weight = _weight(square, attached, alpha_axis)
        if key == "controls":
            allowed = target["mask"][:, :, None] & model.allowed[None]
            weight = weight * allowed[..., None, None, None]
        table_loss = table_loss + (square * weight).mean() / weight.mean().clamp_min(
            torch.finfo(square.dtype).eps
        )

    pred_q = derived(prediction, for_training=True)
    true_q = derived(target, for_training=True)
    # Project choice: characteristic units and Huber penalties limit the impact
    # of near-singular lift slopes; the same scaling applies to all members.
    terms = (("CL_alpha", 4), ("Cm_alpha", 1), ("Cn_beta", 0.2), ("Cl_beta", 0.2),
             ("CLmax", 1), ("max_LD", LD_UNIT))
    aux = sum(F.smooth_l1_loss(pred_q[key] / unit, true_q[key] / unit) for key, unit in terms)
    # Express the quadratic and linear terms on the same scale by evaluating
    # their effect divided by delta at the first nonzero deflection knot.
    even = model.even[..., None]
    pred_power = torch.where(even, 0.5 * DELTA_DX * pred_q["curvature"], pred_q["power"])
    true_power = torch.where(even, 0.5 * DELTA_DX * true_q["curvature"], true_q["power"])
    if objective in ("stability", "drag"):
        lift = true_q["CL_alpha"]
        pitch_error = pred_q["Cm_alpha"] - true_q["Cm_alpha"]
        lift_error = pred_q["CL_alpha"] - lift
        # Keep the two slopes consistent with the truth neutral point. Scale
        # the error using truth CL_alpha so the fitted denominator cannot
        # create steep gradients at the start of training. The norm also
        # downweights ill-conditioned targets with weak measured lift.
        lever = true_q["neutral_chords"]
        direction_error = (pitch_error - lever * lift_error) / (1 + lever.square()).sqrt()
        # Project choice: order-one stability penalties and per-pair control
        # scaling give local control powers a comparable weight to table RMS.
        aux = aux + F.smooth_l1_loss(direction_error, torch.zeros_like(direction_error))
        unit = model.controls_scale[..., None]
        pred_power, true_power = pred_power * DELTA_DX / unit, true_power * DELTA_DX / unit
        aux_weight = 1.0
    else:
        # Project choice: legacy neutral-point loss uses chords directly.
        aux = aux + F.smooth_l1_loss(pred_q["neutral_chords"] / 0.2, true_q["neutral_chords"] / 0.2)
        aux_weight = 0.2
    powers = F.smooth_l1_loss(pred_power, true_power, reduction="none")
    allowed = (target["mask"][:, :, None] & model.allowed[None])[..., None]
    aux = aux + (powers * allowed).sum() / (allowed.sum() * powers.shape[-1]).clamp_min(1)
    mask_loss = F.binary_cross_entropy_with_logits(prediction["mask_logits"], target["mask"].float())
    refs_loss = F.mse_loss(prediction["refs_pred"] / model.refs_scale, target["refs"] / model.refs_scale)
    # Project choice: retain table fidelity while giving derived and metadata terms direct supervision.
    return table_loss + aux_weight * aux + 0.1 * (mask_loss + refs_loss), drag_error


def loss(model, prediction, target, attached, *, objective="legacy"):
    base, drag = loss_terms(model, prediction, target, attached, objective=objective)
    return base if drag is None else base + drag
