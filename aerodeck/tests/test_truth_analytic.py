import math

import numpy as np
import pytest
import torch

from aerodeck.analytic import alpha_dot, catalogue
from aerodeck.analytic.apc import extract_manifest
from aerodeck.analytic.mass import mass_properties
from aerodeck.analytic.powertrain import _curve_arrays, _prop_coefficients, tables
from aerodeck.grammar import FIELD_INDEX, sample
from aerodeck.grammar.geometry import reference_values


def test_catalogue_joins_and_sources():
    cat = catalogue.load()
    assert len(cat.motors) >= 10 and len(cat.props) > 300 and len(cat.cells) >= 5
    assert min(len(cat.servos), len(cat.escs), len(cat.avionics)) >= 5
    assert any(cell["chemistry"] == "LiPo" for cell in cat.cells)
    for group in ("motors", "props", "cells", "servos", "escs", "avionics", "wiring"):
        assert all(row["source"].startswith("https://") for row in getattr(cat, group))
    raw_props, _ = extract_manifest()
    assert tuple(raw_props) == cat.props
    prop = next(row for row in cat.props if row["id"] == "10x7E")
    assert prop["mass_kg"] == pytest.approx(.020003319)
    assert prop["diameter_m"] == pytest.approx(.254)
    assert prop["pitch_m"] == pytest.approx(.1778)
    assert prop["rpm_max"] == 15000


def test_mass_inertia_differentiable_and_battery_solution():
    cat = catalogue.load()
    raw = torch.tensor(sample(1, phase="seed"), dtype=torch.float64).requires_grad_()
    ref = torch.stack(reference_values(raw), -1)
    x_np = torch.tensor([-.69], dtype=raw.dtype)
    result = mass_properties(raw, x_np, cat)
    assert result["balance_ok"].item()
    torch.testing.assert_close(result["cg"][:, 0], x_np + raw[:, FIELD_INDEX["static_margin"]] * ref[:, 2])
    torch.testing.assert_close(result["inertia"], result["inertia"].transpose(-1, -2))
    assert torch.linalg.eigvalsh(result["inertia"]).min() > 0
    assert 0 < result["spar_mass"].item() < result["mass"].item()
    result["mass"].sum().backward()
    assert torch.isfinite(raw.grad).all()
    assert raw.grad[0, FIELD_INDEX["wing_span"]] > 0
    infeasible = mass_properties(raw.detach(), x_np - 2, cat)
    assert not infeasible["balance_ok"].item()
    assert torch.isfinite(infeasible["cg"]).all()


def test_alpha_dot_applies_to_aft_surface_and_is_zero_without_one():
    raw = torch.tensor(sample(9, phase="seed"), dtype=torch.float64)
    refs = torch.stack(reference_values(raw), -1)
    values = alpha_dot(raw, refs)
    assert values["CLad"][0] > 0 > values["Cmad"][0]
    assert values["CLad"][6] > 0 > values["Cmad"][6]  # main wing aft in the canard
    assert values["CLad"][1] == values["Cmad"][1] == 0


def test_native_apc_knot_interpolates_exactly():
    cat = catalogue.load()
    i = next(i for i, row in enumerate(cat.props) if row["id"] == "10x7E")
    j, ct_expected, cp_expected = cat.prop_curve(i)[6000][5]
    rpm = torch.tensor([6000.], dtype=torch.float64)
    t, p, covered = _prop_coefficients(
        _curve_arrays(cat, rpm.device, rpm.dtype), torch.tensor([i]), rpm, torch.tensor([j]),
    )
    assert covered.item()
    assert t.item() == pytest.approx(ct_expected, abs=1e-10)
    assert p.item() == pytest.approx(cp_expected, abs=1e-10)


def test_powertrain_balance_and_current_limits():
    cat = catalogue.load()
    raw = torch.tensor(sample(3, phase="seed"), dtype=torch.float64)
    out = tables(raw, cat)
    torch.testing.assert_close(out["thrust"][..., 0], torch.zeros_like(out["thrust"][..., 0]))
    assert out["limits"]["compatible"].all()
    assert torch.all(out["thrust"][:, 0, -1] > out["thrust"][:, 0, 1])
    limit = out["limits"]
    assert torch.all(out["current"] <= torch.minimum(limit["esc_current_a"], limit["battery_current_a"])[:, None, None])
    assert torch.all(out["phase_current"] <= limit["motor_current_a"][:, None, None])
    torch.testing.assert_close(out["power"], out["current"] * out["terminal_v"])
    torch.testing.assert_close(out["current"], out["duty"] * out["phase_current"])
    on = out["rpm"] > 0
    kv = cat.select(raw, "motor", "motors", "kv_rpm_v")[:, None, None]
    i0 = cat.select(raw, "motor", "motors", "idle_a")[:, None, None]
    kt = 60 / (2 * math.pi * kv)
    torch.testing.assert_close(out["torque"][on], (kt * (out["phase_current"] - i0))[on])

    invalid = raw.clone()
    invalid[:, FIELD_INDEX["battery_series"]] = 14
    disallowed = tables(invalid, cat)
    assert not disallowed["limits"]["compatible"].any()
    assert not torch.count_nonzero(disallowed["thrust"])
