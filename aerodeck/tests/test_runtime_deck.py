"""Runtime interpolation, real-generator integration and control checks."""

import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aerodeck import schema
from aerodeck.grammar import aero_features, sample
from aerodeck.grammar.sampling import make_design, part_index
from aerodeck.runtime import Controls, Deck, DeckBuilder, FlightState
from aerodeck.runtime.builder import derive
from aerodeck.runtime.control import care, deck_lqr
from aerodeck.runtime.deck import RHO0, body_velocity
from aerodeck.runtime.dynamics import local_rhs
from aerodeck.runtime.interpolate import Interpolator
from aerodeck.runtime.labels import handling_levels, modes
from aerodeck.runtime.sim import fly, roll_pitch, step_test
from aerodeck.runtime.spectrum import eigvals
from aerodeck.surrogate.ensemble import Ensemble
from aerodeck.surrogate.model import AeroModel
from aerodeck.validate.acceptance import _elevator_at_truth_trim
from aerodeck.validate.closed_loop import comparison
from aerodeck.validate.synthetic import toy_runtime, toy_tables

DEVICE = os.getenv("AERODECK_TEST_DEVICE", "cpu")


def test_interpolator_multilinear_and_clamp():
    device = torch.device(DEVICE)
    axes = [torch.tensor(grid, device=device) for grid in ([0., 1., 2.], [-1., 1.], [2., 4.])]
    interp = Interpolator(axes, device=device, dtype=torch.float32, batched=True)
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    f = 1 + 2 * x + 3 * y + 4 * z + x * y * z
    values = torch.stack((f.flatten(), 2 * f.flatten()))[..., None]
    query = torch.tensor([[0.4, 0.3, 2.4], [3.1, 0.7, 3.2]], device=device)
    actual, outside = interp(values, torch.arange(2, device=device), *query.unbind(-1))
    x, y, z = query.unbind(-1)
    x = x.clamp(max=2)
    expected = (1 + 2 * x + 3 * y + 4 * z + x * y * z) * actual.new_tensor([1, 2])
    torch.testing.assert_close(actual[:, 0], expected)
    assert outside.tolist() == [False, True]
    # An unordered query may repeat or permute design rows on every device.
    ids = torch.tensor([1, 1, 0], device=device)
    actual, outside = interp(values, ids, *query[:1].unbind(-1))
    torch.testing.assert_close(actual[:, 0], expected[0] * values.new_tensor([2, 2, 1]))
    assert outside.tolist() == [False, False, False]


def test_cg_transfer_and_alpha_dot():
    raw = torch.as_tensor(sample(2, phase="seed"), device=DEVICE)
    aero = toy_tables(raw)
    test = toy_runtime(raw, aero)
    n = len(raw)
    speeds = raw.new_full((n,), 16)
    alpha = raw.new_full((n,), 0.1)
    beta = raw.new_zeros(n)
    omega = raw.new_zeros((n, 3))
    delta = raw.new_zeros((n, len(schema.CHANNELS)))
    throttle = raw.new_zeros(n)
    cg_offset = raw.new_tensor([0.09, -0.03, 0.017]).expand(n, -1)
    relocated = Deck(aero, dict(test._mass, cg=test.cg + cg_offset), test.power, test.deflection_max,
                     test.alpha_dot)
    f, m = test.forces_moments(FlightState(body_velocity(speeds, alpha, beta), omega), Controls(delta, throttle))
    f2, m2 = relocated.forces_moments(
        dict(V=speeds, alpha=alpha, beta=beta, rates=omega), dict(deflections=delta, throttle=throttle)
    )
    torch.testing.assert_close(f, f2, atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(m2, m - torch.linalg.cross(cg_offset, f), atol=2e-5, rtol=1e-5)
    new_f, new_m, _, f_dot, m_dot = test.evaluate(
        speeds, alpha, beta, omega, delta, throttle, alpha_dot=0.25, alpha_dot_response=True
    )
    torch.testing.assert_close(new_f - f, 0.25 * f_dot, atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(new_m - m, 0.25 * m_dot, atol=2e-5, rtol=1e-5)
    test.forces_moments(dict(V=speeds * 3, alpha=alpha, beta=beta, rates=omega),
                        dict(deflections=delta, throttle=throttle))
    assert test.out_of_grid.all()


def test_aileron_drag_is_even_in_runtime():
    raw = torch.as_tensor(sample(1, phase="seed"), device=DEVICE)
    deck = toy_runtime(raw)
    zeros = raw.new_zeros((1, 3))
    speed = raw.new_full((1,), schema.V_MS[1])
    alpha = raw.new_full((1,), schema.ALPHA_RAD[12])
    beta = throttle = raw.new_zeros(1)
    delta = raw.new_zeros((1, len(schema.CHANNELS)))
    aileron = delta.clone()
    aileron[:, 1] = deck.deflection_max[:, 1] * schema.DELTA_NORM[-1]
    neutral, _, _ = deck.evaluate(speed, alpha, beta, zeros, delta, throttle)
    plus, _, _ = deck.evaluate(speed, alpha, beta, zeros, aileron, throttle)
    minus, _, _ = deck.evaluate(speed, alpha, beta, zeros, -aileron, throttle)
    forward = body_velocity(torch.ones_like(speed), alpha, beta)
    expected = 0.5 * RHO0 * speed.square() * deck.refs[:, 0] * deck.controls[:, 1, 1, -1, 12, 1]
    assert expected.item() > 0
    for force in (plus, minus):
        torch.testing.assert_close(((neutral - force) * forward).sum(-1), expected)


def test_spectrum_matches_direct_solver_for_real_and_complex_modes():
    # Project fixture: distinct real and complex poles plus a repeated-root
    # matrix to exercise the CUDA solver's direct fallback.
    matrices = torch.diag_embed(torch.tensor([[-1., -2., -3., -4.], [-1., -1., -2., -2.]]))
    matrices[0, 0, 1], matrices[0, 1, 0] = 3, -3
    ref = torch.linalg.eigvals(matrices)
    roots = eigvals(matrices.to(DEVICE)).cpu()
    difference = (roots[..., None] - ref[..., None, :]).abs()
    assert difference.amin(-2).amax() < 2e-5
    assert difference.amin(-1).amax() < 2e-5


def test_real_generator_body_axes_and_exact_metadata():
    import aerosandbox as asb
    from aerodeck.grammar import build_airplane
    from aerodeck.truth.generator import generate

    raw_np = make_design(motor=part_index("motors", "SII-3014-1040KV"),
                         prop=part_index("props", "9x6E"), battery_series=3)
    raw = torch.as_tensor(raw_np[None], device=DEVICE)
    generated = generate(raw_np)
    builder = DeckBuilder(None, device=DEVICE)
    deck = builder.build_from_tables(raw, generated, derive_quantities=False)
    alpha_deg = schema.ALPHA_DEG[14]
    beta_deg = schema.BETA_DEG[6]
    speed = float(schema.V_MS[1])
    operating = asb.OperatingPoint(alpha=alpha_deg, beta=beta_deg, velocity=speed)
    direct = asb.AeroBuildup(build_airplane(raw_np), operating, include_wave_drag=False).run()
    force, moment = deck.forces_moments(
        dict(V=raw.new_tensor([speed]), alpha=raw.new_tensor([math.radians(alpha_deg)]),
             beta=raw.new_tensor([math.radians(beta_deg)]), rates=raw.new_zeros(1, 3)),
        dict(deflections=raw.new_zeros(1, len(schema.CHANNELS)), throttle=raw.new_zeros(1)),
    )
    factor = RHO0 / float(operating.atmosphere.density())
    expected_force = raw.new_tensor(np.asarray(direct["F_b"]).reshape(1, 3) * factor)
    expected_moment = raw.new_tensor(np.asarray(direct["M_b"]).reshape(1, 3) * factor)
    ref = raw.new_zeros(1, 3)
    ref[:, 0] = deck.refs[:, 3]
    expected_moment += torch.linalg.cross(ref - deck.cg, expected_force)
    torch.testing.assert_close(force, expected_force, atol=2e-4, rtol=2e-5)
    torch.testing.assert_close(moment, expected_moment, atol=2e-4, rtol=2e-5)
    assert not deck.out_of_grid.any()
    assert deck.provenance["design_hash"][0]

    features = aero_features(raw)
    ensemble = Ensemble([AeroModel(features.shape[-1], width=16, depth=0)], features.cpu()).to(DEVICE).eval()
    pred = DeckBuilder(ensemble, device=DEVICE).build(raw, derive_quantities=False)
    torch.testing.assert_close(pred.refs, deck.refs)
    assert torch.equal(pred.mask, deck.mask)


def test_runtime_flags_missing_catalogue_propeller_mass():
    from aerodeck.analytic.catalogue import Catalogue
    from aerodeck.grammar.parts import part_manifest

    # Project fixture: leave one propeller mass blank independent of future
    # catalogue updates. Keep the actual APC performance curve and other parts.
    prop = part_index("props", "9x6E")
    manifest = part_manifest()
    props = list(manifest["props"])
    props[prop] = props[prop] | {"mass_kg": None}
    catalogue = Catalogue(manifest | {"props": props})
    raw = torch.as_tensor(make_design(prop=prop)[None], device=DEVICE)
    deck = DeckBuilder(None, catalogue, DEVICE).build_from_tables(raw, toy_tables(raw), derive_quantities=False)
    assert not deck.validity["part_data_ok"].item()
    assert deck.validity["structural_ok"].item()
    assert not deck.valid.item()


def test_trim_linear_control_and_rk4():
    raw = torch.as_tensor(sample(1, phase="seed"), device=DEVICE)
    deck = derive(toy_runtime(raw), with_controller=True)
    assert deck.trim.ok.all()
    assert deck.labels["lqr_ok"].all()
    assert deck.labels["tier1_linear"].all()
    slot = 1
    x = deck.trim.state[:, slot]
    u = deck.trim.controls[:, slot]
    q = deck.K[:, slot]
    dx, _ = local_rhs(deck, x, u)
    assert dx.abs().max() < 0.12
    delta = x.new_tensor([0.002, -0.002, 0.004, 0.001, 0.002, 0.001, 0.002, -0.001])[None]
    rhs, _ = local_rhs(deck, x + delta, u)
    jac = (deck.A[:, slot] @ delta[..., None]).squeeze(-1)
    torch.testing.assert_close(rhs - dx, jac, atol=3e-3, rtol=0.06)
    assert step_test(deck, x, u, q).item()
    run = fly(deck, x, u, q, duration=0.25, dt=0.01, record_every=10)
    assert run.finite.item() and not run.outside.item()
    torch.testing.assert_close(run.final[:, 6:10].norm(dim=-1), x.new_ones(1))
    assert torch.isfinite(roll_pitch(run.final[:, 6:10])).all()
    assert run.times[-1].item() == pytest.approx(0.25)


def test_acceptance_uses_elevator_power_at_each_truth_trim():
    raw = torch.as_tensor(sample(1, phase="seed"), device=DEVICE)
    aero = toy_tables(raw)
    aero["mask"][:, [0, 2]] = True
    # Project fixture: the two pitch controls exchange relative authority
    # across the Appendix A.2 speed grid.
    effect = raw.new_tensor(schema.DELTA_NORM)[None, :, None, None]
    aero["controls"][:, 0, 4] = effect * raw.new_tensor([0.8, 0.2, 0.1])
    aero["controls"][:, 2, 4] = effect * raw.new_tensor([0.1, 0.2, 0.8])
    deck = toy_runtime(raw, aero)
    deck.trim = SimpleNamespace(speed=raw.new_tensor([[schema.V_MS[0], schema.V_MS[-1]]]),
                                alpha=raw.new_zeros(1, 2))
    idx, valid = _elevator_at_truth_trim(deck)
    assert valid.tolist() == [[True, True]]
    assert idx.tolist() == [[0, 2]]


def test_closed_loop_uses_another_slot_when_middle_does_not_trim(monkeypatch):
    raw = torch.as_tensor(sample(1, phase="seed"), device=DEVICE)
    deck = derive(toy_runtime(raw), with_controller=True)
    assert deck.trim.ok.all()
    deck.trim.ok[:, 1] = False
    initial = []

    def fixture_flight(subset, state, inputs, gain, **kwargs):
        initial.append(state.clone())
        history = state.new_zeros((2, len(state), 13))
        history[..., 6] = 1
        return SimpleNamespace(history=history, finite=subset.valid, outside=~subset.valid)

    monkeypatch.setattr("aerodeck.validate.closed_loop.fly", fixture_flight)
    result = comparison(deck, deck)
    assert result["tested"] == 1
    assert result["final_position_p95_m"] == 0
    torch.testing.assert_close(initial[0], deck.trim.state[:, 0])
    torch.testing.assert_close(initial[1], initial[0])


def test_batched_care_and_category_b_modes():
    from scipy.linalg import solve_continuous_are

    device = torch.device(DEVICE)
    a = torch.tensor([[0., 1.], [2., -1.]], device=device).expand(3, 2, 2).contiguous()
    b = a.new_tensor([[0.], [1.]]).expand(3, 2, 1).contiguous()
    q = torch.eye(2, device=device).expand_as(a)
    r = torch.ones(3, 1, device=device)
    k, p, valid = care(a, b, q, r)
    assert valid.all()
    expected = solve_continuous_are(a[0].cpu(), b[0].cpu(), q[0].cpu(), np.eye(1))
    torch.testing.assert_close(p[0].cpu(), torch.as_tensor(expected, dtype=p.dtype), atol=1e-5, rtol=1e-5)
    assert k.shape == (3, 1, 2)

    matrix = torch.zeros(1, 8, 8, device=device)
    for i, j, damping, frequency in ((0, 7, 0.05, 0.3), (2, 4, 1.0, 2.0), (1, 5, 0.6, 1.5)):
        matrix[:, i, i] = matrix[:, j, j] = -damping
        matrix[:, i, j] = frequency
        matrix[:, j, i] = -frequency
    matrix[:, 3, 3] = -2
    matrix[:, 6, 6] = -0.02
    roots, identified = modes(matrix, matrix.new_tensor([16]))
    assert roots.shape == (1, 8)
    level, _, cap = handling_levels(identified, matrix.new_tensor([6]))
    assert level.item() == 1
    assert cap.item() == pytest.approx(5 / 6)


def test_lookup_gradient_and_cuda_coefficients_match_torch():
    raw = torch.as_tensor(sample(3, phase="seed"), device=DEVICE)
    deck = toy_runtime(raw)
    speed = raw.new_tensor([[8., 17., 35.], [10., 16., 32.], [24., 6., 12.]])
    alpha = raw.new_tensor([[0.14, -0.07, 0.17], [-0.1, 0.09, -0.07], [0.02, 0.60, -0.4]])
    beta = raw.new_tensor([[0.016, -0.09, 0.03], [0.1, 0.3, -0.03], [-0.12, 0.14, 0.06]])
    rate = (torch.arange(27, device=DEVICE).reshape(3, 3, 3).float() - 12) / 40
    delta = (torch.arange(54, device=DEVICE).reshape(3, 3, 6).float() - 22) / 55
    throttle = raw.new_tensor([[0., 0.12, 1.], [0.05, 0.5, 0.87], [0.5, 0.92, -0.05]])
    fast = deck.evaluate(speed, alpha, beta, rate, delta, throttle)
    # Requesting a derivative uses the Torch implementation, including on CUDA.
    delta.requires_grad_(True)
    alpha.requires_grad_(True)
    torch_path = deck.evaluate(speed, alpha, beta, rate, delta, throttle)
    for a, b in zip(fast, torch_path):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    objective = torch_path[0].square().sum() + torch_path[1].square().sum()
    objective.backward()
    assert alpha.grad.isfinite().all()
    assert delta.grad.isfinite().all()
