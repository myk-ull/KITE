"""Surrogate architecture and O7 corpus regression tests."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aerodeck import schema
from aerodeck.grammar import aero_features, channel_mask, sample
from aerodeck.surrogate.active import select
from aerodeck.surrogate.data import SPLITS, estimate_drag_reference, load_data, make_splits
from aerodeck.surrogate.ensemble import Ensemble, load_ensemble
from aerodeck.surrogate.loss import ATTACHED, derived, loss
from aerodeck.surrogate.model import AeroModel, BETA_ZERO, DELTA_ZERO, DRAG, LAT, LONG, control_structure
from aerodeck.surrogate.train import PRODUCTION_RECIPE, _autocast, fit, save_checkpoint
from aerodeck.validate.acceptance import Scores
from aerodeck.validate.synthetic import toy_tables, write_corpus

DEVICE = torch.device(os.getenv("AERODECK_TEST_DEVICE", "cpu"))


@pytest.mark.parametrize(("kind", "local_static", "objective"),
                         (("grid", False, "legacy"), ("field", False, "legacy"),
                          ("grid", True, "stability"), ("grid", True, "drag")))
def test_physics_and_backpropagation(kind, local_static, objective):
    raw = torch.as_tensor(sample(16, phase="seed"), device=DEVICE)
    features = aero_features(raw)
    mask = channel_mask(raw)
    model = AeroModel(features.shape[-1], width=32, depth=1, kind=kind,
                      local_static=local_static, log_drag=objective == "drag").to(raw.device)
    prediction = model(features, mask, training_tables=objective == "drag")
    target = toy_tables(raw)

    for key, shape in (("static", schema.STATIC_SHAPE), ("rates", schema.RATES_SHAPE),
                       ("controls", schema.CONTROLS_SHAPE)):
        assert prediction[key].shape[1:] == shape
    static = prediction["static"]
    torch.testing.assert_close(static[:, LONG], static[:, LONG].flip(3), rtol=0, atol=0)
    torch.testing.assert_close(static[:, LAT], -static[:, LAT].flip(3), rtol=0, atol=0)
    assert static[:, LAT, :, BETA_ZERO].count_nonzero() == 0
    effect = prediction["controls"]
    if objective == "drag":
        neutral_cd = static[:, DRAG, :, BETA_ZERO][:, None, None]
        assert (effect[:, :, DRAG] + neutral_cd > 0).all()
        assert (effect[:, :, DRAG] < 0).any()
    assert effect[:, :, :, DELTA_ZERO].count_nonzero() == 0
    assert effect[~mask].count_nonzero() == 0
    assert effect[:, ~control_structure(raw.device)].count_nonzero() == 0
    for channel in (1, 3, 4):
        even, odd = effect[:, channel, LONG], effect[:, channel, LAT]
        torch.testing.assert_close(even, even.flip(2), rtol=0, atol=0)
        torch.testing.assert_close(odd, -odd.flip(2), rtol=0, atol=0)
        for coefficient in (even, odd):
            assert (coefficient.count_nonzero(dim=(0, 2, 3, 4)) > 0).all()

    value = loss(model, prediction, target, raw.new_tensor(ATTACHED), objective=objective)
    value.backward()
    assert torch.isfinite(value)
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    q = derived(target, deflection=torch.ones_like(mask, dtype=torch.float32))
    assert (q["CL_alpha"] > 0).all()
    assert (q["Cm_alpha"] < 0).all()
    assert (q["Cn_beta"] > 0).all()


def test_log_drag_uses_the_training_polar_and_has_no_drag_floor():
    static = np.ones((3, *schema.STATIC_SHAPE), dtype=np.float32)
    # Synthetic values isolate the log mean from the arithmetic mean and the
    # holdout. Deep-stall knots retain the unit reference.
    static[:2, DRAG, ATTACHED] *= np.array([0.01, 0.04])[:, None, None, None]
    dataset = SimpleNamespace(data={"static": static}, split={"train": np.array([0, 1])})
    reference = estimate_drag_reference(dataset)
    torch.testing.assert_close(reference[ATTACHED], torch.full_like(reference[ATTACHED], 0.02))
    assert (reference[~ATTACHED] == 1).all()
    model = AeroModel(4, width=8, depth=0, log_drag=True)
    model.set_drag_reference(reference)
    model.set_scales({"static": torch.full((len(schema.COEFFS),), 10.0)})
    with torch.no_grad():
        model.drag_head[-1].weight.zero_()
        model.drag_head[-1].bias.zero_()
        features = torch.zeros((1, 4))
        torch.testing.assert_close(model.predict_packed(features)["static"][0, DRAG], reference)
        model.drag_head[-1].bias.fill_(-10)
        result = model.predict_packed(features)["static"][0, DRAG]
        torch.testing.assert_close(result, reference * np.exp(-10))
        assert (result > 0).all()


def test_log_drag_keeps_stability_training_gradients():
    raw = torch.from_numpy(sample(4, phase="seed"))
    features = aero_features(raw)
    target = toy_tables(raw)
    attached = torch.as_tensor(ATTACHED, dtype=torch.float32)
    baseline = AeroModel(features.shape[-1], width=16, depth=1, local_static=True)
    production = AeroModel(features.shape[-1], width=16, depth=1, local_static=True, log_drag=True)
    production.load_state_dict(baseline.state_dict(), strict=False)
    loss(baseline, baseline(features, target["mask"]), target, attached, objective="stability").backward()
    prediction = production(features, target["mask"], training_tables=True)
    loss(production, prediction, target, attached, objective="drag").backward()
    for name, param in baseline.named_parameters():
        torch.testing.assert_close(production.get_parameter(name).grad, param.grad, rtol=0, atol=0)
    assert production.drag_head[-1].weight.grad.count_nonzero() > 0


def test_fit_and_score_even_aileron_drag():
    torch.manual_seed(7)
    raw = torch.from_numpy(sample(1, phase="seed"))
    target = toy_tables(raw)
    features = aero_features(raw)
    model = AeroModel(features.shape[-1], width=8, depth=0)
    # Project choice: single-design overfit keeps this regression quick and
    # isolates whether the production objective can learn nonzero aileron drag.
    rms = target["controls"].square().mean(dim=(0, 3, 4, 5)).sqrt()
    model.set_scales({"controls": torch.where(rms > 0, rms, 1)})
    attached = torch.as_tensor(ATTACHED, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 160)
    for _ in range(160):
        optimizer.zero_grad()
        loss(model, model(features, target["mask"]), target, attached).backward()
        optimizer.step()
        schedule.step()

    with torch.inference_mode():
        prediction = model(features, target["mask"])
        drag = target["controls"][:, 1, 1]
        drag_fit = prediction["controls"][:, 1, 1]
        assert drag.amax() > 0
        assert (drag_fit - drag).norm() / drag.norm() < 0.03

        scores = Scores()
        scores.aero(prediction, target)
        channel = schema.CHANNELS[1]
        drag_error, drag_norm = scores.errors["controls", "attached", f"{channel}/CD"]
        assert drag_error / drag_norm < 0.03 ** 2
        assert scores.sign[f"{channel}/CD curvature"] == [len(schema.V_MS)] * 2
        quantities = derived(target)
        assert quantities["power"][:, 1, 1].count_nonzero() == 0
        assert (quantities["curvature"][:, 1, 1] > 0).all()


def test_holdouts_stable_and_disjoint():
    hashes = np.array([f"{i:016x}" for i in range(100)])
    layouts = np.array(["canard" if i % 11 == 0 else "conventional" for i in range(100)])
    corner = np.arange(100) % 7 == 0
    first = make_splits(hashes, layouts, corner)
    permutation = np.random.default_rng(0).permutation(len(hashes))
    second = make_splits(hashes[permutation], layouts[permutation], corner[permutation])
    for split in SPLITS:
        assert set(hashes[first[split]]) == set(hashes[permutation][second[split]])
    assert sorted(np.concatenate(list(first.values())).tolist()) == list(range(len(hashes)))
    assert (layouts[first["test_canard"]] == "canard").all()
    assert corner[first["test_corner"]].all()


def test_train_checkpoint_and_active_selection(tmp_path):
    raw = sample(96, seed=13, phase="global")
    base = tmp_path / "base"
    write_corpus(raw, base)
    data = load_data([base])
    assert all(len(data.split[split]) > 0 for split in SPLITS)
    ckpt = tmp_path / "grid.pt"
    save_checkpoint(fit(data, device=DEVICE, members=2, width=24, depth=1, epochs=2,
                        batch_size=32, verbose=False, cache_cuda=True, local_static=True,
                        objective=PRODUCTION_RECIPE["objective"]), ckpt)
    ensemble = load_ensemble(ckpt, DEVICE)
    assert all(member.config["log_drag"] for member in ensemble.members)
    with torch.inference_mode():
        idx = data.split["test_random"][:3]
        features = data.features[idx].to(DEVICE)
        target = data.to_batch(idx, DEVICE)
        result = ensemble(features, target["mask"], target["refs"])
    assert result["ood"].dtype == torch.bool
    assert (result["spread"] > 0).all()
    with torch.inference_mode(), _autocast(DEVICE):
        outputs = [network(features, target["mask"]) for network in ensemble.members]
    normalized = []
    for key in ("static", "rates", "controls"):
        values = torch.stack([output[key] for output in outputs])
        deviation = values.std(0, correction=0)
        torch.testing.assert_close(result[key], values.mean(0), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(result["std"][key], deviation, atol=1e-6, rtol=1e-6)
        scale = getattr(ensemble.members[0], f"{key}_scale")
        scale = scale.reshape(*scale.shape, *([1] * (deviation.ndim - scale.ndim - 1)))
        normalized.append((deviation / scale).square().flatten(1).mean(-1))
    torch.testing.assert_close(result["spread"], torch.stack(normalized).mean(0).sqrt(),
                               atol=1e-6, rtol=1e-6)
    assert (result["distance"] > 0).all()

    queue = tmp_path / "queue.npz"
    select(ckpt, [base], queue, candidates=32, count=3, seed=14, device="cpu", batch_size=16, phase="global")
    with np.load(queue, allow_pickle=False) as rows:
        assert len(rows["hash"]) == 3
        assert not set(rows["hash"]) & set(data.hashes)
        assert rows["score"][0] >= rows["score"][-1]
        appended = tmp_path / "extra"
        write_corpus(rows["raw"], appended)
    updated = load_data([base], extra_train=[appended])
    assert len(updated.split["train"]) == len(data.split["train"]) + 3
    for key in ("val", "test_random", "test_canard", "test_corner"):
        assert set(data.hashes[data.split[key]]) == set(updated.hashes[updated.split[key]])


def test_identical_members_have_zero_spread():
    model = AeroModel(4, width=16, depth=0)
    features = torch.zeros((1, 4))
    ensemble = Ensemble([model, model], features)
    out = ensemble(features, torch.ones((1, len(schema.CHANNELS)), dtype=torch.bool))
    assert out["spread"].item() == 0
    assert out["distance"].item() == 0


def test_neutral_p95_penalizes_missing_predictions():
    scores = Scores()
    # Project test fixture: at least 10% of defined targets lack predictions.
    scores.neutral = [np.array([0.01] * 9 + [np.inf])]
    assert scores.neutral_p95() == (np.inf, 9, 10)
    scores.neutral = [np.array([0.02] * 99 + [np.inf])]
    assert scores.neutral_p95() == (0.02, 99, 100)


def test_field_arbitrary_query_matches_grid():
    raw = torch.from_numpy(sample(2, phase="seed"))
    x = aero_features(raw)
    mask = channel_mask(raw)
    model = AeroModel(x.shape[-1], width=24, depth=1, kind="field")
    result = model(x, mask)
    ia, ib, iv, idelta = 8, 2, 1, 5
    a, b, v, d = schema.ALPHA_RAD[ia], schema.BETA_RAD[ib], schema.V_MS[iv], schema.DELTA_NORM[idelta]
    torch.testing.assert_close(model.query(x, "static", alpha=a, beta=b, speed=v),
                               result["static"][:, :, ia, ib, iv], atol=5e-7, rtol=1e-5)
    torch.testing.assert_close(model.query(x, "rates", alpha=a, speed=v),
                               result["rates"][:, :, ia, iv], atol=5e-7, rtol=1e-5)
    torch.testing.assert_close(model.query(x, "controls", alpha=a, speed=v, delta_norm=d, channel_mask=mask),
                               result["controls"][:, :, :, idelta, ia, iv], atol=5e-7, rtol=1e-5)
    torch.testing.assert_close(model.query(x, "controls", alpha=a, speed=v, delta_norm=-d, channel_mask=mask),
                               result["controls"][:, :, :, 2 * DELTA_ZERO - idelta, ia, iv],
                               atol=5e-7, rtol=1e-5)
    zero = model.query(x, "controls", alpha=a, speed=v, delta_norm=0, channel_mask=mask)
    assert zero.count_nonzero() == 0
