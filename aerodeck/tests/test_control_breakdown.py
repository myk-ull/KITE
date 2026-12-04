"""Regression tests for the control-power acceptance diagnostic."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from aerodeck import schema
from aerodeck.grammar import FIELD_INDEX, aero_features, channel_mask, design_hash, layout_family
from aerodeck.grammar.geometry import FIN_TAPER, _fin_surfaces, _lifting_surfaces, reference_values
from aerodeck.grammar.sampling import make_design
from aerodeck.surrogate.data import load_data
from aerodeck.surrogate.model import AeroModel, ALPHA_ZERO_RIGHT, CONTROL_HEAD_VERSION, DELTA_ZERO
from aerodeck.validate.acceptance import Scores
from aerodeck.validate.control_breakdown import (
    CHANNELS, COEFFS, geometry_columns, magnitude_bins, main, numeric_bins, overview,
    power_at_zero_and_knots,
)


def _tables(n):
    return {
        "static": torch.zeros(n, *schema.STATIC_SHAPE),
        "rates": torch.zeros(n, *schema.RATES_SHAPE),
        "controls": torch.zeros(n, *schema.CONTROLS_SHAPE),
        "mask": torch.ones(n, *schema.MASK_SHAPE, dtype=torch.bool),
        "refs": torch.ones(n, *schema.REFS_SHAPE),
    }


def test_acceptance_signs_use_truth_mask_and_interpolated_alpha():
    target, prediction = _tables(2), _tables(2)
    target["mask"][1, CHANNELS[0]] = False
    for channel, coefficient in zip(CHANNELS[:2], COEFFS):
        # Both controls reverse sign between alpha knots around zero.
        # The interpolated truth and prediction disagree at all speeds.
        response = target["controls"][:, channel, coefficient, DELTA_ZERO + 1]
        response[:, ALPHA_ZERO_RIGHT - 1] = -1
        response[:, ALPHA_ZERO_RIGHT] = torch.tensor([1., 2., 3.])
        prediction["controls"][:, channel, coefficient, DELTA_ZERO + 1] = -1
    truth = power_at_zero_and_knots(target)
    fitted = power_at_zero_and_knots(prediction)
    torch.testing.assert_close(truth[0, 0, 0], torch.tensor([2 / 3, 2., 10 / 3]))
    assert torch.all(truth[:, :, ALPHA_ZERO_RIGHT, :] == torch.tensor([-2., -2., 0.])[None, :, None])
    scores = Scores()
    scores.aero(prediction, target)
    for pair, name in enumerate(("vertical/Cn power", "second_sym/Cm power")):
        present = target["mask"][:, CHANNELS[pair]]
        true = truth[present, pair, 0]
        sign = fitted[present, pair, 0].sign() == true.sign()
        assert scores.sign[name] == [int(sign.sum()), sign.numel()]


def test_bins_reconcile_and_keep_strict_cutoff():
    values = np.array([0., 0.1, 0.11, 0.5, 1., 2., 3.])
    bins = np.stack([use for _, use in magnitude_bins(values, 1.)])
    np.testing.assert_array_equal(bins.sum(axis=0), np.ones(len(values)))
    np.testing.assert_array_equal(bins[0], values <= 0.1)
    bins = np.stack([use for _, use in magnitude_bins(values, 0.)])
    np.testing.assert_array_equal(bins[0], values == 0)
    assert np.all(bins.sum(axis=0) == 1)
    bins = list(numeric_bins(np.array([0., 1., 2., np.nan]), [0., 0., 1.]))
    assert len(bins) == 4
    assert all(use.sum() == 1 for _, use in bins)


def test_design_cutoff_keeps_all_speeds_for_retained_designs():
    # The first design's median is exactly 10% of the cohort median, but its
    # 32 m/s point passes the point cutoff and is a sign miss.
    speed_powers = np.array([[0.05, 0.05, 2.], [0.5, 0.5, 0.5], [1., 1., 1.]])
    truth = np.broadcast_to(speed_powers[:, None, None, :], (3, len(CHANNELS), 1, 3))
    miss = np.zeros_like(truth, dtype=bool)
    miss[0, :, 0, -1] = True
    result = dict(truth=truth, miss=miss, present=np.ones((3, len(CHANNELS)), dtype=bool))
    lines = []
    overview(lines, {"test_random": result})
    assert ("| test_random | vertical/Cn | 3 | 8/9 (88.89%) | 1 | 0.5 | "
            "6/7 (85.71%) | 0.5 | 2 | 6/6 (100.00%) |") in lines


def test_fin_volume_tracks_geometry_for_both_mounts():
    raw = np.stack([make_design(), make_design(fin_count=2, fin_mount=1), make_design(fin_count=0)])
    geometry = geometry_columns(raw, np.array([True, True, False]))
    assert geometry["Fin mount"].tolist() == ["fuselage aft", "wingtips", "no fins"]
    assert np.isnan(geometry["Rudder chord fraction"][-1])
    assert np.isnan(geometry["Signed fin volume proxy"][-1])
    for i, row in enumerate(raw[:2].astype(float)):
        d = dict(zip(FIELD_INDEX, row))
        fin = _fin_surfaces(d, _lifting_surfaces(row)[0])[0]
        root, tip, root_chord, tip_chord, *_ = fin
        # Integrate the quarter-chord station weighted by trapezoidal chord.
        s = np.linspace(0, 1, 1001)
        chord = root_chord + s * (tip_chord - root_chord)
        assert np.isclose(tip_chord / root_chord, FIN_TAPER)
        qc_station = np.trapezoid(chord * (root[0] + s * (tip[0] - root[0]) + chord / 4), s)
        qc_station /= np.trapezoid(chord, s)
        area, span, _, x_ref = reference_values(row)
        expected = d["fin_area"] * (qc_station + x_ref) / (area * span)
        assert np.isclose(geometry["Signed fin volume proxy"][i], expected)


def test_cli_with_o7_corpus_and_frozen_checkpoint(tmp_path):
    # Project fixture: vary only the wing station to create unique hashes.
    raw = np.stack([make_design(wing_x=x, second_x=second)
                    for x in np.linspace(0.2, 0.4, 32) for second in (0.1, 0.8)])
    hashes = np.array(design_hash(raw))
    tables = _tables(len(raw))
    tables["mask"] = channel_mask(torch.from_numpy(raw))
    tables["refs"] = torch.stack(reference_values(torch.from_numpy(raw)), -1)
    tables["controls"][:, CHANNELS, COEFFS, DELTA_ZERO + 1] = -1
    np.savez(tmp_path / "shard_000000000.npz", raw=raw, hash=hashes,
             **{key: value.numpy() for key, value in tables.items()})
    pq.write_table(pa.table({"hash": hashes, "layout": layout_family(raw)}), tmp_path / "index.parquet")
    data = load_data([tmp_path])
    assert len(data.split["test_random"]) and len(data.split["test_canard"])
    features = aero_features(torch.from_numpy(raw))
    model = AeroModel(features.shape[1], width=4, depth=0)
    for parameter in model.parameters():
        parameter.detach().zero_()
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({
        "schema_version": schema.SCHEMA_VERSION, "control_head_version": CONTROL_HEAD_VERSION,
        "model": model.config, "members": [model.state_dict()], "landmarks": features[:1],
        "distance_threshold": torch.inf, "spread_threshold": torch.inf,
        "held_out": {split: hashes[indices].tolist() for split, indices in data.split.items()},
    }, checkpoint)
    output = tmp_path / "report.md"
    main(["--data", str(tmp_path), "--checkpoint", str(checkpoint), "--output", str(output), "--limit", "2"])
    report = output.read_text()
    random_designs = min(2, len(data.split["test_random"]))
    assert (f"| test_random | vertical/Cn | {random_designs} | 0/{3 * random_designs} (0.00%) | "
            f"{random_designs} |") in report
    assert "| test_canard | second_sym/Cm | 2 | 0/6 (0.00%) | 2 |" in report
    assert "| 0 | acceptance | 2/2 (100.00%)" in report
    assert "| Ensemble OOD flag | False | 6/6 (100.00%)" in report
    assert "Signed fin volume proxy" in report
    assert "Agreement on retained designs" in report
