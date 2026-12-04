"""Profiles retain input rows, nullable decisions and matching truth provenance."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from aerodeck import schema
from aerodeck.grammar import RAW_FIELDS, aero_features, design_hash, layout_family, sample
from aerodeck.runtime import DeckBuilder
from aerodeck.runtime.builder import derive
from aerodeck.runtime.envelope import STALL_MARGIN, envelope
from aerodeck.runtime.sim import STEP_SPEED_FRAC_TOL
from aerodeck.surrogate.model import AeroModel, CONTROL_HEAD_VERSION
from aerodeck.validate import profiles
from aerodeck.validate.synthetic import toy_runtime, toy_tables


@pytest.fixture
def corpus(tmp_path):
    raw = sample(4, phase="seed")
    hashes = design_hash(raw)
    layouts = layout_family(raw)
    truth = {key: value.numpy() for key, value in toy_tables(torch.from_numpy(raw)).items()}
    # Project fixture: one geometry retained in the O7 index after its truth
    # generation failed. The surrogate should still produce a numerical deck.
    for key in ("static", "rates", "controls", "refs"):
        truth[key][-1] = np.nan
    shard = "shard_000000000.npz"
    np.savez(tmp_path / shard, raw=raw, hash=hashes, start=0, **truth)
    index = dict(
        hash=hashes, layout=layouts, phase=["seed"] * len(raw), index=np.arange(len(raw)),
        shard=[shard] * len(raw), flags=np.array([0, 0, 0, 129], dtype=np.uint16),
        sanity_pass=[True, True, True, False], low_reynolds=[False] * len(raw),
        generator_version=["test"] * len(raw), code_hash=["synthetic"] * len(raw),
        finite_failure=[False, False, False, True],
    )
    index.update({name: raw[:, i] for i, name in enumerate(RAW_FIELDS)})
    pq.write_table(pa.table(index), tmp_path / "index.parquet")
    return raw, hashes, tmp_path


@pytest.fixture
def checkpoint(corpus):
    raw, hashes, root = corpus
    features = aero_features(torch.from_numpy(raw))
    config = dict(features=features.shape[-1], width=16, depth=0)
    # Small checkpoint using the same loader and fixed-grid heads as production.
    network = AeroModel(**config)
    path = root / "pilot.pt"
    torch.save(dict(
        schema_version=schema.SCHEMA_VERSION, control_head_version=CONTROL_HEAD_VERSION,
        model=config, members=[network.state_dict()], landmarks=features,
        distance_threshold=torch.tensor(0.1), spread_threshold=torch.tensor(0.0),
        held_out={"test_random": [hashes[2], hashes[0]]},
    ), path)
    return path


def test_paired_profiles_use_frozen_hashes_and_one_row_per_design(corpus, checkpoint):
    _, hashes, root = corpus
    output = root / "paired"
    profiles.main([
        "--data", str(root), "--checkpoint", str(checkpoint), "--source", "both",
        "--split", "test_random", "--batch-size", "1", "--out", str(output),
    ])
    table = pq.read_table(output.with_suffix(".parquet"))
    assert table["hash"].to_pylist() == [hashes[0], hashes[2]]
    first = table.to_pylist()[0]
    assert first["span_m"] > 0 and first["wing_area_m2"] > 0
    assert first["aspect_ratio"] == pytest.approx(first["span_m"] ** 2 / first["wing_area_m2"])
    assert first["cells_total"] == first["battery_series"] * first["battery_parallel"]
    assert first["motor"] and first["prop"] and first["cell"]
    for source in ("truth", "surrogate"):
        profile = first[source]
        assert profile["validity"]["numerical"]
        assert len(profile["trim"]["speed_m_s"]) == len(schema.V_MS)
        assert profile["wing_loading_n_m2"] > 0
    assert first["surrogate"]["uncertainty"]["ensemble_spread"] == 0
    assert first["truth"]["uncertainty"]["ensemble_spread"] is None
    report = output.with_suffix(".md").read_text()
    assert "Truth versus surrogate agreement" in report and "Maximum level speed" in report
    assert "| Maximum L/D | 2 | 2 | 2 |" in report
    assert "Paired maximum L/D error distribution" in report
    assert "| Signed relative error (%) | 2 |" in report
    assert "Tier 1 envelope censored by speed grid" in report


def test_truth_keeps_failed_generation_and_unknown_labels(corpus):
    _, hashes, root = corpus
    output = root / "truth"
    profiles.main(["--data", str(root), "--source", "truth", "--out", str(output)])
    table = pq.read_table(output.with_suffix(".parquet"))
    assert table["hash"].to_pylist() == hashes
    failed = table.to_pylist()[-1]
    assert not failed["sanity_pass"]
    profile = failed["truth"]
    assert not profile["validity"]["numerical"]
    assert not profile["tier1_evaluated"] and profile["tier1"] is None
    assert profile["tier1_envelope_censored"] is None
    assert profile["max_level_speed_censored"] is None and profile["max_ld"] is None
    assert profile["trim"]["tier2_modes"]["short_period"] == [None] * len(schema.V_MS)


def test_surrogate_reads_only_index_and_appends_repeatable_fresh_rows(corpus, checkpoint):
    _, hashes, root = corpus
    (root / "shard_000000000.npz").unlink()
    output = root / "surrogate.v0"
    profiles.main([
        "--data", str(root), "--checkpoint", str(checkpoint), "--limit", "1", "--fresh", "3",
        "--batch-size", "2", "--out", str(output), "--linear-only",
    ])
    rows = pq.read_table(Path(f"{output}.parquet")).to_pylist()
    expected_fresh = design_hash(sample(3, profiles.FRESH_SEED, "global"))
    assert [row["hash"] for row in rows] == [hashes[0], *expected_fresh]
    assert rows[0]["input_origin"] == "o7_index"
    assert [row["fresh_sample_index"] for row in rows] == [None, 0, 1, 2]
    assert all(row["input_origin"] == "fresh_global" and row["flags"] is None for row in rows[1:])
    assert all(row["surrogate"]["step_test_all_ok"] is None for row in rows)


def test_shard_offsets_and_frozen_selection_fail_loudly(corpus):
    _, hashes, root = corpus
    batch = next(profiles.indexed_batches(root, limit=1))
    batch.indexed["index"] = [99]
    with pytest.raises(ValueError, match="index and shard hashes disagree"):
        profiles.truth_tables(root, batch.indexed)
    with pytest.raises(ValueError, match="frozen .* hashes are missing"):
        list(profiles.indexed_batches(root, split="test_random", frozen={hashes[0], "missing"}))


def test_closed_loop_attempts_and_grid_exits_are_retained(monkeypatch):
    raw = torch.from_numpy(sample(1, phase="seed"))
    deck = toy_runtime(raw)
    # The toy fixture has a complete, controllable envelope. Stub the expensive
    # integration to exercise the per-speed result bookkeeping across all slots.
    checked_speeds = []

    def fake_step(_deck, state, controls, gain, rho, *, return_outside):
        assert return_outside
        checked_speeds.append(state.shape[1])
        passed = torch.ones_like(state[..., 0], dtype=torch.bool)
        passed[:, 1] = False
        return passed, ~passed

    monkeypatch.setattr("aerodeck.runtime.builder.step_test", fake_step)
    derive(deck, with_step_test=True)
    assert checked_speeds == [len(schema.V_MS)]
    assert deck.labels["lqr_attempted"].all() and deck.labels["lqr_ok"].all()
    assert deck.labels["step_test_ok"].tolist() == [[True, False, True]]
    assert deck.labels["step_test_outside"].tolist() == [[False, True, False]]
    assert deck.labels["tier1_evaluated"].item() and not deck.labels["tier1"].item()


def test_covered_tier1_tests_right_censored_envelope(monkeypatch):
    raw = torch.from_numpy(sample(1, phase="seed"))
    deck = toy_runtime(raw)
    # Project fixture: extra thrust keeps the toy design level at the last knot.
    deck.power["thrust"].mul_(8)
    deck = deck.subset(slice(None))

    def all_steps_pass(_deck, state, controls, gain, rho, *, return_outside):
        passed = torch.ones_like(state[..., 0], dtype=torch.bool)
        return passed, ~passed

    monkeypatch.setattr("aerodeck.runtime.builder.step_test", all_steps_pass)
    derive(deck, with_step_test=True)
    assert not deck.labels["tier1_evaluated"].item()
    assert not deck.labels["step_test_attempted"].any()

    derive(deck, with_step_test=True, tier1_covered_envelope=True)
    d = deck.descriptors
    assert d["tier1_envelope_censored"].item()
    assert d["max_level_speed_censored"].item()
    assert torch.isnan(d["max_level_speed"]).item()
    assert d["max_level_speed_lower_bound"].item() == schema.V_MS[-1]
    assert deck.trim.speed[0, 0] == pytest.approx(d["stall_speed"].item() * STALL_MARGIN)
    upper_test = deck.trim.speed[0, -1].item()
    assert upper_test == pytest.approx(schema.V_MS[-1] * (1 - STEP_SPEED_FRAC_TOL))
    assert upper_test * (1 + STEP_SPEED_FRAC_TOL) < schema.V_MS[-1]
    assert not deck.trim.outside.any()
    assert deck.labels["step_test_attempted"].all()
    assert deck.labels["tier1_evaluated"].item() and deck.labels["tier1"].item()


def test_covered_tier1_handles_low_grid_edge_and_missing_envelope(monkeypatch):
    raw = torch.from_numpy(sample(4, phase="seed")[[0, 3, 0]])
    deck = toy_runtime(raw)
    # Project fixture: an unpowered row has no usable level-flight interval.
    deck.power["thrust"][0].zero_()
    deck.actuators["rate_rad_s"][2] = torch.nan
    deck = deck.subset(slice(None))

    def all_steps_pass(_deck, state, controls, gain, rho, *, return_outside):
        passed = torch.ones_like(state[..., 0], dtype=torch.bool)
        return passed, ~passed

    monkeypatch.setattr("aerodeck.runtime.builder.step_test", all_steps_pass)
    derive(deck, tier1_covered_envelope=True)
    assert deck.labels["tier1_evaluated"].tolist() == [True, False, False]

    derive(deck, with_step_test=True, tier1_covered_envelope=True)
    assert deck.descriptors["tier1_envelope_available"].tolist() == [False, True, True]
    assert deck.descriptors["tier1_envelope_censored"].tolist() == [False, True, False]
    assert not deck.descriptors["max_level_speed_censored"].any()
    assert deck.trim.speed[1, 0].item() == schema.V_MS[0]
    assert deck.labels["servo_rates_known"].tolist() == [True, True, False]
    assert deck.labels["step_test_attempted"].all(-1).tolist() == [False, True, False]
    assert deck.labels["tier1_evaluated"].tolist() == [True, True, True]
    assert deck.labels["tier1"].tolist() == [False, True, False]


def test_covered_tier1_reserves_margin_below_a_near_edge_level_speed():
    deck = toy_runtime(torch.from_numpy(sample(1, phase="seed")))
    # Project fixture: tune thrust to place the actual level limit in the
    # upper guard band but inside the table.
    deck.power["thrust"].mul_(5)
    deck = deck.subset(slice(None))
    speed, d = envelope(deck, tier1_covered_envelope=True)
    assert speed[0, -1].item() < d["max_level_speed"].item() < schema.V_MS[-1]
    assert not d["max_level_speed_censored"].item()
    assert d["tier1_envelope_censored"].item()
    assert d["max_level_speed"].item() == d["max_level_speed_lower_bound"].item()


def test_actual_catalogue_missing_part_flag_round_trips():
    raw = sample(2, phase="seed")
    # O6 catalogue may evolve. Remove a selected prop's mass for this test.
    from aerodeck.analytic.catalogue import Catalogue
    from aerodeck.grammar import FIELD_INDEX
    from aerodeck.grammar.parts import part_manifest

    manifest = part_manifest()
    props = list(manifest["props"])
    prop_index = int(raw[0, FIELD_INDEX["prop"]])
    props[prop_index] = props[prop_index] | {"mass_kg": None}
    catalogue = Catalogue(manifest | {"props": props})
    builder = DeckBuilder(None, catalogue)
    aero = toy_tables(torch.from_numpy(raw))
    deck = builder.build_from_tables(raw, aero)
    inspected = profiles.source_profile(deck, step_test=False).to_pylist()
    assert inspected[0]["validity"]["missing_part_data"]
    assert inspected[0]["mass_kg"] is None
    assert not inspected[1]["validity"]["missing_part_data"]
    assert inspected[1]["mass_kg"] > 0
