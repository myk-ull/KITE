"""Section 8.4 runtime, held-out assignment, and calibration regressions."""

from dataclasses import replace
import os

import numpy as np
import pytest
import torch

from aerodeck import schema
from aerodeck.grammar import FIELD_INDEX, aero_features, layout_family
from aerodeck.grammar.sampling import make_design, seed_bank
from aerodeck.runtime import DeckBuilder, TrustRegion, TrustSamplingError
from aerodeck.runtime.trust import (
    AUTHORITY_POWERS, GRAMMAR_BOX, LAYOUT_FAMILIES, authority_inputs, control_powers, layout_ids,
)
from aerodeck.surrogate.data import make_splits
from aerodeck.surrogate.loss import derived
from aerodeck.validate.synthetic import toy_tables
from aerodeck.validate.trust_calibrate import (
    LABEL_INDEX, MIN_LABEL_PAIRS, MIN_SIGN_DESIGNS, base_region, fit_audit_masks,
    metric_sums, region_mask, search,
)

DEVICE = os.getenv("AERODECK_TEST_DEVICE", "cpu")


@pytest.fixture
def region():
    # Project fixture: two layout families and a root size limit.
    bounds = list(GRAMMAR_BOX)
    bounds[FIELD_INDEX["wing_root_chord"]] = (0.10, 0.50)
    return TrustRegion(tuple(bounds), ("conventional", "canard"), (0.01,) * len(AUTHORITY_POWERS), 0.25)


def test_trust_flags_match_section_8_4_and_compact_observations(region, tmp_path):
    # Project fixture: one row per gate failure, one missing physical control,
    # one with invalid spread, and one with a weak response at a single speed.
    rows = np.stack([make_design()] * 9)
    rows[1, FIELD_INDEX["wing_root_chord"]] = 0.55
    rows[2, FIELD_INDEX["second_area_ratio"]] = 0
    rows[3, FIELD_INDEX["fin_count"]] = 0
    rows[7, FIELD_INDEX["wing_x"]] = 1.10
    rows[8, FIELD_INDEX["battery_series"]] = 3.5
    raw = torch.as_tensor(rows, device=DEVICE)
    aero = toy_tables(raw)
    aero["controls"][6, schema.CHANNELS.index("vertical"), schema.COEFFS.index("Cn"), ..., -1] = 0
    aero["spread"] = raw.new_tensor([0.25, 0.1, 0.1, 0.1, 0.2, 0.3, 0.1, torch.nan, 0.1])
    aero["ood"] = torch.tensor([False, False, False, False, True, False, False, False, False], device=DEVICE)
    trusted, flags = region.evaluate(raw, aero)
    assert trusted.shape == (9,) and trusted.dtype == torch.bool and trusted.device == raw.device
    assert trusted.tolist() == [True, False, False, True, False, False, False, False, False]
    assert (~flags["box"]).nonzero().flatten().tolist() == [1, 8]
    assert (~flags["layout"]).nonzero().flatten().tolist() == [2]
    assert (~flags["control_authority"]).nonzero().flatten().tolist() == [6]
    assert (~flags["in_distribution"]).nonzero().flatten().tolist() == [4]
    assert (~flags["ensemble_spread"]).nonzero().flatten().tolist() == [5, 7]

    present, power = authority_inputs(aero["controls"], aero["mask"])
    compact = dict(raw=rows, layout=layout_ids(raw).cpu().numpy(), power=power.cpu().numpy(),
                   present=present.cpu().numpy(), spread=aero["spread"].cpu().numpy(),
                   ood=aero["ood"].cpu().numpy())
    np.testing.assert_array_equal(trusted.cpu().numpy(), region_mask(region, compact))
    pair_index = [(schema.CHANNELS.index(c), schema.COEFFS.index(k)) for c, k in AUTHORITY_POWERS]
    i, j = zip(*pair_index)
    torch.testing.assert_close(control_powers(aero["controls"], AUTHORITY_POWERS), derived(aero)["power"][:, i, j])

    path = tmp_path / "trust.json"
    region.to_json(path)
    assert TrustRegion.from_json(path) == region
    assert all(name in path.read_text() for name in schema.RAW_FIELDS)
    invalid = list(region.bounds)
    invalid[0] = (GRAMMAR_BOX[0][0] - 1, GRAMMAR_BOX[0][1])
    with pytest.raises(ValueError, match="within the design grammar"):
        replace(region, bounds=invalid)


def test_layout_precedence_on_device():
    rows = seed_bank().copy()
    expected = layout_family(rows)
    assert set(expected) == set(LAYOUT_FAMILIES)
    ids = layout_ids(torch.as_tensor(rows, device=DEVICE))
    assert [LAYOUT_FAMILIES[i] for i in ids.tolist()] == expected


class ToyEnsemble:
    provenance = {}
    split_layout_counts = {"train": {family: 1 for family in LAYOUT_FAMILIES}}

    def __init__(self, raw):
        self.raw = raw

    def __call__(self, features, mask, refs, *, table_std):
        # Match rows by the encoded span so the test exercises the real
        # DeckBuilder entry points without a variable network prediction.
        known = aero_features(self.raw)[:, 0]
        nearest = (features[:, :1] - known).abs().argmin(-1)
        predicted = toy_tables(self.raw[nearest])
        return predicted | dict(mask=mask, refs=refs, spread=features.new_zeros(len(features)),
                                ood=torch.zeros(len(features), dtype=torch.bool, device=features.device))


def test_builder_subset_and_sampling_fallback(region, tmp_path):
    first = make_design(wing_span=1.9)
    second = make_design(wing_span=2.4, wing_root_chord=0.6)
    raw = torch.as_tensor(np.stack((first, second)), device=DEVICE)
    builder = DeckBuilder(ToyEnsemble(raw), device=DEVICE, trust_region=region)
    deck = builder.build(raw, derive_quantities=False)
    assert deck.trusted.tolist() == [True, False]
    assert deck.subset([1, 0]).trust_flags["box"].tolist() == [False, True]
    assert deck.subset([1, 0]).trusted.tolist() == [False, True]
    assert builder.assess_trust(raw)[0].tolist() == deck.trusted.tolist()
    plain = DeckBuilder(ToyEnsemble(raw), device=DEVICE).build(raw, derive_quantities=False)
    assert plain.trusted.tolist() == [False, False]
    assert not plain.trust_flags
    truth = builder.build_from_tables(raw, toy_tables(raw), derive_quantities=False)
    assert not truth.trusted.any()

    draw_calls = []

    def draw(count):
        draw_calls.append(count)
        return raw[[1, 0]]

    result = builder.sample_trusted(draw, 2, max_attempts=2, proposal_batch_size=2)
    assert draw_calls == [2, 2]
    assert result.attempts == 2 and result.proposals == 4
    assert not result.used_fallback.any()
    torch.testing.assert_close(result.raw, raw[[0, 0]])

    with pytest.raises(TrustSamplingError, match="filled 1/2 slots"):
        builder.sample_trusted(draw, 2, max_attempts=1)
    with pytest.warns(RuntimeWarning, match="explicit fallback"):
        result = builder.sample_trusted(draw, 2, max_attempts=1, fallback=lambda n: raw[1:].expand(n, -1))
    assert result.used_fallback.tolist() == [False, True]
    torch.testing.assert_close(result.raw, raw)
    empty = builder.sample_trusted(draw, 0, max_attempts=1)
    assert empty.raw.shape == raw[:0].shape and empty.proposals == 0
    # Project fixture: the digest mismatches before trying to read the model.
    ckpt = tmp_path / "different.pt"
    ckpt.write_bytes(b"different ensemble")
    with pytest.raises(ValueError, match="different checkpoint"):
        DeckBuilder(ckpt, device=DEVICE, trust_region=replace(region, checkpoint_sha256="0" * 64))


def test_all_layout_split_preserves_random_hash_buckets():
    hashes = np.array([f"{i:016x}" for i in range(1200)])
    layouts = np.resize(np.array(LAYOUT_FAMILIES), len(hashes))
    corner = np.arange(len(hashes)) % 3 == 0
    legacy = make_splits(hashes, layouts, corner)
    deployed = make_splits(hashes, layouts, corner, split_policy="all-layouts")
    assert set(legacy["val"]) <= set(deployed["val"])
    assert set(legacy["test_random"]) <= set(deployed["test_random"])
    assert not len(deployed["test_canard"]) and not len(deployed["test_corner"])
    membership = np.concatenate(list(deployed.values()))
    assert len(np.unique(membership)) == len(membership) == len(hashes)
    for key in ("train", "val", "test_random"):
        assert set(layouts[deployed[key]]) == set(LAYOUT_FAMILIES)
    fit, audit = fit_audit_masks(hashes, np.searchsorted(sorted(LAYOUT_FAMILIES), layouts))
    assert not (fit & audit).any() and (fit | audit).all()
    order = np.arange(len(hashes))[::-1]
    values = np.searchsorted(sorted(LAYOUT_FAMILIES), layouts)
    np.testing.assert_array_equal(fit_audit_masks(hashes[order], values[order])[1], audit[order])


def test_calibration_maximizes_coverage_on_a_known_geometry_tail():
    # Project fixture: errors are concentrated in the bottom 20% of spans.
    # All other controls, labels and confidence are tied, so the largest
    # feasible empirical cut removes exactly that observed tail.
    n = MIN_SIGN_DESIGNS * 4
    raw = np.tile(make_design(), (n, 1))
    raw[:, FIELD_INDEX["wing_span"]] = np.linspace(1, 3, n)
    totals = np.full((n, LABEL_INDEX + 1), len(schema.V_MS), dtype=np.int64)
    totals[:, -1] = 1
    hits = totals.copy()
    hits[:n // 5, 0] = 0
    rows = dict(raw=raw, layout=np.zeros(n, dtype=np.int64), spread=np.full(n, 0.2, dtype=np.float32),
                ood=np.zeros(n, dtype=bool), power=np.ones((n, len(AUTHORITY_POWERS)), dtype=np.float32),
                present=np.ones((n, len(AUTHORITY_POWERS)), dtype=bool), hits=hits, totals=totals)
    region, baseline, best, _ = search(rows, base_region(rows, ("conventional",)), device=DEVICE)
    trusted = region_mask(region, rows)
    assert not baseline.passes and best.passes
    assert best.count == int(trusted.sum()) == n - n // 5
    assert best.totals[-1] >= MIN_LABEL_PAIRS
    assert region.bounds[FIELD_INDEX["wing_span"]][0] == raw[n // 5, FIELD_INDEX["wing_span"]]
    np.testing.assert_array_equal(metric_sums(rows, trusted)[1:1 + len(best.hits)], best.hits)

    # With no evaluable Tier 1 pairs and a different error on every row,
    # a low-support perfect point cannot be presented as a useful result.
    rows["totals"][:, -1] = rows["hits"][:, -1] = 0
    rows["hits"][1:, 0] = 0
    _, _, fallback, _ = search(rows, base_region(rows, ("conventional",)), device=DEVICE)
    assert fallback.count >= MIN_SIGN_DESIGNS and not fallback.passes
