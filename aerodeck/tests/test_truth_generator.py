import numpy as np
import pytest

from aerodeck import schema
from aerodeck.grammar import sample
from aerodeck.truth.generator import generate
from aerodeck.truth.sanity import _isolated_spike
from aerodeck.truth.vlm import spot_check


@pytest.fixture(scope="module")
def truth_row():
    return sample(1, phase="seed", start=1)[0]


def test_truth_shapes_and_symmetry(truth_row):
    deck = generate(truth_row)
    for name, shape in (
        ("static", schema.STATIC_SHAPE), ("rates", schema.RATES_SHAPE),
        ("controls", schema.CONTROLS_SHAPE), ("mask", schema.MASK_SHAPE), ("refs", schema.REFS_SHAPE),
    ):
        assert deck[name].shape == shape
        assert deck[name].dtype == (bool if name == "mask" else np.float32)
        assert np.isfinite(deck[name]).all()
    assert deck["seconds"] > 0
    assert deck["flags"]["finite"]
    assert deck["flags"]["aileron_sign"]
    zero_beta = np.flatnonzero(schema.BETA_RAD == 0)[0]
    zero_delta = np.flatnonzero(schema.DELTA_NORM == 0)[0]
    np.testing.assert_allclose(deck["static"][[2, 3, 5], :, zero_beta], 0, atol=1e-6)
    assert not deck["controls"][:, :, zero_delta].any()
    assert not deck["controls"][~deck["mask"]].any()
    positive = deck["controls"][1, schema.COEFFS.index("Cl"), zero_delta + 1, 12, 1]
    negative = deck["controls"][1, schema.COEFFS.index("Cl"), zero_delta - 1, 12, 1]
    assert positive < 0 < negative


def test_smoothness_detects_impulse_on_uneven_grid():
    sample_sine = np.sin(schema.ALPHA_RAD)
    assert not _isolated_spike(sample_sine, 0)
    sample_sine[12] += 8
    assert _isolated_spike(sample_sine, 0)


def test_vlm_independent_comparison(truth_row):
    result = spot_check(truth_row)
    assert set(result) == {"aerobuildup", "vlm"}
    for value in result.values():
        assert all(np.isfinite(x) for x in value.values())
        assert value["CLa"] > 0
