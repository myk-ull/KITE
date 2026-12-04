"""Neutral-point diagnostic regression coverage."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aerodeck.grammar import FIELD_INDEX, N_RAW
from aerodeck.validate.acceptance import Scores
from aerodeck.validate.np_error_analysis import (
    neutral_chords,
    neutral_error,
    paired_p95_delta,
    percentile,
    planform_limits,
    shard_metadata,
)


def test_np_errors_match_acceptance_missing_point_policy():
    truth = neutral_chords(np.array([[[4., 0., 5.], [-2., -2., 1.]]]))
    fitted = neutral_chords(np.array([[[4., 6., 0.], [-1., -2., 1.]]]))
    error = neutral_error(truth, fitted)
    np.testing.assert_array_equal(error, [[0.25, np.nan, np.inf]])
    score = Scores()
    score.neutral = [error[~np.isnan(error)]]
    assert percentile(error) == score.neutral_p95()[0] == np.inf

    finite_p95 = np.arange(100, dtype=float)
    finite_p95[-1] = np.inf
    score.neutral = [finite_p95]
    assert percentile(finite_p95) == pytest.approx(score.neutral_p95()[0])
    assert np.isnan(percentile(np.array([np.nan])))


def test_paired_bootstrap_preserves_fixed_offset():
    baseline = np.linspace(0, 3, 21).reshape(-1, 3)
    np.testing.assert_allclose(paired_p95_delta(baseline, baseline + 0.2), [0.2, 0.2, 0.2])


def test_shard_source_is_joined_by_design_hash(tmp_path):
    native = tmp_path / "native.npz"
    native.touch()
    (tmp_path / "shard_000000256.npz").symlink_to(native)
    (tmp_path / "shard_000000512.npz").touch()
    pq.write_table(pa.table(dict(hash=["a", "b"], phase=["global", "local"],
                                 shard=["shard_000000256.npz", "shard_000000512.npz"],
                                 code_hash=["one", "two"], sanity_pass=[True, False])),
                   tmp_path / "index.parquet")
    src, phase, code, sane = shard_metadata(tmp_path, ["b", "a"])
    assert src.tolist() == ["staged regular file", "native link"]
    assert phase.tolist() == ["local", "global"]
    assert code.tolist() == ["two", "one"]
    assert sane.tolist() == [False, True]


def test_airframe_bounds_include_swept_wing_endpoints():
    raw = np.zeros((1, N_RAW))
    for field, value in {
        "fus_length": 0.8, "wing_x": -0.25, "wing_span": 2.0,
        "wing_sweep": 45, "wing_root_chord": 0.4, "wing_taper": 0.5,
    }.items():
        raw[:, FIELD_INDEX[field]] = value
    np.testing.assert_allclose(planform_limits(raw), [[-0.25, 0.95]])
