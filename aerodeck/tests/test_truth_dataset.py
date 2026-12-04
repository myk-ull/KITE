import numpy as np
import pyarrow.parquet as pq
import pytest

from aerodeck import schema
from aerodeck.dataset.generate import generate_range
from aerodeck.dataset.plan import SHARD_SIZE, Run
from aerodeck.dataset.report import report
from aerodeck.dataset.scan import scan


def test_global_indices_and_disjoint_ranges_are_stable():
    run = Run(1200, seed=11)
    assert run.ranges(256, 768) == [(256, 512), (512, 768)]
    with pytest.raises(ValueError, match="aligned"):
        run.ranges(0, 7)
    whole, phases = run.sampling_rows(SHARD_SIZE, 2 * SHARD_SIZE)
    split_a = run.sampling_rows(SHARD_SIZE, SHARD_SIZE + 125)
    split_b = run.sampling_rows(SHARD_SIZE + 125, 2 * SHARD_SIZE)
    np.testing.assert_array_equal(whole, np.vstack([split_a[0], split_b[0]]))
    np.testing.assert_array_equal(phases, np.r_[split_a[1], split_b[1]])


def test_generate_resume_and_parquet_index(tmp_path):
    folder = tmp_path / "demo"
    run = Run(3, seed=2)
    assert generate_range(folder, run) == 3
    assert generate_range(folder, run) == 0
    shard = folder / "shard_000000000.npz"
    assert shard.exists()
    with pytest.raises(ValueError, match="existing run"):
        generate_range(folder, Run(3, seed=5))
    with np.load(shard, allow_pickle=False) as contents:
        assert contents["controls"].shape == (3, *schema.CONTROLS_SHAPE)
        assert np.isfinite(contents["static"]).all()
        expected = contents["hash"].tolist()
    assert scan(folder, require_complete=True) == 3
    entries = pq.read_table(folder / "index.parquet").to_pydict()
    assert entries["hash"] == expected
    assert entries["phase"] == ["seed"] * 3
    assert entries["layout"] == ["conventional", "tailless", "tailless"]
    assert entries["generator_version"] == [schema.GENERATOR_VERSION] * 3
    assert "Sanity gate" in report(folder)
