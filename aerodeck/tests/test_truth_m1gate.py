import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aerodeck import schema
from aerodeck.dataset.report import main, report
from aerodeck.truth.sanity import BIT_FIELDS, _isolated_spike, smoothness_on_alpha_subset


def _alpha_index(degrees):
    return int(np.flatnonzero(schema.ALPHA_DEG == degrees)[0])


def _bit(name):
    return 1 << BIT_FIELDS.index(name)


@pytest.mark.parametrize("table_id, alpha_axis", [(0, 1), (1, 1), (2, 3)])
def test_smoothness_subset_checks_each_table(table_id, alpha_axis):
    tables = [np.zeros(shape) for shape in (schema.STATIC_SHAPE, schema.RATES_SHAPE, schema.CONTROLS_SHAPE)]
    table = tables[table_id]
    curves = np.moveaxis(table, alpha_axis, -1)
    curve = curves[(0,) * (curves.ndim - 1)]
    alpha = (schema.ALPHA_DEG >= -10) & (schema.ALPHA_DEG <= 20)
    curve[_alpha_index(-40)] = 1
    assert _isolated_spike(table, alpha_axis)
    assert smoothness_on_alpha_subset(*tables, alpha)
    curve[_alpha_index(5)] = 1
    expected = table.copy()
    assert not smoothness_on_alpha_subset(*tables, np.flatnonzero(alpha))
    np.testing.assert_array_equal(table, expected)


def _write_run(folder, flags, cases):
    folder.mkdir()
    count = len(flags)
    meta = dict(total=count, seed=0, generator_version=schema.GENERATOR_VERSION,
                code_hash="synthetic-test-code", commit="synthetic-test-commit")
    (folder / "run.json").write_text(json.dumps(meta))
    arrays = {name: np.zeros((count, *shape), dtype=np.float32) for name, shape in (
        ("static", schema.STATIC_SHAPE), ("rates", schema.RATES_SHAPE), ("controls", schema.CONTROLS_SHAPE)
    )}
    for i, case in enumerate(cases):
        if case == "post-stall peak":
            arrays["rates"][i, 0, _alpha_index(-40), 0] = 1
        elif case == "attached peak":
            arrays["controls"][i, 0, 0, 0, _alpha_index(5), 0] = 1
            # A large value at the full-grid boundary hides the peak under the
            # full-range amplitude criterion, but is outside the attached range.
            arrays["controls"][i, 0, 0, 0, _alpha_index(90), 0] = 10
            assert not _isolated_spike(arrays["controls"][i], 3)
        elif case == "generator error":
            for array in arrays.values():
                array[i] = np.nan
    hashes = [f"{folder.name}-{i}" for i in range(count)]
    path = folder / "shard_000000000.npz"
    np.savez(path, **arrays, flags=np.array(flags, dtype=np.uint16), hash=hashes,
             layout=["conventional"] * count, phase=["global"] * count, seconds=np.ones(count),
             error=[case if case == "generator error" else "" for case in cases],
             code_hash=meta["code_hash"], generator_version=meta["generator_version"])
    return hashes


def test_report_gate_and_aggregation(tmp_path, monkeypatch, capsys):
    mac, aether = tmp_path / "mac", tmp_path / "aether"
    hashes = _write_run(mac, [_bit("smoothness") | _bit("low_reynolds")], ["post-stall peak"])
    _write_run(aether, [0, _bit("elevator_sign"), _bit("generator_error") | _bit("finite")],
               ["attached peak", "clean", "generator error"])
    pq.write_table(pa.table({"hash": hashes, "mass_part_data_ok": [True], "balance_ok": [False],
                            "within_mtow": [True]}), mac / "index.parquet")
    before = {path: path.read_bytes() for path in (*mac.iterdir(), *aether.iterdir())}

    one_run = report(mac)
    assert "**Sanity gate passed**" in one_run
    assert "| smoothness | 0/1 (0.00%) | 1/1 (100.00%) |" in one_run

    monkeypatch.setattr(sys, "argv", ["report", "--runs", str(mac), str(aether)])
    main()
    aggregate = capsys.readouterr().out
    assert "Aggregated 4 stored records across 2 run folders" in aggregate
    assert "**Sanity gate failed**" in aggregate
    assert "| smoothness | 2/4 (50.00%) | 2/4 (50.00%) |" in aggregate
    assert "| elevator sign | 2/4 (50.00%) | 2/4 (50.00%) |" in aggregate
    assert "| **All gate checks** | **1/4 (25.00%)** | **1/4 (25.00%)** |" in aggregate
    assert "Mass and balance labels are available for 1/4" in aggregate
    assert set(before) == {*mac.iterdir(), *aether.iterdir()}
    assert before == {path: path.read_bytes() for path in before}
