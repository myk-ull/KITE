"""Test rank selection, exact-row reconstruction, and matched truth bookkeeping."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aerodeck.grammar import RAW_FIELDS, design_hash, layout_family, sample
from aerodeck.validate import profiles, verify_top, verify_top_report


@pytest.fixture
def corpus(tmp_path):
    # Nondefault mission and a sparse index catch accidental zero-payload or
    # prefix sampling when reconstructing a fresh design.
    fresh_index, seed = 47, 219
    indexed = sample(4, phase="seed")
    fresh = sample(1, seed, start=fresh_index, payload_mass=0.4, payload_x=0.1)
    raw = np.concatenate((indexed, fresh))
    hashes = design_hash(raw)
    layouts = layout_family(raw)
    index = tmp_path / "index.parquet"
    index_rows = dict(hash=hashes[:4], index=list(range(4)))
    index_rows.update({name: indexed[:, i] for i, name in enumerate(RAW_FIELDS)})
    pq.write_table(pa.table(index_rows), index)

    source = tmp_path / "source.parquet"
    checkpoint = tmp_path / "model.pt"
    surrogate = [
        dict(tier1=True, endurance_s=9.0, max_ld=1.0),
        dict(tier1=False, endurance_s=999.0, max_ld=999.0),
        dict(tier1=True, endurance_s=float("inf"), max_ld=7.0),
        dict(tier1=None, endurance_s=999.0, max_ld=999.0),
        dict(tier1=True, endurance_s=9.0, max_ld=9.0),
    ]
    table = pa.table(dict(hash=hashes, layout=layouts, input_origin=["o7_index"] * 4 + ["fresh_global"],
                          index=[0, 1, 2, 3, None], fresh_sample_index=[None] * 4 + [fresh_index],
                          surrogate=surrogate))
    meta = {"fresh_seed": str(seed), "fresh_payload_mass_kg": "0.4", "fresh_payload_x_m": "0.1",
            "checkpoint": str(checkpoint)}
    table = table.replace_schema_metadata(meta)
    pq.write_table(table, source)
    return raw, hashes, table, source, index, checkpoint


def test_select_rankings_requires_tier1_and_finite_score(corpus):
    _, hashes, _, source, _, _ = corpus
    rankings, total, eligible = verify_top.select_rankings(source, 2)
    assert (total, eligible) == (5, 3)
    assert [row["hash"] for row in rankings["endurance_s"]] == sorted([hashes[0], hashes[4]])
    assert [row["hash"] for row in rankings["max_ld"]] == [hashes[4], hashes[2]]
    assert set(verify_top.union(rankings)) == {hashes[0], hashes[2], hashes[4]}


def test_prepare_writes_exact_deduplicated_and_resumable_queue(corpus, tmp_path):
    raw, hashes, _, source, index, _ = corpus
    queue = tmp_path / "new" / "queue.npz"
    args = ["prepare", "--profiles", str(source), "--index", str(index), "--queue", str(queue), "--count", "2"]
    verify_top.main(args)
    with np.load(queue, allow_pickle=False) as data:
        order = sorted((0, 2, 4), key=hashes.__getitem__)
        expected = raw[order]
        assert data["raw"].dtype == np.float32
        np.testing.assert_array_equal(data["raw"], expected)
        assert data["hash"].tolist() == design_hash(expected)
        assert data["layout"].tolist() == layout_family(expected)
    contents = queue.read_bytes()
    verify_top.main(args)
    assert queue.read_bytes() == contents
    with pytest.raises(ValueError, match="existing queue differs"):
        verify_top.prepare(source, index, queue, count=1)
    assert queue.read_bytes() == contents


def test_reconstruction_refuses_wrong_seed_or_o7_index(corpus):
    _, hashes, table, source, index, _ = corpus
    rankings, _, _ = verify_top.select_rankings(source, 2)
    selected = verify_top.union(rankings)
    with pytest.raises(ValueError, match="hash or layout disagrees"):
        verify_top.restore_raw(selected, index, table.schema.metadata | {b"fresh_seed": b"301"})
    wrong_index = selected | {hashes[0]: selected[hashes[0]] | {"index": 1}}
    with pytest.raises(ValueError, match="original O7 index disagrees"):
        verify_top.restore_raw(wrong_index, index, table.schema.metadata)


def test_duplicate_hashes_rejected(corpus, tmp_path):
    _, _, table, _, _, _ = corpus
    duplicate = tmp_path / "duplicate.parquet"
    pq.write_table(pa.concat_tables([table, table.slice(0, 1)]), duplicate)
    with pytest.raises(ValueError, match="unique, non-null design hashes"):
        verify_top.select_rankings(duplicate, 2)


def test_paired_profiler_uses_both_sources_and_supplied_commit(monkeypatch, tmp_path):
    seen = {}

    def fake_profile(argv):
        seen["args"] = argv
        seen["header"] = profiles.report_header("Test", profiles.MODULE)

    original_header = profiles.report_header
    monkeypatch.setattr(profiles, "main", fake_profile)
    verify_top.profile_both(tmp_path, Path("model.pt"), tmp_path / "paired", device="cuda",
                            batch_size=64, base_commit="test-commit")
    assert seen["args"][:2] == ["--source", "both"]
    assert "--linear-only" not in seen["args"]
    assert "Base commit `test-commit`" in seen["header"]
    assert "--source both" in seen["header"][-2]
    assert profiles.report_header is original_header


def test_paired_profiler_preserves_existing_source_profiles(corpus):
    _, _, _, source, index, checkpoint = corpus
    contents = source.read_bytes()
    with pytest.raises(ValueError, match="output would replace profiles"):
        verify_top.profile_both(index.parent, checkpoint, source.with_suffix(""), device="cpu",
                                batch_size=8, base_commit="test-commit")
    assert source.read_bytes() == contents


def test_pairing_joins_on_hash_and_rejects_a_wrong_union(corpus, tmp_path):
    _, hashes, table, source, _, checkpoint = corpus
    rankings, _, _ = verify_top.select_rankings(source, 2)
    selected = verify_top.union(rankings)
    paired = tmp_path / "paired.parquet"
    data = tmp_path / "regenerated"
    reordered = table.take(pa.array([4, 2, 0]))
    reordered = reordered.append_column("truth", reordered["surrogate"])
    reordered = reordered.replace_schema_metadata({
        "checkpoint": str(checkpoint), "o7_index": str(data / "index.parquet"),
    })
    pq.write_table(reordered, paired)
    pairs = verify_top_report.load_pairs(source, paired, selected, checkpoint, data)
    assert pairs[hashes[4]]["truth"]["max_ld"] == pairs[hashes[4]]["original"]["max_ld"] == 9
    with pytest.raises(ValueError, match="different O7 index"):
        verify_top_report.load_pairs(source, paired, selected, checkpoint, tmp_path / "other-run")
    pq.write_table(reordered.slice(0, 2), paired)
    with pytest.raises(ValueError, match="exact union"):
        verify_top_report.load_pairs(source, paired, selected, checkpoint, data)


def test_truth_ranking_and_errors_keep_unavailable_decisions_distinct():
    def row(hash_, original, truth, tier):
        return dict(hash=hash_, original=dict(static_margin_mac=original),
                    truth=dict(static_margin_mac=truth, max_ld=truth, tier1=tier))

    rows = [row("a", 0.25, 0.5, None), row("b", 0.0625, 0.125, True),
            row("c", None, 0.25, False), row("d", 0, None, False)]
    assert [x["hash"] for x in verify_top_report.ranked_truth(rows, "max_ld")] == ["a", "c", "b"]
    assert [x["hash"] for x in verify_top_report.ranked_truth(rows, "max_ld", tier1=True)] == ["b"]
    errors = verify_top_report.errors(rows, "static_margin_mac")
    assert [(x["hash"], error) for x, error in errors] == [("a", -25.0), ("b", -6.25)]
