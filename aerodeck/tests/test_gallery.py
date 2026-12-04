"""Selection, raw recovery and PNG rendering for the aircraft gallery."""

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aerodeck.grammar import build_airplane, design_hash, layout_family, sample
from aerodeck.grammar.sampling import anchor_designs, make_design, seed_bank
from aerodeck.validate import gallery


def profile_row(raw, **fields):
    return dict(hash=design_hash(raw)[0], layout=layout_family(raw)[0], **fields)


def test_read_profiles_rebuilds_fresh_and_shard_rows(tmp_path):
    local = anchor_designs()["Zagi"]
    fresh = sample(1, 137, "global", start=19, payload_mass=.2, payload_x=.1)[0]
    shard = "shard_000000000.npz"
    np.savez(tmp_path / shard, raw=local[None], hash=design_hash(local), start=0)
    profile = dict.fromkeys(gallery.PROFILE_FIELDS, 0.)
    rows = [
        profile_row(fresh, fresh_sample_index=19, index=None, shard=None, span_m=1., surrogate=profile),
        profile_row(local, fresh_sample_index=None, index=0, shard=shard, span_m=1., surrogate=profile),
        profile_row(local, fresh_sample_index=None, index=512, shard="shard_000000512.npz",
                    span_m=1., surrogate=profile),
    ]
    metadata = {b"fresh_seed": b"137", b"fresh_payload_mass_kg": b"0.2", b"fresh_payload_x_m": b"0.1"}
    path = tmp_path / "profiles.parquet"
    pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata(metadata), path)
    table, restored = gallery.read_profiles(path, tmp_path, ("surrogate",))
    assert len(table) == 2
    np.testing.assert_array_equal(restored, [fresh, local])

    np.savez(tmp_path / shard, raw=fresh[None], hash=design_hash(local), start=0)
    with pytest.raises(ValueError, match="reconstructed design hash"):
        gallery.read_profiles(path, tmp_path, ("surrogate",))


def test_selection_prefers_truth_and_falls_back_to_surrogate():
    raw = seed_bank()
    rows = [
        profile_row(row, index=i, fresh_sample_index=None, span_m=float(row[0]),
                    truth={"tier1": layout_family(row)[0] == "conventional", "max_ld": 12. + i},
                    surrogate={"tier1": True, "max_ld": 25. + i, "endurance_s": float(i)})
        for i, row in enumerate(raw)
    ]
    profiles = pa.Table.from_pylist(rows)
    result = gallery.select_designs(profiles, raw, profiles, raw)
    leaders = {item.slug: item for item in result if item.slug in gallery.LAYOUTS}
    assert set(leaders) == set(gallery.LAYOUTS)
    assert leaders["conventional"].source == "truth"
    assert leaders["canard"].source == "surrogate"
    assert leaders["tailless"].key == rows[4]["hash"]
    assert [item.title for item in result[-3:]] == list(anchor_designs())
    assert gallery.best_row(np.array([np.nan, 2., 2.]), np.array(["a", "z", "b"]),
                            np.array([True, True, True])) == 2


def test_profile_censored_level_speed_and_unevaluated_tier():
    profile = {"tier1": None, "max_level_speed_censored": True,
               "max_level_speed_lower_bound_m_s": 32., "static_margin_mac": -.05,
               "stall_speed_m_s": 7., "stall_outside_grid": True, "endurance_s": 5400.}
    stats = dict(gallery.profile_metrics(profile))
    assert stats["Tier 1"] == "Unevaluated"
    assert stats["Max level speed"] == "≥32.0 m/s"
    assert stats["Stall speed"] == "7.0 m/s†"
    assert stats["Static margin"] == "-5.0% MAC"
    assert stats["Endurance"] == "1.50 h"


def test_enclosed_secondary_is_distinguished_from_exposed_and_absent_surfaces():
    buried = make_design(wing_x=.7, second_x=.3, second_area_ratio=.0001)
    assert gallery.secondary_inside_fuselage(build_airplane(buried))
    assert not gallery.secondary_inside_fuselage(build_airplane(anchor_designs()["Aerosonde"]))
    assert not gallery.secondary_inside_fuselage(build_airplane(anchor_designs()["Zagi"]))


def test_anchor_render_shows_physical_control_patches_and_balance(tmp_path):
    raw = anchor_designs()["Skywalker X8"]
    plane = build_airplane(raw)
    faces, colors = gallery.wing_mesh(plane.wings[0])
    painted = (colors == gallery.to_rgb(gallery.CONTROL)).all(axis=1)
    assert painted.any() and not painted.all()
    np.testing.assert_array_equal(*np.split(painted, 2))
    assert faces[painted, :, 1].min() < 0 < faces[painted, :, 1].max()

    output = tmp_path / "x8.png"
    _, balance = gallery.render_aircraft(raw, output, title="Skywalker X8")
    assert balance.cg[0] > 0 and balance.np_xyz[0] > 0
    assert balance.mass > 0
    with Image.open(output) as png:
        assert png.format == "PNG" and png.size == (1500, 1140)
        colors = np.asarray(png.convert("RGB"))
        orange = (colors[..., 0] > 140) & (colors[..., 1] < 115) & (colors[..., 2] < 80)
        assert np.count_nonzero(orange) > 100
