import numpy as np
import pytest
import torch

from aerodeck import schema
from aerodeck.grammar import (
    FIELD_INDEX, N_FEATURES, N_RAW, aero_features, build_airplane, channel_mask,
    design_hash, geometric_validity, layout_family, sample,
)
from aerodeck.grammar.geometry import reference_values
from aerodeck.grammar.sampling import anchor_designs, make_design


def test_schema_contract():
    assert schema.STATIC_SHAPE == (6, 31, 9, 3)
    assert schema.RATES_SHAPE == (9, 31, 3)
    assert schema.CONTROLS_SHAPE == (6, 6, 9, 31, 3)
    assert schema.MASK_SHAPE == (6,)
    assert schema.REF_FIELDS == ("S", "b", "c", "x_ref")
    assert len(schema.RAW_FIELDS) == N_RAW
    np.testing.assert_allclose(schema.ALPHA_DEG[5:26], np.linspace(-10, 20, 21))


@pytest.mark.parametrize("phase", ["seed", "local", "global"])
def test_sampling_is_index_stable_and_valid(phase):
    entire = sample(48, 19, phase, payload_mass=.33, payload_x=.12)
    left = sample(21, 19, phase, payload_mass=.33, payload_x=.12)
    right = sample(27, 19, phase, start=21, payload_mass=.33, payload_x=.12)
    np.testing.assert_array_equal(entire, np.concatenate([left, right]))
    assert entire.dtype == np.float32
    assert geometric_validity(entire)[0].all()
    assert len(set(design_hash(entire))) == (9 if phase == "seed" else len(entire))
    np.testing.assert_allclose(entire[:, FIELD_INDEX["payload_mass"]], .33)
    np.testing.assert_allclose(entire[:, FIELD_INDEX["payload_x"]], .12)


def test_hinges_and_reference_use_the_same_geometry():
    row = anchor_designs()["Skywalker X8"]
    deflections = np.zeros(6)
    deflections[1] = -10
    plane = build_airplane(row, deflections_deg=deflections)
    expected = reference_values(row.astype(np.float64))
    np.testing.assert_allclose((plane.s_ref, plane.b_ref, plane.c_ref, -plane.xyz_ref[0]), expected)
    assert len(plane.wings) == 3
    controls = [surf for section in plane.wings[0].xsecs for surf in section.control_surfaces
                if surf.name == schema.CHANNELS[1]]
    assert controls and all(not control.symmetric and control.deflection == -10 for control in controls)
    np.testing.assert_array_equal(channel_mask(row), [True, True, False, False, True, False])


def test_intersection_and_inverted_hinge_detected():
    on_top = make_design(second_x=.25, second_dihedral=0)
    reversed_hinge = make_design(main_outboard_antisym_start=.99, main_outboard_antisym_end=.5)
    valid, reasons = geometric_validity(np.stack((on_top, reversed_hinge)))
    assert valid.tolist() == [False, False]
    assert reasons == ["lifting_surfaces_intersect", "invalid_control_geometry"]


def test_aero_encoding_does_not_see_mission_or_components():
    raw = torch.tensor(sample(9, 3, "seed"), dtype=torch.float64).requires_grad_()
    altered = raw.detach().clone()
    altered[:, FIELD_INDEX["payload_mass"]] = 2
    altered[:, FIELD_INDEX["static_margin"]] = -.1
    altered[:, FIELD_INDEX["motor"]] = 2
    enc = aero_features(raw)
    assert enc.shape == (9, N_FEATURES)
    assert ((enc >= 0) & (enc <= 1)).all()
    torch.testing.assert_close(enc, aero_features(altered))
    enc.sum().backward()
    assert raw.grad[:, FIELD_INDEX["payload_mass"]].abs().max() == 0
    assert {"conventional", "tailless", "canard", "v-tail", "tandem", "twin-fin"} <= set(layout_family(raw.detach()))
