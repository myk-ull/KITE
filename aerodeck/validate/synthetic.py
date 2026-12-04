"""Generate an O7-compatible synthetic corpus for smoke tests and benchmarks."""

import argparse
from pathlib import Path

import numpy as np
import torch

from aerodeck import schema
from aerodeck.runtime import Deck
from aerodeck.surrogate.model import even_controls


def toy_tables(raw):
    from aerodeck.grammar.design import FIELD_INDEX, channel_mask, control_max_deg
    from aerodeck.grammar.geometry import reference_values

    n, dtype, device = len(raw), raw.dtype, raw.device
    a = torch.as_tensor(schema.ALPHA_RAD, dtype=dtype, device=device)[None, :, None, None]
    b = torch.as_tensor(schema.BETA_RAD, dtype=dtype, device=device)[None, None, :, None]
    v = torch.as_tensor(schema.V_MS, dtype=dtype, device=device)[None, None, None, :]
    span = raw[:, FIELD_INDEX["wing_span"], None, None, None]
    incidence = raw[:, FIELD_INDEX["wing_incidence"], None, None, None].deg2rad()
    # Project choice: smooth toy polars with geometry dependence. These
    # coefficients are fixtures, with no empirical aircraft provenance.
    al = a + incidence
    cl = (0.22 * a.cos().square() + (2.1 + 0.07 * span) * (2 * al).sin()) * b.cos() * (0.97 + 0.0019 * v)
    cd = (0.035 + 0.87 * al.sin().square() + 0.04 * b.sin().square()).expand_as(cl)
    cy = (-0.65 * b.sin() * a.cos()).expand_as(cl)
    roll = (-0.13 * b.sin() * a.cos()).expand_as(cl)
    cm = (0.035 - (0.4 + 0.06 * span) * a.sin() * b.cos()).expand_as(cl)
    cn = (0.23 * b.sin() * a.cos()).expand_as(cl)
    static = torch.stack((cl, cd, cy, roll, cm, cn), 1).contiguous()
    rates = raw.new_tensor((3.0, 0.03, -8.0, 0.1, -0.50, -0.08, 0.35, 0.15, -0.33))
    rates = rates.reshape(1, -1, 1, 1).expand(n, *schema.RATES_SHAPE).contiguous()
    mask = channel_mask(raw)
    d = torch.as_tensor(schema.DELTA_NORM, device=device, dtype=dtype)[None, None, None, :, None, None]
    scale = control_max_deg(raw).deg2rad()[:, :, None, None, None, None]
    grip = a[:, :, 0, 0].cos()[:, None, None, None, :, None]
    coeff = raw.new_tensor([
        (0.30, 0.03, 0, 0, -0.61, 0),
        (-0.09, 0.18, 0.05, -0.19, 0.014, 0.027),
        (0.37, 0.05, 0, 0, -0.8, 0),
        (-0.06, 0.12, -0.10, -0.06, -0.025, 0.12),
        (-0.03, 0.15, 0.32, 0.04, 0.015, -0.16),
        (0.38, 0.05, 0, 0, -0.26, 0),
    ])[None, :, :, None, None, None]
    angle = scale * d
    response = torch.where(even_controls(device)[None, ..., None, None, None], angle.square(), angle)
    controls = (coeff * response * grip * mask[:, :, None, None, None, None]).expand(
        n, *schema.CONTROLS_SHAPE
    ).contiguous()
    return dict(static=static, rates=rates, controls=controls, mask=mask,
                refs=torch.stack(reference_values(raw), -1))


def toy_runtime(raw, aero=None):
    """Use a controlled mass and power fixture to make synthetic trim reproducible."""
    from aerodeck.grammar.design import control_max_deg

    aero = toy_tables(raw) if aero is None else aero
    n = len(raw)
    refs = aero["refs"]
    # Project choice: balanced sport-aircraft fixture for runtime tests.
    zero = torch.zeros_like(refs[:, 0])
    nav = torch.stack((refs[:, 3] - 0.03 * refs[:, 2], zero, zero), -1)
    mass = dict(mass=refs[:, 0] * 4, cg=nav,
                inertia=torch.diag_embed(torch.stack((refs[:, 0] * 0.65, refs[:, 0] * 0.24,
                                                     refs[:, 0] * 0.82), -1)))
    v = raw.new_tensor([0, *schema.V_MS])
    throttle = raw.new_tensor([0.0, 0.5, 1.0])
    thrust = refs[:, :1, None] * (17.5 - 0.43 * v[None, :, None]) * throttle[None, None, :]
    power = dict(V=v, throttle=throttle, thrust=thrust, torque=thrust * 0.005,
                 current=thrust * 0.33, power=thrust * 5, energy_wh=refs[:, 0] * 22)
    servos = dict(rate_rad_s=raw.new_full(aero["mask"].shape, 10.0),
                  lag_s=raw.new_full(aero["mask"].shape, 0.06))
    od = dict(CLad=raw.new_full((n,), 0.25), Cmad=raw.new_full((n,), -0.45))
    return Deck(aero, mass, power, control_max_deg(raw).deg2rad(), od, servos)


def write_corpus(raw, directory):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from aerodeck.grammar import design_hash, layout_family

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    hashes, layouts = design_hash(raw), layout_family(raw)
    # O7 shard size. The toy generator shares the real geometry, mask and refs.
    for start in range(0, len(raw), 256):
        rows = raw[start:start + 256]
        h = hashes[start:start + len(rows)]
        tables = {key: value.numpy() for key, value in toy_tables(torch.from_numpy(rows)).items()}
        path = directory / f"shard_{start:09d}.npz"
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez(stream, raw=rows, hash=np.asarray(h), flags=np.zeros(len(rows), dtype=np.int64),
                     seconds=np.zeros(len(rows), dtype=np.float32), **tables)
        temp.replace(path)
    pq.write_table(pa.table({"hash": hashes, "layout": layouts,
                             **{name: raw[:, i] for i, name in enumerate(schema.RAW_FIELDS)},
                             "generator_version": ["synthetic"] * len(raw)}),
                   directory / "index.parquet")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--designs", default=512, type=int, help="project smoke-test batch size")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--phase", choices=("seed", "local", "global"), default="global")
    parser.add_argument("--device", choices=("cpu",), default="cpu", help="NPZ generation runs on CPU")
    options = parser.parse_args(argv)
    from aerodeck.grammar import sample

    # Project choice: avoid thread-pool overhead for these small fixture shards.
    torch.set_num_threads(2)
    write_corpus(sample(options.designs, options.seed, options.phase), options.output)


if __name__ == "__main__":
    main()
