"""Compare AeroBuildup and VLM attached-flow derivatives at a scalar point."""

from argparse import ArgumentParser
import json

import numpy as np

from aerodeck.grammar import build_airplane, sample

from .generator import linear_point


def spot_check(raw_row, alpha_deg=3., speed=16., *, spanwise_resolution=8, chordwise_resolution=6):
    import aerosandbox as asb

    plane = build_airplane(raw_row)
    # VLM has no fuselage model and no control-surface model. Strip the
    # neutral hinge breaks so the selected lattice resolution is per panel.
    for wing in plane.wings:
        wing.xsecs = [wing.xsecs[0], wing.xsecs[-1]]
    # Project choice, 8 × 6 is a cheap independent spot check per planform.
    vortex = asb.VortexLatticeMethod(
        airplane=plane, op_point=asb.OperatingPoint(alpha=alpha_deg, velocity=speed),
        spanwise_resolution=spanwise_resolution, chordwise_resolution=chordwise_resolution,
    ).run_with_stability_derivatives(alpha=True, beta=True, p=False, q=False, r=False)
    buildup = linear_point(raw_row, alpha_deg=alpha_deg, speed=speed)

    def extract(values):
        return {key: np.asarray(values[key]).item() for key in ("CLa", "Cnb", "Clb")} | {
            "x_np_body": -np.asarray(values["x_np"]).item(),
        }

    return {"aerobuildup": extract(buildup), "vlm": extract(vortex)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--phase", choices=("seed", "local", "global"), default="seed")
    parser.add_argument("--alpha", type=float, default=3.)
    parser.add_argument("--speed", type=float, default=16.)
    args = parser.parse_args()
    print(json.dumps(spot_check(sample(1, args.seed, args.phase, start=args.index)[0], args.alpha, args.speed),
                     indent=2))


if __name__ == "__main__":
    main()
