"""Generate one raw truth deck or benchmark warm per-design cost."""

from argparse import ArgumentParser
import json
from time import perf_counter
from weakref import ref

import numpy as np

from aerodeck import schema
from aerodeck.grammar import build_airplane, channel_mask, control_max_deg, sample
from aerodeck.grammar.geometry import with_deflections

from .sanity import check, flag_bits

# Appendix A.2 grids use ij order so V is the fastest-changing index.
_ALPHA_STATIC, _BETA_STATIC, _V_STATIC = (
    grid.ravel() for grid in np.meshgrid(schema.ALPHA_DEG, schema.BETA_DEG, schema.V_MS, indexing="ij")
)
_ALPHA_AV, _V_AV = (grid.ravel() for grid in np.meshgrid(schema.ALPHA_DEG, schema.V_MS, indexing="ij"))
_BETA_ZERO = int(np.flatnonzero(schema.BETA_DEG == 0)[0])


def _case(plane, alpha, velocity, beta=0):
    import aerosandbox as asb

    # "small" is AeroSandbox 4.2.10's stock NeuralFoil model. Section 10
    # treats airframe compressibility in this speed regime as negligible.
    return asb.AeroBuildup(plane, asb.OperatingPoint(alpha=alpha, beta=beta, velocity=velocity),
                          include_wave_drag=False)


def _stack(result, fields, shape):
    return np.stack([np.asarray(result[field]).reshape(shape[1:]) for field in fields])


def _reuse_section_polars(plane):
    """Reuse unchanged section evaluations across the control sweep.

    This cache is private to one neutral airplane and its deflected copies.
    All keys are exact, including the operating point and nonzero hinges.
    """
    cache = {}

    def wrap(foil):
        original = type(foil).get_aero_from_neuralfoil
        section = ref(foil)
        weights = (tuple(foil.lower_weights), tuple(foil.upper_weights),
                   float(foil.leading_edge_weight), float(foil.TE_thickness))

        def evaluate(alpha, Re, mach=0., control_surfaces=(), model_size="small"):
            hinges = tuple((c.hinge_point, c.deflection) for c in control_surfaces if c.deflection != 0)
            key = (weights, np.asarray(alpha).tobytes(), np.asarray(Re).tobytes(),
                   np.asarray(mach).tobytes(), hinges, model_size)
            if key not in cache:
                cache[key] = original(section(), alpha=alpha, Re=Re, mach=mach,
                                      control_surfaces=control_surfaces, model_size=model_size)
            return cache[key]

        foil.get_aero_from_neuralfoil = evaluate

    for foil in {id(s.airfoil): s.airfoil for w in plane.wings for s in w.xsecs}.values():
        wrap(foil)


def generate(raw_row):
    """Evaluate A.4 grids and §5.2 sanity flags for one design."""
    start = perf_counter()
    row = np.asarray(raw_row, dtype=float)
    plane = build_airplane(row)
    _reuse_section_polars(plane)
    static = _stack(_case(plane, _ALPHA_STATIC, _V_STATIC, _BETA_STATIC).run(),
                    schema.COEFFS, schema.STATIC_SHAPE)
    rate_case = _case(plane, _ALPHA_AV, _V_AV)
    rate_result = rate_case.run_with_stability_derivatives(alpha=False, beta=False, p=True, q=True, r=True)
    rates = _stack(rate_result, schema.RATE_COEFFS, schema.RATES_SHAPE)
    mask = channel_mask(row)
    max_deg = control_max_deg(row)
    refs = np.array([plane.s_ref, plane.b_ref, plane.c_ref, -plane.xyz_ref[0]], dtype=np.float32)
    controls = np.zeros(schema.CONTROLS_SHAPE, dtype=np.float32)
    neutral = static[:, :, _BETA_ZERO, :]
    control_case_shape = (len(schema.COEFFS), len(schema.ALPHA_RAD), len(schema.V_MS))
    for i, channel in enumerate(schema.CHANNELS):
        if mask[i]:
            for j, normalized in enumerate(schema.DELTA_NORM):
                if normalized != 0:
                    deflected = with_deflections(plane, channel, normalized * max_deg[i])
                    result = _case(deflected, _ALPHA_AV, _V_AV).run()
                    controls[i, :, j] = _stack(result, schema.COEFFS, control_case_shape) - neutral
    static, rates = static.astype(np.float32), rates.astype(np.float32)
    flags = check(row, plane, static, rates, controls, mask, refs)
    return dict(static=static, rates=rates, controls=controls, mask=mask, refs=refs,
                flags=flags, seconds=perf_counter() - start)


def linear_point(raw_row, *, alpha_deg, speed, x_ref_body=None):
    """Return scalar AeroBuildup values and derivatives at a given trim point."""
    plane = build_airplane(raw_row)
    if x_ref_body is not None:
        # Keep the declared AeroSandbox geometry-to-body axis conversion.
        plane.xyz_ref = np.array([-x_ref_body, 0., 0.])
    return _case(plane, alpha_deg, speed).run_with_stability_derivatives()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--designs", type=int, default=5, help="number of warm designs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="emit machine-readable timing")
    parser.add_argument("--phase", choices=("seed", "local", "global"), default="seed")
    args = parser.parse_args()
    if args.designs < 1:
        parser.error("--designs must be positive")
    designs = sample(args.designs + 1, args.seed, args.phase)
    cold = generate(designs[0])
    results = [generate(design) for design in designs[1:]]
    secs = [result["seconds"] for result in results]
    flags = [flag_bits(record["flags"]) for record in results]
    if args.json:
        print(json.dumps(dict(cold_s=cold["seconds"], count=len(secs), mean_s=float(np.mean(secs)),
                              median_s=float(np.median(secs)), phase=args.phase, flags=flags)))
    else:
        print(f"cold={cold['seconds']:.3f} s, warm n={len(secs)}, mean={np.mean(secs):.3f} s, "
              f"median={np.median(secs):.3f} s; flags={flags}")


if __name__ == "__main__":
    main()
