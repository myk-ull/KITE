"""Deterministic seed, local and global sampling (§3 and §12)."""

from functools import lru_cache

import numpy as np

from aerodeck.schema import CHANNELS

from .airfoils import fitted_foil, seed_foils
from .design import DESIGN_SPEC, FIELD_INDEX, FOIL_NAMES, FOIL_SLICES, N_RAW
from .geometry import geometric_validity
from .parts import part_manifest


# Project choices, representative sport aircraft components and geometry for
# seed studies. The mission default is an empty instrument bay at the nose.
_DEFAULTS = dict(
    wing_span=1.9, wing_root_chord=.25, wing_taper=.70, wing_sweep=4,
    wing_dihedral=4, wing_twist=-2, wing_incidence=2, wing_x=.24,
    second_area_ratio=.19, second_ar=4, second_taper=.7, second_sweep=8,
    second_dihedral=0, second_incidence=0, second_x=.96,
    fin_count=1, fin_mount=0, fin_area=.048, fin_ar=1.4, fin_sweep=18, fin_cant=0,
    fus_length=1.34, fus_diameter=.13, fus_nose_fineness=1.5, fus_tail_fineness=4,
    battery_series=4, battery_parallel=1, pusher=0, thrust_offset=0, thrust_angle=0,
    static_margin=.10, payload_mass=0, payload_x=0,
)
# Project choice, common control spans with a small main-wing gap between
# the flap and the outboard controls. Deflection range is Appendix A.3.
_DEFAULT_HINGES = ((0, .55, .95, 20), (.25, .55, .95, 20), (.28, .12, .95, 25),
                   (0, .12, .95, 25), (.32, .10, .96, 28), (.26, .06, .50, 25))


def make_design(*, foils=("naca2412", "naca2412", "naca0012"), **values):
    """Build an explicit raw row from named fields and seed section names."""
    row = np.zeros(N_RAW, dtype=np.float32)
    defaults = dict(_DEFAULTS)
    for name, settings in zip(CHANNELS, _DEFAULT_HINGES):
        defaults.update({f"{name}_{suffix}": v for suffix, v in zip(("chord", "start", "end", "max"), settings)})
    defaults.update(
        motor=_seed_part("motors", "SII-3014-1040KV"),
        prop=_seed_part("props", "10x7E"),
        servo=_seed_part("servos", "HS-82MG"),
        esc=_seed_part("escs", "Skywalker 40A V2"),
    )
    defaults.update(values)
    for name, value in defaults.items():
        row[FIELD_INDEX[name]] = value
    for name, foil in zip(FOIL_NAMES, foils):
        row[FOIL_SLICES[name]] = fitted_foil(foil) if isinstance(foil, str) else foil
    return row


def part_index(group, identifier):
    """Look up a catalogue identifier for an explicit seed."""
    return next(i for i, row in enumerate(part_manifest()[group]) if row.get("id") == identifier)


def _seed_part(group, identifier):
    rows = part_manifest()[group]
    return next((i for i, row in enumerate(rows) if row.get("id") == identifier), 0)


@lru_cache(maxsize=1)
def anchor_designs():
    """Published planform anchor reconstructions, with assumptions in anchors.md."""
    return {
        # All published quantities for these rows are from refs/aerodeck_anchor_sources.md.
        # Additional dimensions are project choices documented in anchors.md.
        "Aerosonde": make_design(
            wing_span=2.8956, wing_root_chord=2 * .55 / (2.8956 * 1.90), wing_taper=.90,
            wing_x=.50, wing_sweep=0, wing_dihedral=3, wing_twist=0, wing_incidence=0,
            second_area_ratio=.21, second_ar=4.3, second_x=1.66, second_incidence=0,
            fin_area=.073, fus_length=2.02, fus_diameter=.21, fus_tail_fineness=5,
            motor=_seed_part("motors", "SII-5525-170KV"), prop=_seed_part("props", "20x10E"),
            battery_series=12, battery_parallel=2,
            esc=_seed_part("escs", "Tribunus II+ 14-200A"), servo=_seed_part("servos", "HS-645MG"),
        ),
        # Løw-Hansen et al. 2026, Table 1, gives 28.3° sweep.
        "Skywalker X8": make_design(
            foils=("mh60", "mh60", "naca0012"), wing_span=2.10,
            wing_root_chord=2 * .75 / (2.10 * 1.45), wing_taper=.45, wing_sweep=28.3,
            wing_x=.10, wing_twist=-2, wing_dihedral=0, wing_incidence=0,
            second_area_ratio=0, fin_count=2, fin_mount=1,
            fin_area=.040, fin_ar=1.10, fin_sweep=25, fin_cant=5,
            fus_length=.81, fus_diameter=.20, fus_nose_fineness=1.35, fus_tail_fineness=1.7,
            main_outboard_sym_chord=.24, main_outboard_antisym_chord=.24,
            main_inboard_sym_chord=0, pusher=1, battery_series=4, battery_parallel=2,
            motor=_seed_part("motors", "SII-3020-780KV"), prop=_seed_part("props", "12x6E"),
        ),
        "Zagi": make_design(
            foils=("mh45", "mh45", "naca0012"), wing_span=1.4224,
            wing_root_chord=2 * .2589 / (1.4224 * 1.32), wing_taper=.32, wing_sweep=10,
            wing_x=.02, wing_twist=-2, wing_dihedral=2, wing_incidence=0,
            second_area_ratio=0, fin_count=2, fin_mount=1, fin_area=.024, fin_ar=1.15,
            fus_length=.39, fus_diameter=.06, fus_nose_fineness=1.35, fus_tail_fineness=2,
            main_outboard_sym_chord=.23, main_outboard_antisym_chord=.23,
            main_inboard_sym_chord=0, pusher=1, battery_series=3,
            motor=_seed_part("motors", "SII-2208-1280KV"), prop=_seed_part("props", "6x4E"),
            servo=_seed_part("servos", "HS-55"), esc=_seed_part("escs", "Skywalker 20A V2"),
        ),
    }


@lru_cache(maxsize=1)
def seed_bank():
    seeds = np.stack([
        *anchor_designs().values(),
        make_design(),
        make_design(foils=("mh45", "mh45", "naca0012"), wing_sweep=25, second_area_ratio=0,
                    fin_count=2, fin_mount=1, main_outboard_sym_chord=.25, main_inboard_sym_chord=0,
                    wing_x=.12, fus_length=.9, pusher=1),
        make_design(second_area_ratio=.72, second_x=1.05, second_ar=6, second_sym_chord=.25,
                    second_antisym_chord=.25, fus_length=1.55),
        make_design(wing_x=.78, second_x=.10, second_area_ratio=.32, fus_length=1.54,
                    second_sym_chord=.26, wing_sweep=12),
        make_design(fin_count=0, second_dihedral=45, second_sym_chord=.26, second_antisym_chord=.26),
        make_design(fin_count=2, fin_mount=0, fin_cant=12),
    ])
    valid, reasons = geometric_validity(seeds)
    if not valid.all():
        raise ValueError(f"invalid seed geometries: {reasons}")
    seeds.setflags(write=False)
    return seeds


def _global(unit):
    rows = np.empty((len(unit), N_RAW), dtype=np.float32)

    def set_(field, value):
        rows[:, FIELD_INDEX[field]] = value

    def get(field):
        return rows[:, FIELD_INDEX[field]]

    def u(field):
        return unit[:, FIELD_INDEX[field]]

    for i, spec in enumerate(DESIGN_SPEC):
        lo, hi = spec.bounds
        if spec.kind == "continuous":
            rows[:, i] = lo + (hi - lo) * unit[:, i]
        else:
            rows[:, i] = lo + np.floor((hi - lo + 1) * unit[:, i])

    # Project choice, sample linked dimensions in physically meaningful
    # ratios rather than populating mostly-intersecting boxes in metres.
    span = get("wing_span")
    # Log-uniform main chord/span covers both broad flying wings and gliders.
    set_("wing_root_chord", np.clip(span * np.exp(np.log(.055) + u("wing_root_chord") * np.log(.44 / .055)),
                                   .055, 1.2))
    root = get("wing_root_chord")
    length = np.minimum(5, root + span * (.24 + .55 * u("fus_length")))
    set_("fus_length", length)
    diameter = np.clip(length * (.045 + .15 * u("fus_diameter")), .025, .70)
    set_("fus_diameter", diameter)
    set_("fus_nose_fineness", .65 + 1.4 * u("fus_nose_fineness"))
    set_("fus_tail_fineness", .9 + 2.05 * u("fus_tail_fineness"))
    wing_x_unit = u("wing_x")
    canard = wing_x_unit > .75
    set_("wing_x", length * np.where(canard, .54 + .25 * u("wing_x"), .13 + .32 * u("wing_x")))
    set_("second_x", length * np.where(canard, .02 + .16 * u("second_x"), .69 + .27 * u("second_x")))
    area_unit = u("second_area_ratio")
    # Project choice, the first fifth is tailless. The rest favors small
    # secondary surfaces while covering continuously through tandem layouts.
    set_("second_area_ratio", np.where(area_unit < .20, 0, 1.25 * ((area_unit - .20) / .80) ** 2))
    set_("fin_mount", (get("fin_mount") == 1) & (get("fin_count") == 2) & (area_unit < .36))
    set_("fin_area", np.clip(span * root * (.035 + .21 * u("fin_area")), .004, .50))
    for i, channel in enumerate(CHANNELS):
        chord = u(f"{channel}_chord")
        set_(f"{channel}_chord", np.where(chord < .24, 0, .10 + .45 * chord))
        if i < 2:
            set_(f"{channel}_start", .45 + .32 * u(f"{channel}_start"))
            set_(f"{channel}_end", .82 + .18 * u(f"{channel}_end"))
        elif i == 5:
            set_(f"{channel}_start", .02 + .15 * u(f"{channel}_start"))
            set_(f"{channel}_end", .25 + .19 * u(f"{channel}_end"))
        else:
            set_(f"{channel}_start", .02 + .45 * u(f"{channel}_start"))
            set_(f"{channel}_end", .55 + .45 * u(f"{channel}_end"))
    library = seed_foils()
    for name, sl in FOIL_SLICES.items():
        f = unit[:, sl]
        primary = library[(f[:, 0] * len(library)).astype(int)]
        secondary = library[(f[:, 1] * len(library)).astype(int)]
        mix = .55 * f[:, 2:3]  # Project choice, keep the shape near a proven seed.
        weights = (1 - mix) * primary + mix * secondary
        # Project choice, perturb coefficients mildly to populate continuous
        # shapes off the pairwise line segments. The thickness check follows.
        weights[:, :-1] += .016 * (f[:, :-1] - .5)
        rows[:, sl] = weights
    return rows


def _local(unit, indices):
    bank = seed_bank()
    base = bank[indices % len(bank)]
    rows = base.copy()
    # Project choice, local perturbations scale with each field range. Discrete
    # selections and presence topology stay fixed. Missing controls stay absent.
    for i, spec in enumerate(DESIGN_SPEC):
        if spec.kind != "continuous" or spec.group == "mission":
            continue
        lo, hi = spec.bounds
        step = .05 * (hi - lo)
        if spec.group == "airfoils":
            step = .007 if not spec.name.endswith("_te") else .0006
        rows[:, i] = np.clip(base[:, i] + step * (2 * unit[:, i] - 1), lo, hi)
        if (spec.name.endswith("_chord") and spec.group == "controls") or spec.name == "second_area_ratio":
            rows[base[:, i] == 0, i] = 0
    return rows


def sample(n, seed=0, phase="global", *, start=0, payload_mass=0., payload_x=0.):
    """Return n valid raw designs, reproducible across calls and shard splits."""
    if n < 0 or start < 0 or seed < 0:
        raise ValueError("n, start and seed must be nonnegative")
    if not np.isfinite([payload_mass, payload_x]).all() or min(payload_mass, payload_x) < 0:
        raise ValueError("mission requires finite nonnegative mass and bay station")
    if phase not in ("seed", "local", "global"):
        raise ValueError(f"unknown sampling phase: {phase}")
    indices = np.arange(start, start + n)
    if phase == "seed":
        rows = seed_bank()[indices % len(seed_bank())].copy()
    else:
        from scipy.stats import qmc
        import warnings

        sequence = qmc.Sobol(d=N_RAW, scramble=True, seed=seed)
        if start:
            sequence.fast_forward(start)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The balance properties of Sobol")
            unit = sequence.random(n)
        rows = _global(unit) if phase == "global" else _local(unit, indices)
        ok, reasons = geometric_validity(rows)
        # Each rejected index receives its own deterministic continuation.
        # A shard split or retry therefore does not change any accepted row.
        for i in np.flatnonzero(~ok):
            retry_seed = np.random.default_rng(np.random.SeedSequence([seed, int(indices[i]), 1]))
            retry = qmc.Sobol(d=N_RAW, scramble=True, seed=retry_seed)
            # Project choice, bounded retries turn impossible geometry settings
            # into a clear configuration error instead of hanging a shard.
            for _ in range(16):
                candidates = retry.random(8)
                tested = _global(candidates) if phase == "global" else _local(candidates, np.full(8, indices[i]))
                good, _ = geometric_validity(tested)
                if good.any():
                    rows[i] = tested[np.flatnonzero(good)[0]]
                    break
            else:
                raise RuntimeError(f"no valid {phase} geometry at index {indices[i]}: {reasons[i]}")
    rows[:, FIELD_INDEX["payload_mass"]] = payload_mass
    rows[:, FIELD_INDEX["payload_x"]] = payload_x
    return rows
