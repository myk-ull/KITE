"""Continuous Kulfan airfoils from the bundled UIUC coordinate database."""

from functools import lru_cache
from math import comb

import numpy as np

from .design import FOIL_WEIGHTS

# Project choice, selected named UIUC foils span symmetric, cambered and
# reflexed sections used on small aircraft. Weights are fitted by AeroSandbox.
FOIL_SEEDS = ("naca0010", "naca0012", "naca2412", "naca4412", "clarky",
              "e205", "e387", "sd7037", "mh45", "mh60", "s5010")


@lru_cache(maxsize=None)
def fitted_foil(name):
    import aerosandbox as asb

    foil = asb.Airfoil(name).to_kulfan_airfoil(n_weights_per_side=FOIL_WEIGHTS)
    weights = np.r_[foil.lower_weights, foil.upper_weights, foil.leading_edge_weight, foil.TE_thickness]
    # Project choice, canonicalize linear-solver roundoff across BLAS builds.
    # Twelve decimals retain more precision than the raw float32 representation.
    weights = np.round(weights, decimals=12)
    weights.setflags(write=False)
    return weights


@lru_cache(maxsize=1)
def seed_foils():
    return np.stack([fitted_foil(name) for name in FOIL_SEEDS])


def make_foil(weights):
    import aerosandbox as asb

    return asb.KulfanAirfoil(
        lower_weights=weights[:FOIL_WEIGHTS],
        upper_weights=weights[FOIL_WEIGHTS:2 * FOIL_WEIGHTS],
        leading_edge_weight=weights[-2],
        TE_thickness=weights[-1],
    )


# Cosine-spaced stations expose crossings near leading and trailing edges.
# 63 interior stations are a project choice for the geometric validity check.
FOIL_X = (1 - np.cos(np.linspace(0, np.pi, 65)[1:-1])) / 2
_BERNSTEIN = np.stack([
    comb(FOIL_WEIGHTS - 1, i) * FOIL_X ** i * (1 - FOIL_X) ** (FOIL_WEIGHTS - 1 - i)
    for i in range(FOIL_WEIGHTS)
])
_THICKNESS_BASIS = _BERNSTEIN * np.sqrt(FOIL_X) * (1 - FOIL_X)


def thickness_profile(weights):
    return (
        (weights[..., FOIL_WEIGHTS:2 * FOIL_WEIGHTS] - weights[..., :FOIL_WEIGHTS]) @ _THICKNESS_BASIS
        + weights[..., -1, None] * FOIL_X
    )
