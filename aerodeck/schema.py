"""Shared v0.1 aero-deck schema (plan-aerodeck.md, Appendix A)."""

import numpy as np

# Appendix A.2. Radians and SI are used at the package boundary.
ALPHA_DEG = np.concatenate(([-90., -60., -40., -25., -15.],
                            np.linspace(-10., 20., 21),
                            [25., 30., 40., 60., 90.]))
BETA_DEG = np.array([-20., -10., -5., -2.5, 0., 2.5, 5., 10., 20.])
ALPHA_RAD = np.deg2rad(ALPHA_DEG)
BETA_RAD = np.deg2rad(BETA_DEG)
V_MS = np.array([8., 16., 32.])
DELTA_NORM = np.linspace(-1., 1., 9)

# Appendix A.3. These are physical channels, independent of control mixing.
CHANNELS = (
    "main_outboard_sym",
    "main_outboard_antisym",
    "second_sym",
    "second_antisym",
    "vertical",
    "main_inboard_sym",
)

# Appendix A.4. Moments use the main-wing root quarter-chord as reference.
COEFFS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
RATE_COEFFS = ("CLq", "CDq", "Cmq", "CYp", "Clp", "Cnp", "CYr", "Clr", "Cnr")
REF_FIELDS = ("S", "b", "c", "x_ref")
STATIC_SHAPE = (len(COEFFS), len(ALPHA_RAD), len(BETA_RAD), len(V_MS))
RATES_SHAPE = (len(RATE_COEFFS), len(ALPHA_RAD), len(V_MS))
CONTROLS_SHAPE = (len(CHANNELS), len(COEFFS), len(DELTA_NORM), len(ALPHA_RAD), len(V_MS))
MASK_SHAPE = (len(CHANNELS),)
REFS_SHAPE = (len(REF_FIELDS),)

# Appendix A.6. The grammar populates this list in place at import time.
RAW_FIELDS: list[str] = []
GENERATOR_VERSION = "0.1"
SCHEMA_VERSION = "0.1"
