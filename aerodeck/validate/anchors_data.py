"""Published anchor coefficients with transcription provenance."""

# Sources and edition differences are in refs/aerodeck_anchor_sources.md.
# Linear coefficients are per radian, using the source's S, b and c.
AEROSONDE_A = dict(
    CL0=.23, CD0=.0424, Cm0=.0135, CY0=0., Cl0=0., Cn0=0., CLa=5.61, CDa=.132, Cma=-2.74,
    CLq=7.95, CDq=0., Cmq=-38.21, CLde=.13, CDde=.0135, Cmde=-.99,
    CYb=-.98, Clb=-.13, Cnb=.073, CYp=0., Clp=-.51, Cnp=.069,
    CYr=0., Clr=.25, Cnr=-.095, CYda=.075, Clda=.17, Cnda=-.011,
    CYdr=.19, Cldr=.0024, Cndr=-.069,
)
AEROSONDE_B = AEROSONDE_A | dict(CD0=.043, CDa=.030)
AEROSONDE_C = AEROSONDE_B | dict(CYb=-.83, Clr=.045, Cnp=-.069)
X8_A = dict(
    CL0=.086735567, CD0=.019700012, Cm0=.02275, CY0=0., Cl0=0., Cn0=0., CLa=4.020328244,
    CDa1=.079091463, CDa2=1.055469987, Cma=-.4629,
    CLq=3.87, CDq=0., Cmq=-1.301237037, CLde=.278073620, Cmde=-.2292,
    CYb=-.223872157, Clb=-.084896286, Cnb=.0283, CYp=-.137355053, Clp=-.404198,
    Cnp=.004365512, CYr=.083868768, Clr=.0555206, Cnr=-.072,
    CYda=.043276403, Clda=.120188141, Cnda=-.00339,
)
# Gryte et al., ICUAS 2018, Table V and model Eq. 6.
# https://folk.ntnu.no/torarnj/icuasX8.pdf and DOI 10.1109/ICUAS.2018.8453370.
X8_WT = dict(
    CL0=.0867, CD0=.0197, Cm0=.0302, CY0=.00316, Cl0=.00413, Cn0=-.000471, CLa=4.02, CDa1=.0791, CDa2=1.06, Cma=-.126,
    CLde=.278, Cmde=-.206, CYb=-.224, Clb=-.0849, Cnb=.0283,
    CYda=.0433, Clda=.12, Cnda=-.00339,
)
X8_XFLR5 = dict(
    CL0=.0477, CD0=.0107, Cm0=.00439, CY0=1.08e-8, Cl0=1.29e-7, Cn0=1.51e-7, CLa=4.06, CDa1=-.00955, CDa2=1.1, Cma=-.227,
    CLq=3.87, Cmq=-1.3, CLde=.7, Cmde=-.325,
    CYb=-.194, Clb=-.0751, Cnb=.0312, CYp=-.137, Clp=-.404, Cnp=.00437,
    CYr=.0839, Clr=.0555, Cnr=-.012, CYda=.0439, Clda=.202, Cnda=-.00628,
)
ZAGI_A = dict(
    CL0=.09167, CD0=.01631, Cm0=-.02338, CLa=3.5016, CDa=.2108, Cma=-.5675,
    CLq=2.8932, CDq=0., Cmq=-1.3990, CLde=.2724, CDde=.3045, Cmde=-.3254,
    CYb=-.07359, Clb=-.02854, Cnb=-.00040, CYp=0., Clp=-.3209, Cnp=-.01297,
    CYr=0., Clr=.03066, Cnr=-.00434, CYda=0., Clda=.1682, Cnda=-.00328,
)
# Explicitly separated from the book transcription by refs/aerodeck_anchor_sources.md.
ZAGI_JTEC = ZAGI_A | dict(Clb=.02854, Cnb=.004, Cnr=-.1302, CD0=.0254, CLde=.2714)

PUBLISHED = {
    "Aerosonde": dict(
        mass=11., alpha=3., speed=32., cg_aft=.55,
        versions=(
            ("mavsim A", (.55, 2.8956, .18994), AEROSONDE_A),
            ("legacy Python", (.55, 2.8956, .18994), AEROSONDE_B),
            ("MATLAB", (.55, 2.90, .19), AEROSONDE_C),
        ),
    ),
    "Skywalker X8": dict(
        mass=3.364, alpha=3.25, speed=18., cg_aft=.44,
        versions=(
            ("authors’ repo", (.75, 2.10, .357142857), X8_A),
            ("WT Table V", (.75, 2.10, .357), X8_WT),
            ("XFLR5 Table V", (.75, 2.10, .357), X8_XFLR5),
        ),
    ),
    "Zagi": dict(
        mass=1.56, alpha=3., speed=10., cg_aft=.145,
        versions=(
            ("book transcription", (.2589, 1.4224, .3302), ZAGI_A),
            ("jtec modified", (.2589, 1.4224, .3302), ZAGI_JTEC),
        ),
    ),
}
