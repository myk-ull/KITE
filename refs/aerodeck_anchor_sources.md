# Anchor aircraft: published coefficients (sources for plan-aerodeck.md section 5.3)

Transcribed 2026-12-05. Body axes, coefficients non-dimensional, angles and rates in radians, moments about the
published CG. Where versions disagree, every version is listed; the anchor report compares against all of them.

## Aerosonde (Beard & McLain, *Small Unmanned Aircraft*, Princeton 2012; BYU mavsim)

Version A (primary): https://raw.githubusercontent.com/byu-magicc/mavsim_public/main/mavsim_python/parameters/aerosonde_parameters.py

```
mass = 11.  Jx = 0.8244  Jy = 1.135  Jz = 1.759  Jxz = 0.1204
S_wing = 0.55  b = 2.8956  c = 0.18994  S_prop = 0.2027  e = 0.9  M = 50.0  alpha0 = 0.47  epsilon = 0.16
C_L_0 = 0.23  C_D_0 = 0.0424  C_m_0 = 0.0135  C_L_alpha = 5.61  C_D_alpha = 0.132  C_m_alpha = -2.74
C_L_q = 7.95  C_D_q = 0.0  C_m_q = -38.21  C_L_delta_e = 0.13  C_D_delta_e = 0.0135  C_m_delta_e = -0.99
C_D_p = 0.043
C_Y_0 = 0  C_ell_0 = 0  C_n_0 = 0
C_Y_beta = -0.98  C_ell_beta = -0.13  C_n_beta = 0.073
C_Y_p = 0.0  C_ell_p = -0.51  C_n_p = 0.069
C_Y_r = 0.0  C_ell_r = 0.25  C_n_r = -0.095
C_Y_delta_a = 0.075  C_ell_delta_a = 0.17  C_n_delta_a = -0.011
C_Y_delta_r = 0.19  C_ell_delta_r = 0.0024  C_n_delta_r = -0.069
D_prop = 0.508 m (20 in)  KV = 145 rpm/V  R_motor = 0.042  i0 = 1.5  ncells = 12
C_Q2 = -0.01664  C_Q1 = 0.004970  C_Q0 = 0.005230  C_T2 = -0.1079  C_T1 = -0.06044  C_T0 = 0.09357
```
Version B (legacy_mavsim_python): C_D_0 = 0.043, C_D_alpha = 0.03, C_D_p = 0.0; otherwise as A.
Version C (mavsim_matlab): Jx = 0.824, Jxz = 0.120, b = 2.90, c = 0.19, C_D_0 = 0.043, C_D_alpha = 0.030, C_D_p = 0,
C_Y_beta = -0.83, C_ell_r = 0.045, C_n_p = -0.069.
Caveat (mavsim README): the real Aerosonde weighs about 25 kg and cruises at about 35 m/s; the code uses 11 kg.
Published geometry beyond S, b, c is not given: rebuild a conventional layout (straight tapered wing, conventional
tail, twin-boom-free fuselage) matching S, b, c; document every geometric assumption in the anchor report.

## Skywalker X8 (Gryte, Hann, Alam, Rohac, Johansen, ICUAS 2018, DOI 10.1109/ICUAS.2018.8453370)

Source: https://github.com/krisgry/x8 `x8_param.mat` (authors' repository), decoded with scipy.io.loadmat.
Repo README: Cm_0, Cm_alpha, Cm_delta_e were changed from the paper's wind-tunnel fit to match flight tests;
C_n_r is 6× the XFLR value; inertia is from rough tests; thrust model is borrowed from the Aerosonde.

```
mass = 3.364  Jx = 1.229  Jy = 0.1702  Jz = 0.8808  Jxz = 0.9343  r_cg = [0 0 0]
S_wing = 0.75  b = 2.1  c = 0.357142857
C_L_0 = 0.086735567  C_L_alpha = 4.020328244  C_L_q = 3.87  C_L_delta_e = 0.278073620
C_D_0 = 0.019700012  C_D_alpha1 = 0.079091463  C_D_alpha2 = 1.055469987  C_D_beta1 = -0.005842980
C_D_beta2 = 0.147811931  C_D_q = 0  C_D_delta_e = 0.063347397   (drag uses delta_e^2)
C_m_0 = 0.02275  C_m_alpha = -0.4629  C_m_q = -1.301237037  C_m_delta_e = -0.2292
C_Y_0 = 0  C_Y_beta = -0.223872157  C_Y_p = -0.137355053  C_Y_r = 0.083868768  C_Y_delta_a = 0.043276403  C_Y_delta_r = 0
C_l_0 = 0  C_l_beta = -0.084896286  C_l_p = -0.404198  C_l_r = 0.0555206  C_l_delta_a = 0.120188141  C_l_delta_r = 0
C_n_0 = 0  C_n_beta = 0.0283  C_n_p = 0.004365512  C_n_r = -0.072  C_n_delta_a = -0.00339  C_n_delta_r = 0
```
Note the repo's Jxz = 0.9343 is larger than Jx·Jz allows physically for a typical flying wing; report it, do not use
it to judge our mass model. The paper's own Cm values are in the accepted manuscript
(https://folk.ntnu.no/torarnj/icuasX8.pdf, not yet read): fetch it during M0 and add them as Version B.
Geometry for the rebuild: Skywalker X8 published planform (span 2.12 m, swept tapered flying wing, winglets as
vertical surfaces, elevons); measure from the manufacturer drawing or the Gryte/Løw-Hansen papers and document.
Løw-Hansen et al. 2024 (AIAA) list mass 3.364 kg, span 2.10 m, chord 0.36 m, area 0.75 m².

## Zagi flying wing (Beard & McLain 2012, Appendix E, Table E.2)

No primary text was readable (book PDF behind sign-in). Two independent third-party transcriptions agree:
- https://github.com/jtec/uavsimblockset `uavsimblockset_init.m` (`uavsim.zagi.*`, modified copies flagged below)
- https://github.com/Scarter668/graph-of-convex-set-optimization-fixed-wing `notes.txt`
- also referenced in byu-magicc/vtolsim `parameters/convergence_parameters.py` and byuflowlab/SixDOF.jl docs.

```
mass = 1.56  Jx = 0.1147  Jy = 0.0576  Jz = 0.1712  Jxz = 0.0015
S = 0.2589  b = 1.4224  c = 0.3302  S_prop = 0.0314  e = 0.9  M = 50  alpha0 = 0.4712  sweep ≈ 10 deg (jtec)
C_L_0 = 0.09167  C_D_0 = 0.01631  C_m_0 = -0.02338
C_L_alpha = 3.5016  C_D_alpha = 0.2108  C_m_alpha = -0.5675
C_L_q = 2.8932  C_D_q = 0  C_m_q = -1.3990
C_L_delta_e = 0.2724  C_D_delta_e = 0.3045  C_m_delta_e = -0.3254
C_Y_beta = -0.07359  C_ell_beta = -0.02854 (jtec lists +0.02854; sign unverified)  C_n_beta = -0.00040
C_Y_p = 0  C_ell_p = -0.3209  C_n_p = -0.01297
C_Y_r = 0  C_ell_r = 0.03066  C_n_r = -0.00434
C_Y_delta_a = 0  C_ell_delta_a = 0.1682  C_n_delta_a = -0.00328
```
Known issues: the mavsim README says the textbook's Zagi coefficients have "some issues"; jtec's copy multiplies
C_n_beta by −10 and C_n_r by 30 and sets C_D_0 = 0.0254 and C_L_delta_e = 0.2714 to make the model fly. Cn_beta
negative (directionally unstable) in the book set is one such issue: report our value next to it, do not tune.
Geometry: Zagi 400-class EPP foam flying wing, span 1.42 m, ~10° sweep, winglets; document assumptions.
