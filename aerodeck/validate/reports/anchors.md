# M0 validation anchors

Checkout commit `219c7b21943d52353e0cd4e423c1178297ffac78` with working-tree changes. Generator `0.1`.

Reproduce with `.venv/bin/python -m aerodeck.validate.anchors --device cpu`.

The analysis linearizes AeroBuildup at representative angle and speed, with the controls neutral. Angles and speeds are fixed comparison conditions. Pitch moments use a fixed comparison CG and are renormalized to each source’s reference area and lengths. Static zero subscripts in the table are tangent intercepts at the stated angle. X8 drag slope includes both published angle terms. Positive aileron in the comparison convention raises the right trailing edge, the opposite sign of raw channel 1. Rudder sense follows the unmirrored vertical-surface convention in AeroSandbox.

Sources are [the supplied anchor transcriptions](../../../refs/aerodeck_anchor_sources.md) and [Gryte et al., ICUAS 2018, Table V](https://folk.ntnu.no/torarnj/icuasX8.pdf). A dash means the source or reconstruction does not provide a comparable value.

Geometry stations are aft of the nose and angles are in degrees. Chords, span and diameter are in metres, fin area is in m² and fuselage fineness is in diameters. Two wingtip fins mount at the main tip with trailing edges aligned. Fin taper is 0.65. Fuselages use the grammar’s round cross-sections, pointed ends and no discrete protrusions. Every model has zero mission payload and neutral thrust-line angle and offset. Parts stand in for the published aircraft hardware and never feed back into their aerodynamic comparisons.

## Aerosonde

The book’s span and area are prescribed. Main section NACA 2412, tail NACA 0012 and fins NACA 0010 are project choices. The 0.55 m comparison CG is a geometry-based assumption near the main wing’s quarter chord. The source provides an 11 kg simulator airframe and notes the real aircraft at about 25 kg. The reconstructed electric system has a different mass basis.

- Main wing — `wing_span` 2.8956, `wing_root_chord` 0.19994, `wing_taper` 0.9, `wing_sweep` 0, `wing_dihedral` 3, `wing_twist` 0, `wing_incidence` 0, `wing_x` 0.5.
- Second surface — `second_area_ratio` 0.21, `second_ar` 4.3, `second_taper` 0.7, `second_sweep` 8, `second_dihedral` 0, `second_incidence` 0, `second_x` 1.66.
- Fins — `fin_count` 1, `fin_mount` 0, `fin_area` 0.073, `fin_ar` 1.4, `fin_sweep` 18, `fin_cant` 0.
- Fuselage — `fus_length` 2.02, `fus_diameter` 0.21, `fus_nose_fineness` 1.5, `fus_tail_fineness` 5.
- `main_outboard_antisym` — chord fraction 0.25, span 0.55–0.95, limit 20°.
- `second_sym` — chord fraction 0.28, span 0.12–0.95, limit 25°.
- `vertical` — chord fraction 0.32, span 0.10–0.96, limit 28°.
- `main_inboard_sym` — chord fraction 0.26, span 0.06–0.50, limit 25°.
- Electric mass proxies — SII-5525-170KV, 20x10E, Molicel INR-21700-P42A, Tribunus II+ 14-200A, HS-645MG, Matek F405-WING-V2, 12S2P, tractor.

Design `25006916b2821712` uses α 3°, V 32 m/s and CG 0.550 m aft of the nose for comparison. Model S 0.5500 m², b 2.8956 m and MAC 0.1901 m. Neutral point 0.690 m aft of the nose.

Model empty mass **4.652 kg** vs **11 kg** published (-6.348 kg). Mass-model CG is 0.671 m aft, battery fit True, target balance True.

Generator flags — finite True, symmetry True, aileron_sign True, elevator_sign True, lift_slope True, smoothness False, low_reynolds False.

| Coefficient | Model | mavsim A | legacy Python | MATLAB |
|:--|--:|--:|--:|--:|
| CL0 | 0.21323 | 0.23 | 0.23 | 0.23 |
| CD0 | 0.013574 | 0.0424 | 0.043 | 0.043 |
| Cm0 | -0.014425 | 0.0135 | 0.0135 | 0.0135 |
| CY0 | 0 | 0 | 0 | 0 |
| Cl0 | -0 | 0 | 0 | 0 |
| Cn0 | -0 | 0 | 0 | 0 |
| CLa | 7.0747 | 5.61 | 5.61 | 5.61 |
| CDa | 0.26562 | 0.132 | 0.03 | 0.03 |
| Cma | -5.2197 | -2.74 | -2.74 | -2.74 |
| CLq | 11.524 | 7.95 | 7.95 | 7.95 |
| CDq | -0.27244 | 0 | 0 | 0 |
| Cmq | -73.57 | -38.21 | -38.21 | -38.21 |
| CLde | 0.67167 | 0.13 | 0.13 | 0.13 |
| CDde | 0.025524 | 0.0135 | 0.0135 | 0.0135 |
| Cmde | -4.1409 | -0.99 | -0.99 | -0.99 |
| CYb | -0.28249 | -0.98 | -0.98 | -0.83 |
| Clb | -0.088541 | -0.13 | -0.13 | -0.13 |
| Cnb | 0.047561 | 0.073 | 0.073 | 0.073 |
| CYp | -0.18616 | 0 | 0 | 0 |
| Clp | -0.96206 | -0.51 | -0.51 | -0.51 |
| Cnp | -0.11727 | 0.069 | 0.069 | -0.069 |
| CYr | 0.25883 | 0 | 0 | 0 |
| Clr | 0.13083 | 0.25 | 0.25 | 0.045 |
| Cnr | -0.10606 | -0.095 | -0.095 | -0.095 |
| CYda | 0.075198 | 0.075 | 0.075 | 0.075 |
| Clda | 0.53719 | 0.17 | 0.17 | 0.17 |
| Cnda | 0.025478 | -0.011 | -0.011 | -0.011 |
| CYdr | -0.38306 | 0.19 | 0.19 | 0.19 |
| Cldr | -0.021262 | 0.0024 | 0.0024 | 0.0024 |
| Cndr | 0.16886 | -0.069 | -0.069 | -0.069 |

Model coefficients use the first source’s normalization. Differences between source reference lengths are rounding-scale for this comparison.

| Spot check | AeroBuildup | VLM |
|:--|--:|--:|
| CLa | 7.0747 | 6.0758 |
| Cnb | 0.047563 | 0.14554 |
| Clb | -0.088541 | -0.070851 |
| x_np_body | -0.69014 | -0.68181 |

## Skywalker X8

The 2.10 m span, 0.75 m² area and 0.44 m CG are from the authors’ sources. Main MH60 and fin NACA 0010 sections, taper, tip twist, winglet and center-body dimensions are project choices. Gryte et al. did not identify the actual section. The 28.3° reported sweep is interpreted as leading-edge sweep. The paper’s reference chord differs from the simple trapezoid MAC. WT pitch Cma is −0.126, XFLR5 gives −0.227 and the flight-adjusted repo gives −0.4629. The repo’s listed Jxz is excluded from mass comparison because the principal moments violate the rigid-body triangle inequality. [Løw-Hansen et al., Table 1](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/AD3B5D4E758CCF5A87B07ECF1C23EA0A/S0001924026102346a.pdf/div-class-title-uav-icing-system-identification-of-leading-edge-rime-ice-effects-on-a-small-fixed-wing-drone-div.pdf#page=4)

- Main wing — `wing_span` 2.1, `wing_root_chord` 0.49261, `wing_taper` 0.45, `wing_sweep` 28.3, `wing_dihedral` 0, `wing_twist` -2, `wing_incidence` 0, `wing_x` 0.1.
- Second surface — `second_area_ratio` 0, `second_ar` 4, `second_taper` 0.7, `second_sweep` 8, `second_dihedral` 0, `second_incidence` 0, `second_x` 0.96.
- Fins — `fin_count` 2, `fin_mount` 1, `fin_area` 0.04, `fin_ar` 1.1, `fin_sweep` 25, `fin_cant` 5.
- Fuselage — `fus_length` 0.81, `fus_diameter` 0.2, `fus_nose_fineness` 1.35, `fus_tail_fineness` 1.7.
- `main_outboard_sym` — chord fraction 0.24, span 0.55–0.95, limit 20°.
- `main_outboard_antisym` — chord fraction 0.24, span 0.55–0.95, limit 20°.
- `vertical` — chord fraction 0.32, span 0.10–0.96, limit 28°.
- Electric mass proxies — SII-3020-780KV, 12x6E, Molicel INR-21700-P42A, Skywalker 40A V2, HS-82MG, Matek F405-WING-V2, 4S2P, pusher.

Design `dcb8c194d6eec7d9` uses α 3.25°, V 18 m/s and CG 0.440 m aft of the nose for comparison. Model S 0.7500 m², b 2.1000 m and MAC 0.3743 m. Neutral point 0.439 m aft of the nose.

Model empty mass **2.215 kg** vs **3.364 kg** published (-1.149 kg). Mass-model CG is 0.490 m aft, battery fit True, target balance False.

Generator flags — finite True, symmetry True, aileron_sign True, elevator_sign True, lift_slope True, smoothness False, low_reynolds False.

| Coefficient | Model | authors’ repo | WT Table V | XFLR5 Table V |
|:--|--:|--:|--:|--:|
| CL0 | 0.021229 | 0.086736 | 0.0867 | 0.0477 |
| CD0 | 0.0044185 | 0.0197 | 0.0197 | 0.0107 |
| Cm0 | 0.010303 | 0.02275 | 0.0302 | 0.00439 |
| CY0 | 0 | 0 | 0.00316 | 1.08e-08 |
| Cl0 | -0 | 0 | 0.00413 | 1.29e-07 |
| Cn0 | -0 | 0 | -0.000471 | 1.51e-07 |
| CLa | 5.0436 | 4.0203 | 4.02 | 4.06 |
| Cma | 0.0077964 | -0.4629 | -0.126 | -0.227 |
| CLq | -0.10259 | 3.87 | — | 3.87 |
| CDq | 0.020718 | 0 | — | — |
| Cmq | -1.129 | -1.3012 | — | -1.3 |
| CLde | 1.1938 | 0.27807 | 0.278 | 0.7 |
| Cmde | -0.51995 | -0.2292 | -0.206 | -0.325 |
| CYb | -0.12009 | -0.22387 | -0.224 | -0.194 |
| Clb | -0.0023163 | -0.084896 | -0.0849 | -0.0751 |
| Cnb | -0.0020945 | 0.0283 | 0.0283 | 0.0312 |
| CYp | -0.0087403 | -0.13736 | — | -0.137 |
| Clp | -0.63047 | -0.4042 | — | -0.404 |
| Cnp | -0.065949 | 0.0043655 | — | 0.00437 |
| CYr | 0.041451 | 0.083869 | — | 0.0839 |
| Clr | 0.033949 | 0.055521 | — | 0.0555 |
| Cnr | -0.0092991 | -0.072 | — | -0.012 |
| CYda | -0.010451 | 0.043276 | 0.0433 | 0.0439 |
| Clda | 0.43957 | 0.12019 | 0.12 | 0.202 |
| Cnda | 0.024869 | -0.00339 | -0.00339 | -0.00628 |
| CDa | 0.22093 | 0.19883 | 0.19935 | 0.11524 |

WT longitudinal drag uses a quadratic elevator term (0.0633 per rad²). The authors’ repo gives 0.063347397, and XFLR5 gives 0.0196. A first derivative at zero deflection is zero for all three.

Model coefficients use the first source’s normalization. Differences between source reference lengths are rounding-scale for this comparison.

| Spot check | AeroBuildup | VLM |
|:--|--:|--:|
| CLa | 5.0436 | 4.3954 |
| Cnb | 0.011411 | 0.025166 |
| Clb | -0.0023163 | -0.059829 |
| x_np_body | -0.43885 | -0.45471 |

## Zagi

Span, area and nominal 10° sweep come from the supplied sources. The MH45 main and NACA 0010 winglets, taper, twist and small modeled center body are project choices. The published 0.3302 m reference chord exceeds this reconstruction’s root chord. The moment origin assumes a station 0.145 m aft of the nose. The book’s negative Cnβ and the alternate Clβ sign are shown directly.

- Main wing — `wing_span` 1.4224, `wing_root_chord` 0.27578, `wing_taper` 0.32, `wing_sweep` 10, `wing_dihedral` 2, `wing_twist` -2, `wing_incidence` 0, `wing_x` 0.02.
- Second surface — `second_area_ratio` 0, `second_ar` 4, `second_taper` 0.7, `second_sweep` 8, `second_dihedral` 0, `second_incidence` 0, `second_x` 0.96.
- Fins — `fin_count` 2, `fin_mount` 1, `fin_area` 0.024, `fin_ar` 1.15, `fin_sweep` 18, `fin_cant` 0.
- Fuselage — `fus_length` 0.39, `fus_diameter` 0.06, `fus_nose_fineness` 1.35, `fus_tail_fineness` 2.
- `main_outboard_sym` — chord fraction 0.23, span 0.55–0.95, limit 20°.
- `main_outboard_antisym` — chord fraction 0.23, span 0.55–0.95, limit 20°.
- `vertical` — chord fraction 0.32, span 0.10–0.96, limit 28°.
- Electric mass proxies — SII-2208-1280KV, 6x4E, Molicel INR-21700-P42A, Skywalker 20A V2, HS-55, Matek F405-WING-V2, 3S1P, pusher.

Design `72c95192f47e18b7` uses α 3°, V 10 m/s and CG 0.145 m aft of the nose for comparison. Model S 0.2589 m², b 1.4224 m and MAC 0.1981 m. Neutral point 0.113 m aft of the nose.

Model empty mass **0.668 kg** vs **1.56 kg** published (-0.892 kg). Mass-model CG is 0.195 m aft, battery fit False, target balance False.

Generator flags — finite True, symmetry True, aileron_sign True, elevator_sign True, lift_slope True, smoothness False, low_reynolds True.

| Coefficient | Model | book transcription | jtec modified |
|:--|--:|--:|--:|
| CL0 | 0.10924 | 0.09167 | 0.09167 |
| CD0 | 0.013934 | 0.01631 | 0.0254 |
| Cm0 | -0.0034919 | -0.02338 | -0.02338 |
| CLa | 4.4769 | 3.5016 | 3.5016 |
| CDa | 0.15785 | 0.2108 | 0.2108 |
| Cma | 0.42799 | -0.5675 | -0.5675 |
| CLq | -0.74922 | 2.8932 | 2.8932 |
| CDq | 0.027255 | 0 | 0 |
| Cmq | -0.096447 | -1.399 | -1.399 |
| CLde | 0.82265 | 0.2724 | 0.2714 |
| CDde | 0.029833 | 0.3045 | 0.3045 |
| Cmde | 0.012756 | -0.3254 | -0.3254 |
| CYb | -0.14198 | -0.07359 | -0.07359 |
| Clb | -0.038489 | -0.02854 | 0.02854 |
| Cnb | -0.0089157 | -0.0004 | 0.004 |
| CYp | -0.083043 | 0 | 0 |
| Clp | -0.51385 | -0.3209 | -0.3209 |
| Cnp | -0.061971 | -0.01297 | -0.01297 |
| CYr | 0.00574 | 0 | 0 |
| Clr | 0.043869 | 0.03066 | 0.03066 |
| Cnr | -0.0045999 | -0.00434 | -0.1302 |
| CYda | 0.027731 | 0 | 0 |
| Clda | 0.30086 | 0.1682 | 0.1682 |
| Cnda | 0.015179 | -0.00328 | -0.00328 |

| Spot check | AeroBuildup | VLM |
|:--|--:|--:|
| CLa | 4.4769 | 4.936 |
| Cnb | -0.0026756 | -0.0037305 |
| Clb | -0.038489 | -0.092124 |
| x_np_body | -0.11334 | -0.12376 |

## Interpretation

Differences include uncertain geometry, reference CG, wing-body coupling, the simplified hinge model and the source measurement or identification method. VLM is a separate inviscid check with fuselage and viscous effects omitted. The AeroBuildup control model shifts section incidence and drag with the direct section pitching-moment increment from hinge deformation omitted.

The AeroBuildup curves and the component masses are retained as computed. The formal anchor gate requires review of these comparisons.
