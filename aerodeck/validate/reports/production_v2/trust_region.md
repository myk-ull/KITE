# RL trust region

Base commit `106e52f24661b17200268b7e8dc59f1b300e2575`

Python source SHA-256 `8f08068b5c0adb48336a05d0dca085999563c461b88fd6c3128a7687b290c684`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.trust_calibrate --data data/bulk1 --checkpoint data/bulk1/deploy-all.pt --device cuda --output data/bulk1/trust_region.json --report aerodeck/validate/reports/production_v2/trust_region.md --repo-json aerodeck/validate/reports/production_v2/trust_region.json`

Checkpoint SHA-256 `6326915e64834dbc96d28ff0213aa6d5714931558ccec8dc881350492dd39736`. Training source SHA-256 `8f08068b5c0adb48336a05d0dca085999563c461b88fd6c3128a7687b290c684`.

Calibration used the checkpoint’s 9,161 frozen `test_random` designs. The fitting partition has 6,107 designs. The independent audit has 3,054. Existing random train/validation/test hash buckets were preserved. Former canard and corner holdouts entered the same 80/10/10 hash split. The validation partition was used during training, including to calibrate the checkpoint’s ensemble OOD flag.

**The selected point meets the bars in fitting and misses them or lacks support in the independent audit.**

The sign bar is 99% per derivative and applicable control-response coefficient. The Tier 1 agreement bar is 97%. Project-choice support requires 100 designs per applicable sign and 34 paired Tier 1 decisions. This excludes one-off results. An absent channel is outside its sign denominator. Stability signs and control-power signs are evaluated separately at the three A.2 speed knots, with the Section 11 acceptance derivative convention near neutral angles and controls. Tier 1 uses the full-envelope acceptance label and nonlinear step test. Trim compares each predicted solution at the truth deck’s corresponding speed.

The Section 8.4 search targets the A.3 primary pitch, roll and yaw responses, including both axes of second-surface antisymmetric control. The inboard flap's pitching moment is a diagnostic. This report covers the Section 8.4 sign and label selection, with NP and trim assessed separately.

## Selected thresholds

Allowed trained layouts are conventional, twin-fin, tandem, v-tail, canard, tailless.
Normalized whole-deck spread must be ≤ 0.87319565. The checkpoint OOD flag must be false. It uses distance ≤ 1.846872 and spread ≤ 0.15534866.

Each present pitch or yaw response must exceed its floor in absolute coefficient power per unit normalized deflection at every A.2 speed.

| Response | Floor |
|---|---:|
| main_outboard_sym/Cm | 0 |
| second_sym/Cm | 0 |
| second_antisym/Cn | 0.015840642 |
| vertical/Cn | 0 |

The table shows calibrated changes to the inclusive raw design box. The JSON contains all raw bounds, and unchanged limits use the sources in the grammar. The mission bounds come from observed fitting inputs under Section 3.1.

| Raw field | Lower | Upper | Unit |
|---|---:|---:|---|
| wing_x | -1 | 0.61947763 | m |
| fin_ar | 1.1408348 | 3.5 | ratio |
| wing_root_upper_1 | -2 | 0.20908938 | CST |
| second_lower_1 | -0.24028523 | 2 | CST |
| second_upper_0 | 0.088987552 | 2 | CST |
| second_upper_4 | -2 | 0.29883075 | CST |
| second_upper_5 | 0.093012087 | 2 | CST |
| second_te | 0.0018053326 | 0.04 | chord |
| servo | 2 | 4 | index |
| payload_mass | 0 | 0 | kg |
| payload_x | 0 | 0 | m |

## Coverage and accuracy on the fitting partition

For each coverage target the table gives the best searched point retaining at least that fraction. The ranking first prefers adequate support and a passing gate. Among passing candidates it maximizes coverage. When bars cannot be met, it minimizes the largest miss rate relative to its Section 8.4 budget at adequate support, then prefers larger coverage. If support itself is inadequate, the ranking minimizes the support shortfall first. The empirical search uses a finite set of quantile cuts and a beam across coverage levels.

| Point | Retained | Coverage | Worst applicable sign | Tier 1 agreement | Tier 1 pairs | All bars and support |
|---|---:|---:|---:|---:|---:|---|
| Unfiltered held-out data | 6,107 | 100.00% | 80.56% | 96.95% | 524 | fail |
| Grammar, mission domain, OOD and zero authority floors | 5,509 | 90.21% | 79.81% | 97.58% | 496 | fail |
| Selected | 1,180 | 19.32% | 99.04% | 98.59% | 71 | pass |
| At least 80% | 4,889 | 80.06% | 86.41% | 97.84% | 464 | fail |
| At least 65% | 3,992 | 65.37% | 96.03% | 97.97% | 394 | fail |
| At least 50% | 3,076 | 50.37% | 96.91% | 97.96% | 196 | fail |
| At least 35% | 2,139 | 35.03% | 97.79% | 96.23% | 106 | fail |
| At least 25% | 1,543 | 25.27% | 98.47% | 98.72% | 78 | fail |
| At least 15% | 1,180 | 19.32% | 99.04% | 98.59% | 71 | pass |
| At least 10% | 1,180 | 19.32% | 99.04% | 98.59% | 71 | pass |
| At least 5% | 1,180 | 19.32% | 99.04% | 98.59% | 71 | pass |
| At least 2% | 1,180 | 19.32% | 99.04% | 98.59% | 71 | pass |
| At least 1% | 1,180 | 19.32% | 99.04% | 98.59% | 71 | pass |
| At least 0% | 1,180 | 19.32% | 99.04% | 98.59% | 71 | pass |

## Accuracy inside the selected region

### Threshold fitting

The selected region retains 1,180/6,107 designs (19.32%). The sign and Tier 1 bars with minimum support pass on this partition.

| Metric | Matches / points | Agreement | Section 8.4 result |
|---|---:|---:|---|
| Cm_alpha | 3,534 / 3,540 | 99.83% | pass |
| Cn_beta | 3,506 / 3,540 | 99.04% | pass |
| Cl_beta | 3,527 / 3,540 | 99.63% | pass |
| main_outboard_sym/Cm | 1,064 / 1,071 | 99.35% | pass |
| main_outboard_antisym/Cl | 3,445 / 3,450 | 99.86% | pass |
| second_sym/Cm | 2,543 / 2,556 | 99.49% | pass |
| second_antisym/Cl | 852 / 855 | 99.65% | pass |
| second_antisym/Cn | 852 / 855 | 99.65% | pass |
| vertical/Cn | 2,672 / 2,679 | 99.74% | pass |
| Tier 1 | 70 / 71 | 98.59% | pass |
| main_inboard_sym/Cm (diagnostic) | 2,553 / 2,664 | 95.83% | reported |

Tier 1 compares 71 pairs. 1,109 retained designs have an unevaluated truth or prediction. The confusion matrix is `[[69, 0], [1, 1]]` with truth rows, predicted columns, false then true.

Neutral-point absolute p95 is 5.394% MAC (3,540/3,540 finite predictions with defined truth, 0 undefined truth points). The Section 11 bar is 2% MAC.

| Truth trim slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (°) | Elevator p95 (°) | Elevator pairs |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8.82 | 554 | 530 | 0.654 | 2.559 | 530 |
| 2 | 20.35 | 1,047 | 1,042 | 0.471 | 2.150 | 1,042 |
| 3 | 32.00 | 305 | 163 | 3.625 | 5.107 | 163 |

The Section 11 p95 trim bars are 0.5° in α and 1° in elevator.

### Independent audit

The selected region retains 602/3,054 designs (19.71%). The sign and Tier 1 bars with minimum support fail on this partition.

| Metric | Matches / points | Agreement | Section 8.4 result |
|---|---:|---:|---|
| Cm_alpha | 1,804 / 1,806 | 99.89% | pass |
| Cn_beta | 1,777 / 1,806 | 98.39% | fail |
| Cl_beta | 1,796 / 1,806 | 99.45% | pass |
| main_outboard_sym/Cm | 574 / 582 | 98.63% | fail |
| main_outboard_antisym/Cl | 1,769 / 1,770 | 99.94% | pass |
| second_sym/Cm | 1,294 / 1,305 | 99.16% | pass |
| second_antisym/Cl | 374 / 381 | 98.16% | fail |
| second_antisym/Cn | 381 / 381 | 100.00% | pass |
| vertical/Cn | 1,434 / 1,437 | 99.79% | pass |
| Tier 1 | 35 / 35 | 100.00% | pass |
| main_inboard_sym/Cm (diagnostic) | 1,280 / 1,350 | 94.81% | reported |

Tier 1 compares 35 pairs. 567 retained designs have an unevaluated truth or prediction. The confusion matrix is `[[35, 0], [0, 0]]` with truth rows, predicted columns, false then true.

Neutral-point absolute p95 is 4.667% MAC (1,806/1,806 finite predictions with defined truth, 0 undefined truth points). The Section 11 bar is 2% MAC.

| Truth trim slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (°) | Elevator p95 (°) | Elevator pairs |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8.80 | 273 | 260 | 0.746 | 2.255 | 260 |
| 2 | 20.38 | 537 | 533 | 0.520 | 2.433 | 533 |
| 3 | 32.00 | 165 | 97 | 3.687 | 4.082 | 97 |

The Section 11 p95 trim bars are 0.5° in α and 1° in elevator.

## Coverage by layout

Fresh coverage uses geometrically valid global Sobol proposals. Truth-flyable coverage uses Section 11 Tier 1 passes on the paired random holdout. The audit column uses the partition reserved before threshold selection. Truth Tier 1 unevaluated cases are excluded from the flyable denominator.

| Layout | Trained | Fit trusted / all | Audit trusted / all | Fresh trusted / all | Fit trusted / truth-flyable | Audit trusted / truth-flyable | Audit truth Tier 1 known |
|---|---:|---:|---:|---:|---:|---:|---:|
| conventional | 13,169 | 344/1,109 (31.02%) | 179/555 (32.25%) | 62/2,720 (2.28%) | 1/5 (20.00%) | 0/0 (—) | 17 |
| twin-fin | 4,768 | 196/391 (50.13%) | 101/195 (51.79%) | 18/767 (2.35%) | 0/2 (0.00%) | 0/1 (0.00%) | 4 |
| tandem | 7,001 | 36/606 (5.94%) | 21/303 (6.93%) | 71/1,525 (4.66%) | 0/2 (0.00%) | 0/0 (—) | 10 |
| v-tail | 18,456 | 256/1,573 (16.27%) | 116/786 (14.76%) | 208/5,221 (3.98%) | 1/5 (20.00%) | 0/2 (0.00%) | 29 |
| canard | 9,466 | 46/813 (5.66%) | 29/407 (7.13%) | 15/2,292 (0.65%) | 0/1 (0.00%) | 0/0 (—) | 14 |
| tailless | 19,101 | 302/1,615 (18.70%) | 156/808 (19.31%) | 212/3,859 (5.49%) | 0/1 (0.00%) | 0/0 (—) | 202 |
| All | 71,961 | 1,180/6,107 (19.32%) | 602/3,054 (19.71%) | 586/16,384 (3.58%) | 2/16 (12.50%) | 0/3 (0.00%) | 276 |

| Independent audit layout | Trusted designs | Worst applicable sign | Matched / sign points | Tier 1 matches / pairs | Tier 1 agreement |
|---|---:|---|---:|---:|---:|
| conventional | 179 | second_sym/Cm (99.44%) | 528 / 531 | 0 / 0 | — |
| twin-fin | 101 | Cn_beta (99.01%) | 300 / 303 | 0 / 0 | — |
| tandem | 21 | Cm_alpha (100.00%) | 63 / 63 | 2 / 2 | 100.00% |
| v-tail | 116 | vertical/Cn (94.12%) | 48 / 51 | 0 / 0 | — |
| canard | 29 | Cn_beta (97.70%) | 85 / 87 | 0 / 0 | — |
| tailless | 156 | Cn_beta (95.73%) | 448 / 468 | 33 / 33 | 100.00% |

Fresh count 16,384, Sobol seed 20261206, payload 0 kg at station 0 m. Calibration and fresh inference took 170.9 s.

