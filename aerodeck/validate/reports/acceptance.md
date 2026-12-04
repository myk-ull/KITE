# Aero-deck acceptance

Base commit `815b6e3a8140b2cc596edbf5c11df270a22617f3`

Python source SHA-256 `abc9b480bfe52d1ff3776d17112962beac8f6ce5ee627ec0af97ce271a1d0ae3`

`/Users/michaelshen/Desktop/cfsim/.venv/bin/python -m aerodeck.validate.acceptance --data aerodeck/validate/.work/data/real-64 --checkpoint aerodeck/validate/.work/data/mac-real.pt --device cpu --batch-size 16 --closed-loop-designs 8`

Scores compare the ensemble with the generator or the supplied synthetic corpus. See the M0 anchor report for generator-to-publication error.
Channel NRMSE uses the corresponding truth RMS. The α grid's dense segment defines attached flow.
Tables only = False. Synthetic runtime = False. Limit = None. Corpus contains 64 finite unique designs.

## test_random

7 of 7 held-out designs.

Mean NRMSE over nonzero channels = 0.954174.

| Table | Alpha region | Channel | NRMSE |
|---|---|---|---:|
| static | attached | CL | 0.50626 |
| static | attached | CD | 3.05852 |
| static | attached | CY | 0.927103 |
| static | attached | Cl | 0.814401 |
| static | attached | Cm | 0.597157 |
| static | attached | Cn | 1.10756 |
| static | post-stall | CL | 0.484057 |
| static | post-stall | CD | 0.492645 |
| static | post-stall | CY | 0.719198 |
| static | post-stall | Cl | 0.899764 |
| static | post-stall | Cm | 0.526096 |
| static | post-stall | Cn | 1.09977 |
| rates | attached | CLq | 0.668882 |
| rates | attached | CDq | 1.19113 |
| rates | attached | Cmq | 1.02324 |
| rates | attached | CYp | 0.828636 |
| rates | attached | Clp | 0.62223 |
| rates | attached | Cnp | 1.00683 |
| rates | attached | CYr | 1.56743 |
| rates | attached | Clr | 1.13192 |
| rates | attached | Cnr | 1.09153 |
| rates | post-stall | CLq | 1.03031 |
| rates | post-stall | CDq | 0.652983 |
| rates | post-stall | Cmq | 1.03598 |
| rates | post-stall | CYp | 0.905168 |
| rates | post-stall | Clp | 0.581473 |
| rates | post-stall | Cnp | 0.958815 |
| rates | post-stall | CYr | 0.957778 |
| rates | post-stall | Clr | 0.935043 |
| rates | post-stall | Cnr | 0.931858 |
| controls | attached | main_outboard_sym/CL | 0.647151 |
| controls | attached | main_outboard_sym/CD | 0.708503 |
| controls | attached | main_outboard_sym/CY | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cm | 0.744831 |
| controls | attached | main_outboard_sym/Cn | 0 (zero scale) |
| controls | attached | main_outboard_antisym/CL | 1 |
| controls | attached | main_outboard_antisym/CD | 1 |
| controls | attached | main_outboard_antisym/CY | 0.838761 |
| controls | attached | main_outboard_antisym/Cl | 0.536719 |
| controls | attached | main_outboard_antisym/Cm | 1 |
| controls | attached | main_outboard_antisym/Cn | 0.811829 |
| controls | attached | second_sym/CL | 1.04129 |
| controls | attached | second_sym/CD | 1.41036 |
| controls | attached | second_sym/CY | 0 (zero scale) |
| controls | attached | second_sym/Cl | 0 (zero scale) |
| controls | attached | second_sym/Cm | 1.29332 |
| controls | attached | second_sym/Cn | 0 (zero scale) |
| controls | attached | second_antisym/CL | 1 |
| controls | attached | second_antisym/CD | 1 |
| controls | attached | second_antisym/CY | 0.907292 |
| controls | attached | second_antisym/Cl | 0.859717 |
| controls | attached | second_antisym/Cm | 1 |
| controls | attached | second_antisym/Cn | 0.893987 |
| controls | attached | vertical/CL | 1 |
| controls | attached | vertical/CD | 1 |
| controls | attached | vertical/CY | 0.593472 |
| controls | attached | vertical/Cl | 0.586002 |
| controls | attached | vertical/Cm | 1 |
| controls | attached | vertical/Cn | 0.611617 |
| controls | attached | main_inboard_sym/CL | 0.611377 |
| controls | attached | main_inboard_sym/CD | 0.687468 |
| controls | attached | main_inboard_sym/CY | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cm | 0.776163 |
| controls | attached | main_inboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/CL | 1.11074 |
| controls | post-stall | main_outboard_sym/CD | 0.682111 |
| controls | post-stall | main_outboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cm | 0.847711 |
| controls | post-stall | main_outboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_antisym/CL | 1 |
| controls | post-stall | main_outboard_antisym/CD | 1 |
| controls | post-stall | main_outboard_antisym/CY | 1.01506 |
| controls | post-stall | main_outboard_antisym/Cl | 0.780685 |
| controls | post-stall | main_outboard_antisym/Cm | 1 |
| controls | post-stall | main_outboard_antisym/Cn | 0.689176 |
| controls | post-stall | second_sym/CL | 2.09323 |
| controls | post-stall | second_sym/CD | 1.56314 |
| controls | post-stall | second_sym/CY | 0 (zero scale) |
| controls | post-stall | second_sym/Cl | 0 (zero scale) |
| controls | post-stall | second_sym/Cm | 2.40904 |
| controls | post-stall | second_sym/Cn | 0 (zero scale) |
| controls | post-stall | second_antisym/CL | 1 |
| controls | post-stall | second_antisym/CD | 1 |
| controls | post-stall | second_antisym/CY | 1.56464 |
| controls | post-stall | second_antisym/Cl | 1.19455 |
| controls | post-stall | second_antisym/Cm | 1 |
| controls | post-stall | second_antisym/Cn | 1.25994 |
| controls | post-stall | vertical/CL | 1 |
| controls | post-stall | vertical/CD | 1 |
| controls | post-stall | vertical/CY | 0.610546 |
| controls | post-stall | vertical/Cl | 0.627547 |
| controls | post-stall | vertical/Cm | 1 |
| controls | post-stall | vertical/Cn | 0.607627 |
| controls | post-stall | main_inboard_sym/CL | 0.756204 |
| controls | post-stall | main_inboard_sym/CD | 0.673064 |
| controls | post-stall | main_inboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cm | 0.751954 |
| controls | post-stall | main_inboard_sym/Cn | 0 (zero scale) |

| Derived sign | Agreement | Matched / total | O5 |
|---|---:|---:|---|
| Cm_alpha | 100.000% | 21 / 21 | pass |
| Cn_beta | 57.143% | 12 / 21 | fail |
| Cl_beta | 71.429% | 15 / 21 | fail |
| main_outboard_sym/CL | 100.000% | 15 / 15 | pass |
| main_outboard_sym/CD | 53.333% | 8 / 15 | fail |
| main_outboard_sym/Cm | 80.000% | 12 / 15 | fail |
| main_outboard_antisym/CY | 71.429% | 15 / 21 | fail |
| main_outboard_antisym/Cl | 100.000% | 21 / 21 | pass |
| main_outboard_antisym/Cn | 47.619% | 10 / 21 | fail |
| second_sym/CL | 100.000% | 12 / 12 | pass |
| second_sym/CD | 50.000% | 6 / 12 | fail |
| second_sym/Cm | 100.000% | 12 / 12 | pass |
| second_antisym/CY | 66.667% | 6 / 9 | fail |
| second_antisym/Cl | 100.000% | 9 / 9 | pass |
| second_antisym/Cn | 66.667% | 6 / 9 | fail |
| vertical/CY | 100.000% | 12 / 12 | pass |
| vertical/Cl | 100.000% | 12 / 12 | pass |
| vertical/Cn | 100.000% | 12 / 12 | pass |
| main_inboard_sym/CL | 100.000% | 12 / 12 | pass |
| main_inboard_sym/CD | 66.667% | 8 / 12 | fail |
| main_inboard_sym/Cm | 100.000% | 12 / 12 | pass |

Neutral-point absolute p95 is 91.993% MAC (21/21 defined), O5 fail.

OOD fraction 57.143%. Median normalized spread 0.1673, median geometry distance 1.909.

| Truth speed slot | Median speed (m/s) | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |
|---|---:|---:|---:|---:|---|
| 1 | 8.23 | 0/7 | undefined | undefined (0) | unevaluated / unevaluated |
| 2 | 20 | 0/7 | undefined | undefined (0) | unevaluated / unevaluated |
| 3 | 32 | 0/7 | undefined | undefined (0) | unevaluated / unevaluated |

Tier-1 agreement undefined over 0 evaluated pairs, 7 unevaluated, O5 unevaluated.
Confusion matrix (truth rows, prediction columns, false then true) `[[0, 0], [0, 0]]`.

Thirty-second same-LQR comparison

- tested = 4
- eligible = 4
- finite = 3
- true outside = 0
- pred outside = 3
- final position p95 m = 642.617
- peak position p95 m = 642.617
- final velocity p95 ms = 15.4945
- peak attitude p95 deg = 179.952

## test_canard

8 of 8 held-out designs.

Mean NRMSE over nonzero channels = 0.940564.

| Table | Alpha region | Channel | NRMSE |
|---|---|---|---:|
| static | attached | CL | 0.58789 |
| static | attached | CD | 1.42788 |
| static | attached | CY | 0.91843 |
| static | attached | Cl | 0.898235 |
| static | attached | Cm | 1.11916 |
| static | attached | Cn | 1.06399 |
| static | post-stall | CL | 0.603193 |
| static | post-stall | CD | 0.616268 |
| static | post-stall | CY | 0.929797 |
| static | post-stall | Cl | 0.925685 |
| static | post-stall | Cm | 1.11009 |
| static | post-stall | Cn | 1.07587 |
| rates | attached | CLq | 1.07639 |
| rates | attached | CDq | 1.0501 |
| rates | attached | Cmq | 0.97115 |
| rates | attached | CYp | 0.896064 |
| rates | attached | Clp | 0.656707 |
| rates | attached | Cnp | 1.05342 |
| rates | attached | CYr | 1.13944 |
| rates | attached | Clr | 1.25584 |
| rates | attached | Cnr | 0.936448 |
| rates | post-stall | CLq | 1.12493 |
| rates | post-stall | CDq | 1.07838 |
| rates | post-stall | Cmq | 0.952704 |
| rates | post-stall | CYp | 0.948051 |
| rates | post-stall | Clp | 0.708144 |
| rates | post-stall | Cnp | 1.12007 |
| rates | post-stall | CYr | 0.956618 |
| rates | post-stall | Clr | 1.28919 |
| rates | post-stall | Cnr | 0.95838 |
| controls | attached | main_outboard_sym/CL | 0.663248 |
| controls | attached | main_outboard_sym/CD | 0.748188 |
| controls | attached | main_outboard_sym/CY | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cm | 0.90108 |
| controls | attached | main_outboard_sym/Cn | 0 (zero scale) |
| controls | attached | main_outboard_antisym/CL | 1 |
| controls | attached | main_outboard_antisym/CD | 1 |
| controls | attached | main_outboard_antisym/CY | 0.781465 |
| controls | attached | main_outboard_antisym/Cl | 0.586449 |
| controls | attached | main_outboard_antisym/Cm | 1 |
| controls | attached | main_outboard_antisym/Cn | 0.765529 |
| controls | attached | second_sym/CL | 0.711427 |
| controls | attached | second_sym/CD | 0.784571 |
| controls | attached | second_sym/CY | 0 (zero scale) |
| controls | attached | second_sym/Cl | 0 (zero scale) |
| controls | attached | second_sym/Cm | 1.15592 |
| controls | attached | second_sym/Cn | 0 (zero scale) |
| controls | attached | second_antisym/CL | 1 |
| controls | attached | second_antisym/CD | 1 |
| controls | attached | second_antisym/CY | 0.47853 |
| controls | attached | second_antisym/Cl | 1.32972 |
| controls | attached | second_antisym/Cm | 1 |
| controls | attached | second_antisym/Cn | 1.95807 |
| controls | attached | vertical/CL | 1 |
| controls | attached | vertical/CD | 1 |
| controls | attached | vertical/CY | 0.712427 |
| controls | attached | vertical/Cl | 0.696285 |
| controls | attached | vertical/Cm | 1 |
| controls | attached | vertical/Cn | 0.662807 |
| controls | attached | main_inboard_sym/CL | 0.62913 |
| controls | attached | main_inboard_sym/CD | 0.701327 |
| controls | attached | main_inboard_sym/CY | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cm | 0.850365 |
| controls | attached | main_inboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/CL | 0.919065 |
| controls | post-stall | main_outboard_sym/CD | 0.776798 |
| controls | post-stall | main_outboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cm | 0.919149 |
| controls | post-stall | main_outboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_antisym/CL | 1 |
| controls | post-stall | main_outboard_antisym/CD | 1 |
| controls | post-stall | main_outboard_antisym/CY | 1.08204 |
| controls | post-stall | main_outboard_antisym/Cl | 0.903066 |
| controls | post-stall | main_outboard_antisym/Cm | 1 |
| controls | post-stall | main_outboard_antisym/Cn | 0.725873 |
| controls | post-stall | second_sym/CL | 0.876567 |
| controls | post-stall | second_sym/CD | 0.871425 |
| controls | post-stall | second_sym/CY | 0 (zero scale) |
| controls | post-stall | second_sym/Cl | 0 (zero scale) |
| controls | post-stall | second_sym/Cm | 1.11481 |
| controls | post-stall | second_sym/Cn | 0 (zero scale) |
| controls | post-stall | second_antisym/CL | 1 |
| controls | post-stall | second_antisym/CD | 1 |
| controls | post-stall | second_antisym/CY | 0.767204 |
| controls | post-stall | second_antisym/Cl | 1.24121 |
| controls | post-stall | second_antisym/Cm | 1 |
| controls | post-stall | second_antisym/Cn | 1.79222 |
| controls | post-stall | vertical/CL | 1 |
| controls | post-stall | vertical/CD | 1 |
| controls | post-stall | vertical/CY | 0.721841 |
| controls | post-stall | vertical/Cl | 0.720002 |
| controls | post-stall | vertical/Cm | 1 |
| controls | post-stall | vertical/Cn | 0.659874 |
| controls | post-stall | main_inboard_sym/CL | 0.82811 |
| controls | post-stall | main_inboard_sym/CD | 0.685871 |
| controls | post-stall | main_inboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cm | 0.837146 |
| controls | post-stall | main_inboard_sym/Cn | 0 (zero scale) |

| Derived sign | Agreement | Matched / total | O5 |
|---|---:|---:|---|
| Cm_alpha | 33.333% | 8 / 24 | fail |
| Cn_beta | 41.667% | 10 / 24 | fail |
| Cl_beta | 87.500% | 21 / 24 | fail |
| main_outboard_sym/CL | 100.000% | 12 / 12 | pass |
| main_outboard_sym/CD | 58.333% | 7 / 12 | fail |
| main_outboard_sym/Cm | 100.000% | 12 / 12 | pass |
| main_outboard_antisym/CY | 83.333% | 15 / 18 | fail |
| main_outboard_antisym/Cl | 100.000% | 18 / 18 | pass |
| main_outboard_antisym/Cn | 27.778% | 5 / 18 | fail |
| second_sym/CL | 100.000% | 24 / 24 | pass |
| second_sym/CD | 37.500% | 9 / 24 | fail |
| second_sym/Cm | 4.167% | 1 / 24 | fail |
| second_antisym/CY | 100.000% | 3 / 3 | pass |
| second_antisym/Cl | 100.000% | 3 / 3 | pass |
| second_antisym/Cn | 0.000% | 0 / 3 | fail |
| vertical/CY | 100.000% | 9 / 9 | pass |
| vertical/Cl | 100.000% | 9 / 9 | pass |
| vertical/Cn | 100.000% | 9 / 9 | pass |
| main_inboard_sym/CL | 100.000% | 21 / 21 | pass |
| main_inboard_sym/CD | 61.905% | 13 / 21 | fail |
| main_inboard_sym/Cm | 100.000% | 21 / 21 | pass |

Neutral-point absolute p95 is 229.013% MAC (24/24 defined), O5 fail.

OOD fraction 62.500%. Median normalized spread 0.1673, median geometry distance 2.094.

| Truth speed slot | Median speed (m/s) | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |
|---|---:|---:|---:|---:|---|
| 1 | 8 | 0/8 | undefined | undefined (0) | unevaluated / unevaluated |
| 2 | 20 | 0/8 | undefined | undefined (0) | unevaluated / unevaluated |
| 3 | 32 | 0/8 | undefined | undefined (0) | unevaluated / unevaluated |

Tier-1 agreement undefined over 0 evaluated pairs, 8 unevaluated, O5 unevaluated.
Confusion matrix (truth rows, prediction columns, false then true) `[[0, 0], [0, 0]]`.

Thirty-second same-LQR comparison

- tested = 3
- eligible = 3
- finite = 3
- true outside = 0
- pred outside = 0
- final position p95 m = 704.801
- peak position p95 m = 704.801
- final velocity p95 ms = 9.05883
- peak attitude p95 deg = 179.93

## test_corner

3 of 3 held-out designs.

Mean NRMSE over nonzero channels = 1.73529.

| Table | Alpha region | Channel | NRMSE |
|---|---|---|---:|
| static | attached | CL | 0.71806 |
| static | attached | CD | 2.05233 |
| static | attached | CY | 0.84219 |
| static | attached | Cl | 1.25558 |
| static | attached | Cm | 1.25675 |
| static | attached | Cn | 1.7153 |
| static | post-stall | CL | 0.506645 |
| static | post-stall | CD | 0.486398 |
| static | post-stall | CY | 0.703252 |
| static | post-stall | Cl | 1.28618 |
| static | post-stall | Cm | 1.14917 |
| static | post-stall | Cn | 1.53825 |
| rates | attached | CLq | 0.915717 |
| rates | attached | CDq | 0.934855 |
| rates | attached | Cmq | 0.922804 |
| rates | attached | CYp | 1.38941 |
| rates | attached | Clp | 0.849741 |
| rates | attached | Cnp | 1.41162 |
| rates | attached | CYr | 2.45337 |
| rates | attached | Clr | 2.13723 |
| rates | attached | Cnr | 1.74652 |
| rates | post-stall | CLq | 0.85919 |
| rates | post-stall | CDq | 0.882113 |
| rates | post-stall | Cmq | 0.877558 |
| rates | post-stall | CYp | 1.41143 |
| rates | post-stall | Clp | 0.618063 |
| rates | post-stall | Cnp | 1.67376 |
| rates | post-stall | CYr | 0.919042 |
| rates | post-stall | Clr | 3.51026 |
| rates | post-stall | Cnr | 0.943308 |
| controls | attached | main_outboard_sym/CL | 0.820458 |
| controls | attached | main_outboard_sym/CD | 0.848417 |
| controls | attached | main_outboard_sym/CY | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cm | 0.973869 |
| controls | attached | main_outboard_sym/Cn | 0 (zero scale) |
| controls | attached | main_outboard_antisym/CL | 1 |
| controls | attached | main_outboard_antisym/CD | 1 |
| controls | attached | main_outboard_antisym/CY | 0.997019 |
| controls | attached | main_outboard_antisym/Cl | 0.608292 |
| controls | attached | main_outboard_antisym/Cm | 1 |
| controls | attached | main_outboard_antisym/Cn | 0.996094 |
| controls | attached | second_sym/CL | 9.37926 |
| controls | attached | second_sym/CD | 10.8992 |
| controls | attached | second_sym/CY | 0 (zero scale) |
| controls | attached | second_sym/Cl | 0 (zero scale) |
| controls | attached | second_sym/Cm | 6.40649 |
| controls | attached | second_sym/Cn | 0 (zero scale) |
| controls | attached | second_antisym/CL | 1 |
| controls | attached | second_antisym/CD | 1 |
| controls | attached | second_antisym/CY | 0.768286 |
| controls | attached | second_antisym/Cl | 1.71795 |
| controls | attached | second_antisym/Cm | 1 |
| controls | attached | second_antisym/Cn | 1.29552 |
| controls | attached | vertical/CL | 1 |
| controls | attached | vertical/CD | 1 |
| controls | attached | vertical/CY | 0.521492 |
| controls | attached | vertical/Cl | 1.95502 |
| controls | attached | vertical/Cm | 1 |
| controls | attached | vertical/Cn | 0.525052 |
| controls | attached | main_inboard_sym/CL | 0.690981 |
| controls | attached | main_inboard_sym/CD | 0.852302 |
| controls | attached | main_inboard_sym/CY | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cm | 0.953932 |
| controls | attached | main_inboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/CL | 0.962156 |
| controls | post-stall | main_outboard_sym/CD | 0.909094 |
| controls | post-stall | main_outboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cm | 0.993403 |
| controls | post-stall | main_outboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_antisym/CL | 1 |
| controls | post-stall | main_outboard_antisym/CD | 1 |
| controls | post-stall | main_outboard_antisym/CY | 1.00316 |
| controls | post-stall | main_outboard_antisym/Cl | 0.946184 |
| controls | post-stall | main_outboard_antisym/Cm | 1 |
| controls | post-stall | main_outboard_antisym/Cn | 1.16351 |
| controls | post-stall | second_sym/CL | 9.8412 |
| controls | post-stall | second_sym/CD | 9.95577 |
| controls | post-stall | second_sym/CY | 0 (zero scale) |
| controls | post-stall | second_sym/Cl | 0 (zero scale) |
| controls | post-stall | second_sym/Cm | 8.56148 |
| controls | post-stall | second_sym/Cn | 0 (zero scale) |
| controls | post-stall | second_antisym/CL | 1 |
| controls | post-stall | second_antisym/CD | 1 |
| controls | post-stall | second_antisym/CY | 1.90677 |
| controls | post-stall | second_antisym/Cl | 3.18396 |
| controls | post-stall | second_antisym/Cm | 1 |
| controls | post-stall | second_antisym/Cn | 2.49035 |
| controls | post-stall | vertical/CL | 1 |
| controls | post-stall | vertical/CD | 1 |
| controls | post-stall | vertical/CY | 0.524719 |
| controls | post-stall | vertical/Cl | 2.3796 |
| controls | post-stall | vertical/Cm | 1 |
| controls | post-stall | vertical/Cn | 0.498884 |
| controls | post-stall | main_inboard_sym/CL | 1.41265 |
| controls | post-stall | main_inboard_sym/CD | 0.915551 |
| controls | post-stall | main_inboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cm | 0.940452 |
| controls | post-stall | main_inboard_sym/Cn | 0 (zero scale) |

| Derived sign | Agreement | Matched / total | O5 |
|---|---:|---:|---|
| Cm_alpha | 44.444% | 4 / 9 | fail |
| Cn_beta | 0.000% | 0 / 9 | fail |
| Cl_beta | 66.667% | 6 / 9 | fail |
| main_outboard_sym/CL | 100.000% | 9 / 9 | pass |
| main_outboard_sym/CD | 33.333% | 3 / 9 | fail |
| main_outboard_sym/Cm | 66.667% | 6 / 9 | fail |
| main_outboard_antisym/CY | 66.667% | 6 / 9 | fail |
| main_outboard_antisym/Cl | 100.000% | 9 / 9 | pass |
| main_outboard_antisym/Cn | 44.444% | 4 / 9 | fail |
| second_sym/CL | 100.000% | 3 / 3 | pass |
| second_sym/CD | 66.667% | 2 / 3 | fail |
| second_sym/Cm | 100.000% | 3 / 3 | pass |
| second_antisym/CY | 100.000% | 3 / 3 | pass |
| second_antisym/Cl | 100.000% | 3 / 3 | pass |
| second_antisym/Cn | 100.000% | 3 / 3 | pass |
| vertical/CY | 100.000% | 3 / 3 | pass |
| vertical/Cl | 100.000% | 3 / 3 | pass |
| vertical/Cn | 100.000% | 3 / 3 | pass |
| main_inboard_sym/CL | 100.000% | 6 / 6 | pass |
| main_inboard_sym/CD | 50.000% | 3 / 6 | fail |
| main_inboard_sym/Cm | 100.000% | 6 / 6 | pass |

Neutral-point absolute p95 is 390.786% MAC (9/9 defined), O5 fail.

OOD fraction 100.000%. Median normalized spread 0.1721, median geometry distance 2.209.

| Truth speed slot | Median speed (m/s) | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |
|---|---:|---:|---:|---:|---|
| 1 | 8 | 0/3 | undefined | undefined (0) | unevaluated / unevaluated |
| 2 | 20 | 0/3 | undefined | undefined (0) | unevaluated / unevaluated |
| 3 | 32 | 0/3 | undefined | undefined (0) | unevaluated / unevaluated |

Tier-1 agreement undefined over 0 evaluated pairs, 3 unevaluated, O5 unevaluated.
Confusion matrix (truth rows, prediction columns, false then true) `[[0, 0], [0, 0]]`.

Thirty-second same-LQR comparison

- tested = 0
- eligible = 0


## Canary scope

The real corpus used the M1 writer with 64 designs and seed 391. Of those,
7 passed all M1 sanity checks. All 64 tables were finite. The two-member
canary used 43 training and 3 validation designs, width 64, 14 epochs and
batch size 16. The bulk dataset and five-member real-data O5 gate are pending.

## RTX 3090 synthetic training and field ablation

The synthetic corpus used 4,096 designs and seed 78. The train and validation
sets contained 2,512 and 316 designs. Both runs used 12 epochs, batch size 512,
width 192 and the same frozen split. Times are from the checkpoints and
include scale estimation, training and calibration after host loading.

| Model | Members | Seconds | Random mean NRMSE | Canard mean NRMSE | Corner mean NRMSE |
|---|---:|---:|---:|---:|---:|
| Fixed grid | 5 | 23.33 | 0.1921 | 0.1894 | 0.1920 |
| Neural field | 1 | 7.76 | 0.3692 | 0.3646 | 0.3686 |

The random, canard and corner test sets used 316, 587 and 365 designs. The
fixed grid remains the default. The field result establishes execution and
arbitrary-coordinate support on the synthetic fixture.

```sh
AERODECK_PY=~/aerodeck-venv/bin/python
AERODECK_DATA=aerodeck/validate/.work/data/synthetic-4096
"$AERODECK_PY" -m aerodeck.validate.synthetic --output "$AERODECK_DATA" --designs 4096 --seed 78
"$AERODECK_PY" -m aerodeck.surrogate.train --data "$AERODECK_DATA" --device cuda \
  --epochs 12 --batch-size 512 --output aerodeck/validate/.work/data/gpu-grid.pt
"$AERODECK_PY" -m aerodeck.surrogate.train --data "$AERODECK_DATA" --device cuda \
  --kind field --epochs 12 --batch-size 512 --output aerodeck/validate/.work/data/gpu-field.pt
```
