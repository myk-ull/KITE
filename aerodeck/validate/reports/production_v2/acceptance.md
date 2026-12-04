# Aero-deck acceptance

Base commit `unavailable in this checkout`

Python source SHA-256 `a1661af6ca7b7811a1292f67c3e6b9d9d5afb1ca48941702f8bd7d9c806eebcb`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.acceptance --data data/bulk1 --checkpoint data/bulk1/production-drag.pt --device cuda --closed-loop-designs 0 --output /home/aether/aerodeck-prod-reports-v2/acceptance.md`

Scores compare the ensemble with the generator or the supplied synthetic corpus. See the M0 anchor report for generator-to-publication error.
Channel NRMSE uses the raw truth RMS, including any generator residual outside the imposed symmetry. The α grid's dense segment defines attached flow.
Control signs use the centered slope for symmetric and odd responses and the centered second difference for even responses. The vertical channel assumes a centered rudder or a mirror-symmetric twin-fin pair at β = 0.
Tables only = False. Synthetic runtime = False. Limit = None. Corpus contains 90112 finite unique designs.

## test_random

7349 of 7349 held-out designs.

Mean NRMSE over nonzero channels = 0.261882.

| Table | Alpha region | Channel | NRMSE |
|---|---|---|---:|
| static | attached | CL | 0.0859628 |
| static | attached | CD | 0.0663044 |
| static | attached | CY | 0.112406 |
| static | attached | Cl | 0.111297 |
| static | attached | Cm | 0.145221 |
| static | attached | Cn | 0.120145 |
| static | post-stall | CL | 0.0553742 |
| static | post-stall | CD | 0.0261402 |
| static | post-stall | CY | 0.146354 |
| static | post-stall | Cl | 0.209373 |
| static | post-stall | Cm | 0.0945332 |
| static | post-stall | Cn | 0.208412 |
| rates | attached | CLq | 0.257013 |
| rates | attached | CDq | 0.413236 |
| rates | attached | Cmq | 0.290147 |
| rates | attached | CYp | 0.210177 |
| rates | attached | Clp | 0.209965 |
| rates | attached | Cnp | 0.23665 |
| rates | attached | CYr | 0.21084 |
| rates | attached | Clr | 0.204493 |
| rates | attached | Cnr | 0.231565 |
| rates | post-stall | CLq | 0.392426 |
| rates | post-stall | CDq | 0.30136 |
| rates | post-stall | Cmq | 0.288303 |
| rates | post-stall | CYp | 0.488246 |
| rates | post-stall | Clp | 0.43117 |
| rates | post-stall | Cnp | 0.513891 |
| rates | post-stall | CYr | 0.713745 |
| rates | post-stall | Clr | 0.968498 |
| rates | post-stall | Cnr | 0.568452 |
| controls | attached | main_outboard_sym/CL | 0.18955 |
| controls | attached | main_outboard_sym/CD | 0.15129 |
| controls | attached | main_outboard_sym/CY | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cm | 0.248277 |
| controls | attached | main_outboard_sym/Cn | 0 (zero scale) |
| controls | attached | main_outboard_antisym/CL | 0.220531 |
| controls | attached | main_outboard_antisym/CD | 0.142893 |
| controls | attached | main_outboard_antisym/CY | 0.180209 |
| controls | attached | main_outboard_antisym/Cl | 0.113533 |
| controls | attached | main_outboard_antisym/Cm | 0.324651 |
| controls | attached | main_outboard_antisym/Cn | 0.221846 |
| controls | attached | second_sym/CL | 0.194868 |
| controls | attached | second_sym/CD | 0.174243 |
| controls | attached | second_sym/CY | 0 (zero scale) |
| controls | attached | second_sym/Cl | 0 (zero scale) |
| controls | attached | second_sym/Cm | 0.246982 |
| controls | attached | second_sym/Cn | 0 (zero scale) |
| controls | attached | second_antisym/CL | 0.270385 |
| controls | attached | second_antisym/CD | 0.156484 |
| controls | attached | second_antisym/CY | 0.180492 |
| controls | attached | second_antisym/Cl | 0.214613 |
| controls | attached | second_antisym/Cm | 0.274202 |
| controls | attached | second_antisym/Cn | 0.205243 |
| controls | attached | vertical/CL | 0.390715 |
| controls | attached | vertical/CD | 0.139597 |
| controls | attached | vertical/CY | 0.140526 |
| controls | attached | vertical/Cl | 0.196963 |
| controls | attached | vertical/Cm | 0.328429 |
| controls | attached | vertical/Cn | 0.167011 |
| controls | attached | main_inboard_sym/CL | 0.161823 |
| controls | attached | main_inboard_sym/CD | 0.117295 |
| controls | attached | main_inboard_sym/CY | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cm | 0.262611 |
| controls | attached | main_inboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/CL | 0.327992 |
| controls | post-stall | main_outboard_sym/CD | 0.224758 |
| controls | post-stall | main_outboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cm | 0.342172 |
| controls | post-stall | main_outboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_antisym/CL | 0.401643 |
| controls | post-stall | main_outboard_antisym/CD | 0.255873 |
| controls | post-stall | main_outboard_antisym/CY | 0.335705 |
| controls | post-stall | main_outboard_antisym/Cl | 0.194089 |
| controls | post-stall | main_outboard_antisym/Cm | 0.551837 |
| controls | post-stall | main_outboard_antisym/Cn | 0.281439 |
| controls | post-stall | second_sym/CL | 0.331934 |
| controls | post-stall | second_sym/CD | 0.330982 |
| controls | post-stall | second_sym/CY | 0 (zero scale) |
| controls | post-stall | second_sym/Cl | 0 (zero scale) |
| controls | post-stall | second_sym/Cm | 0.3856 |
| controls | post-stall | second_sym/Cn | 0 (zero scale) |
| controls | post-stall | second_antisym/CL | 0.420227 |
| controls | post-stall | second_antisym/CD | 0.310981 |
| controls | post-stall | second_antisym/CY | 0.270164 |
| controls | post-stall | second_antisym/Cl | 0.286461 |
| controls | post-stall | second_antisym/Cm | 0.393425 |
| controls | post-stall | second_antisym/Cn | 0.281635 |
| controls | post-stall | vertical/CL | 0.405087 |
| controls | post-stall | vertical/CD | 0.143512 |
| controls | post-stall | vertical/CY | 0.153343 |
| controls | post-stall | vertical/Cl | 0.258826 |
| controls | post-stall | vertical/Cm | 0.219973 |
| controls | post-stall | vertical/Cn | 0.182543 |
| controls | post-stall | main_inboard_sym/CL | 0.284379 |
| controls | post-stall | main_inboard_sym/CD | 0.175902 |
| controls | post-stall | main_inboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cm | 0.320652 |
| controls | post-stall | main_inboard_sym/Cn | 0 (zero scale) |

| Derived sign | Agreement | Matched / total | O5 |
|---|---:|---:|---|
| Cm_alpha | 98.381% | 21690 / 22047 | fail |
| Cn_beta | 95.097% | 20966 / 22047 | fail |
| Cl_beta | 97.963% | 21598 / 22047 | fail |
| main_outboard_sym/CL power | 98.878% | 13918 / 14076 | fail |
| main_outboard_sym/CD power | 95.908% | 13500 / 14076 | fail |
| main_outboard_sym/Cm power | 96.164% | 13536 / 14076 | fail |
| main_outboard_antisym/CL curvature | 85.575% | 15840 / 18510 | fail |
| main_outboard_antisym/CD curvature | 91.340% | 16907 / 18510 | fail |
| main_outboard_antisym/CY power | 97.758% | 18095 / 18510 | fail |
| main_outboard_antisym/Cl power | 99.314% | 18383 / 18510 | pass |
| main_outboard_antisym/Cm curvature | 79.200% | 14660 / 18510 | fail |
| main_outboard_antisym/Cn power | 87.364% | 16171 / 18510 | fail |
| second_sym/CL power | 91.378% | 11541 / 12630 | fail |
| second_sym/CD power | 91.845% | 11600 / 12630 | fail |
| second_sym/Cm power | 89.002% | 11241 / 12630 | fail |
| second_antisym/CL curvature | 76.073% | 7586 / 9972 | fail |
| second_antisym/CD curvature | 84.376% | 8414 / 9972 | fail |
| second_antisym/CY power | 85.439% | 8520 / 9972 | fail |
| second_antisym/Cl power | 82.090% | 8186 / 9972 | fail |
| second_antisym/Cm curvature | 72.954% | 7275 / 9972 | fail |
| second_antisym/Cn power | 84.136% | 8390 / 9972 | fail |
| vertical/CL curvature | 29.703% | 3805 / 12810 | fail |
| vertical/CD curvature | 95.176% | 12192 / 12810 | fail |
| vertical/CY power | 99.641% | 12764 / 12810 | pass |
| vertical/Cl power | 97.377% | 12474 / 12810 | fail |
| vertical/Cm curvature | 86.846% | 11125 / 12810 | fail |
| vertical/Cn power | 95.683% | 12257 / 12810 | fail |
| main_inboard_sym/CL power | 99.918% | 15782 / 15795 | pass |
| main_inboard_sym/CD power | 96.923% | 15309 / 15795 | fail |
| main_inboard_sym/Cm power | 95.632% | 15105 / 15795 | fail |

Neutral-point absolute p95 is 25.714% MAC (22047/22047 finite predictions where truth is defined, 0 undefined truth points), O5 fail.

OOD fraction 9.457%. Median normalized spread 0.04729, median geometry distance 1.6.

| Truth speed slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |
|---|---:|---:|---:|---:|---:|---|
| 1 | 8.65 | 1365/7349 | 1231 | 1.11 | 3.28 (1231) | fail / fail |
| 2 | 20.3 | 2369/7349 | 2202 | 0.808 | 3.13 (2202) | fail / fail |
| 3 | 32 | 733/7349 | 351 | 3.4 | 6.53 (351) | fail / fail |

Tier-1 agreement 97.902% over 715 evaluated pairs, 6634 unevaluated, O5 pass.
Confusion matrix (truth rows, prediction columns, false then true) `[[696, 5], [10, 4]]`.

## test_canard

11897 of 11897 held-out designs.

Mean NRMSE over nonzero channels = 0.508925.

| Table | Alpha region | Channel | NRMSE |
|---|---|---|---:|
| static | attached | CL | 0.128665 |
| static | attached | CD | 0.160393 |
| static | attached | CY | 0.359884 |
| static | attached | Cl | 0.34671 |
| static | attached | Cm | 1.0036 |
| static | attached | Cn | 0.901431 |
| static | post-stall | CL | 0.0984123 |
| static | post-stall | CD | 0.0656371 |
| static | post-stall | CY | 0.301223 |
| static | post-stall | Cl | 0.391727 |
| static | post-stall | Cm | 0.833106 |
| static | post-stall | Cn | 0.940782 |
| rates | attached | CLq | 0.987153 |
| rates | attached | CDq | 1.03273 |
| rates | attached | Cmq | 0.935034 |
| rates | attached | CYp | 0.449252 |
| rates | attached | Clp | 0.470131 |
| rates | attached | Cnp | 0.880344 |
| rates | attached | CYr | 1.08813 |
| rates | attached | Clr | 1.00626 |
| rates | attached | Cnr | 1.17809 |
| rates | post-stall | CLq | 0.964688 |
| rates | post-stall | CDq | 1.00956 |
| rates | post-stall | Cmq | 0.946679 |
| rates | post-stall | CYp | 0.646766 |
| rates | post-stall | Clp | 0.616025 |
| rates | post-stall | Cnp | 1.07448 |
| rates | post-stall | CYr | 0.5676 |
| rates | post-stall | Clr | 0.982791 |
| rates | post-stall | Cnr | 1.06468 |
| controls | attached | main_outboard_sym/CL | 0.218961 |
| controls | attached | main_outboard_sym/CD | 0.173364 |
| controls | attached | main_outboard_sym/CY | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cm | 0.2857 |
| controls | attached | main_outboard_sym/Cn | 0 (zero scale) |
| controls | attached | main_outboard_antisym/CL | 0.251648 |
| controls | attached | main_outboard_antisym/CD | 0.175302 |
| controls | attached | main_outboard_antisym/CY | 0.203167 |
| controls | attached | main_outboard_antisym/Cl | 0.134562 |
| controls | attached | main_outboard_antisym/Cm | 0.359718 |
| controls | attached | main_outboard_antisym/Cn | 0.245022 |
| controls | attached | second_sym/CL | 0.323474 |
| controls | attached | second_sym/CD | 0.289801 |
| controls | attached | second_sym/CY | 0 (zero scale) |
| controls | attached | second_sym/Cl | 0 (zero scale) |
| controls | attached | second_sym/Cm | 0.868593 |
| controls | attached | second_sym/Cn | 0 (zero scale) |
| controls | attached | second_antisym/CL | 0.50777 |
| controls | attached | second_antisym/CD | 0.265641 |
| controls | attached | second_antisym/CY | 0.413385 |
| controls | attached | second_antisym/Cl | 0.411142 |
| controls | attached | second_antisym/Cm | 0.760708 |
| controls | attached | second_antisym/Cn | 1.06595 |
| controls | attached | vertical/CL | 0.40825 |
| controls | attached | vertical/CD | 0.157262 |
| controls | attached | vertical/CY | 0.140249 |
| controls | attached | vertical/Cl | 0.258608 |
| controls | attached | vertical/Cm | 0.454077 |
| controls | attached | vertical/Cn | 0.397409 |
| controls | attached | main_inboard_sym/CL | 0.167852 |
| controls | attached | main_inboard_sym/CD | 0.122527 |
| controls | attached | main_inboard_sym/CY | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cm | 0.276495 |
| controls | attached | main_inboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/CL | 0.350736 |
| controls | post-stall | main_outboard_sym/CD | 0.290459 |
| controls | post-stall | main_outboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cm | 0.375511 |
| controls | post-stall | main_outboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_antisym/CL | 0.424474 |
| controls | post-stall | main_outboard_antisym/CD | 0.312357 |
| controls | post-stall | main_outboard_antisym/CY | 0.368778 |
| controls | post-stall | main_outboard_antisym/Cl | 0.221264 |
| controls | post-stall | main_outboard_antisym/Cm | 0.588863 |
| controls | post-stall | main_outboard_antisym/Cn | 0.31981 |
| controls | post-stall | second_sym/CL | 0.514184 |
| controls | post-stall | second_sym/CD | 0.475844 |
| controls | post-stall | second_sym/CY | 0 (zero scale) |
| controls | post-stall | second_sym/Cl | 0 (zero scale) |
| controls | post-stall | second_sym/Cm | 0.952827 |
| controls | post-stall | second_sym/Cn | 0 (zero scale) |
| controls | post-stall | second_antisym/CL | 0.678662 |
| controls | post-stall | second_antisym/CD | 0.465842 |
| controls | post-stall | second_antisym/CY | 0.487069 |
| controls | post-stall | second_antisym/Cl | 0.501637 |
| controls | post-stall | second_antisym/Cm | 0.76575 |
| controls | post-stall | second_antisym/Cn | 1.15887 |
| controls | post-stall | vertical/CL | 0.416498 |
| controls | post-stall | vertical/CD | 0.16024 |
| controls | post-stall | vertical/CY | 0.162198 |
| controls | post-stall | vertical/Cl | 0.344584 |
| controls | post-stall | vertical/Cm | 0.45369 |
| controls | post-stall | vertical/Cn | 0.371429 |
| controls | post-stall | main_inboard_sym/CL | 0.282643 |
| controls | post-stall | main_inboard_sym/CD | 0.198712 |
| controls | post-stall | main_inboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cm | 0.338189 |
| controls | post-stall | main_inboard_sym/Cn | 0 (zero scale) |

| Derived sign | Agreement | Matched / total | O5 |
|---|---:|---:|---|
| Cm_alpha | 56.163% | 20045 / 35691 | fail |
| Cn_beta | 72.248% | 25786 / 35691 | fail |
| Cl_beta | 94.696% | 33798 / 35691 | fail |
| main_outboard_sym/CL power | 98.167% | 19864 / 20235 | fail |
| main_outboard_sym/CD power | 94.569% | 19136 / 20235 | fail |
| main_outboard_sym/Cm power | 94.297% | 19081 / 20235 | fail |
| main_outboard_antisym/CL curvature | 85.614% | 25150 / 29376 | fail |
| main_outboard_antisym/CD curvature | 85.175% | 25021 / 29376 | fail |
| main_outboard_antisym/CY power | 97.324% | 28590 / 29376 | fail |
| main_outboard_antisym/Cl power | 99.033% | 29092 / 29376 | pass |
| main_outboard_antisym/Cm curvature | 72.028% | 21159 / 29376 | fail |
| main_outboard_antisym/Cn power | 90.257% | 26514 / 29376 | fail |
| second_sym/CL power | 94.327% | 27633 / 29295 | fail |
| second_sym/CD power | 88.694% | 25983 / 29295 | fail |
| second_sym/Cm power | 88.309% | 25870 / 29295 | fail |
| second_antisym/CL curvature | 70.469% | 14308 / 20304 | fail |
| second_antisym/CD curvature | 87.544% | 17775 / 20304 | fail |
| second_antisym/CY power | 82.462% | 16743 / 20304 | fail |
| second_antisym/Cl power | 90.396% | 18354 / 20304 | fail |
| second_antisym/Cm curvature | 34.107% | 6925 / 20304 | fail |
| second_antisym/Cn power | 66.002% | 13401 / 20304 | fail |
| vertical/CL curvature | 22.654% | 3846 / 16977 | fail |
| vertical/CD curvature | 94.328% | 16014 / 16977 | fail |
| vertical/CY power | 99.370% | 16870 / 16977 | pass |
| vertical/Cl power | 97.449% | 16544 / 16977 | fail |
| vertical/Cm curvature | 87.147% | 14795 / 16977 | fail |
| vertical/Cn power | 81.015% | 13754 / 16977 | fail |
| main_inboard_sym/CL power | 99.911% | 29086 / 29112 | pass |
| main_inboard_sym/CD power | 96.335% | 28045 / 29112 | fail |
| main_inboard_sym/Cm power | 96.307% | 28037 / 29112 | fail |

Neutral-point absolute p95 is 230.871% MAC (35691/35691 finite predictions where truth is defined, 0 undefined truth points), O5 fail.

OOD fraction 27.856%. Median normalized spread 0.08532, median geometry distance 1.651.

| Truth speed slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |
|---|---:|---:|---:|---:|---:|---|
| 1 | 8.72 | 1896/11897 | 764 | 7.01 | 16.1 (764) | fail / fail |
| 2 | 20.3 | 3342/11897 | 1358 | 3.24 | 18.6 (1358) | fail / fail |
| 3 | 32 | 1048/11897 | 150 | 5.16 | 16.3 (150) | fail / fail |

Tier-1 agreement 97.768% over 448 evaluated pairs, 11449 unevaluated, O5 pass.
Confusion matrix (truth rows, prediction columns, false then true) `[[438, 2], [8, 0]]`.

## test_corner

5402 of 5402 held-out designs.

Mean NRMSE over nonzero channels = 0.291058.

| Table | Alpha region | Channel | NRMSE |
|---|---|---|---:|
| static | attached | CL | 0.0976997 |
| static | attached | CD | 0.0819252 |
| static | attached | CY | 0.116387 |
| static | attached | Cl | 0.127778 |
| static | attached | Cm | 0.144236 |
| static | attached | Cn | 0.125458 |
| static | post-stall | CL | 0.0634048 |
| static | post-stall | CD | 0.0344138 |
| static | post-stall | CY | 0.171382 |
| static | post-stall | Cl | 0.206106 |
| static | post-stall | Cm | 0.0940519 |
| static | post-stall | Cn | 0.214374 |
| rates | attached | CLq | 0.219513 |
| rates | attached | CDq | 0.381478 |
| rates | attached | Cmq | 0.240305 |
| rates | attached | CYp | 0.216797 |
| rates | attached | Clp | 0.255836 |
| rates | attached | Cnp | 0.269771 |
| rates | attached | CYr | 0.190274 |
| rates | attached | Clr | 0.230221 |
| rates | attached | Cnr | 0.238058 |
| rates | post-stall | CLq | 0.408878 |
| rates | post-stall | CDq | 0.252243 |
| rates | post-stall | Cmq | 0.314617 |
| rates | post-stall | CYp | 0.493611 |
| rates | post-stall | Clp | 0.450854 |
| rates | post-stall | Cnp | 0.566773 |
| rates | post-stall | CYr | 0.606772 |
| rates | post-stall | Clr | 0.961426 |
| rates | post-stall | Cnr | 0.590392 |
| controls | attached | main_outboard_sym/CL | 0.203141 |
| controls | attached | main_outboard_sym/CD | 0.165312 |
| controls | attached | main_outboard_sym/CY | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cm | 0.254635 |
| controls | attached | main_outboard_sym/Cn | 0 (zero scale) |
| controls | attached | main_outboard_antisym/CL | 0.268726 |
| controls | attached | main_outboard_antisym/CD | 0.160255 |
| controls | attached | main_outboard_antisym/CY | 0.190971 |
| controls | attached | main_outboard_antisym/Cl | 0.143914 |
| controls | attached | main_outboard_antisym/Cm | 0.306207 |
| controls | attached | main_outboard_antisym/Cn | 0.249669 |
| controls | attached | second_sym/CL | 0.22599 |
| controls | attached | second_sym/CD | 0.203633 |
| controls | attached | second_sym/CY | 0 (zero scale) |
| controls | attached | second_sym/Cl | 0 (zero scale) |
| controls | attached | second_sym/Cm | 0.28553 |
| controls | attached | second_sym/Cn | 0 (zero scale) |
| controls | attached | second_antisym/CL | 0.322085 |
| controls | attached | second_antisym/CD | 0.191 |
| controls | attached | second_antisym/CY | 0.187996 |
| controls | attached | second_antisym/Cl | 0.237572 |
| controls | attached | second_antisym/Cm | 0.33926 |
| controls | attached | second_antisym/Cn | 0.20608 |
| controls | attached | vertical/CL | 0.385838 |
| controls | attached | vertical/CD | 0.285701 |
| controls | attached | vertical/CY | 0.181277 |
| controls | attached | vertical/Cl | 0.218292 |
| controls | attached | vertical/Cm | 0.547885 |
| controls | attached | vertical/Cn | 0.216254 |
| controls | attached | main_inboard_sym/CL | 0.213873 |
| controls | attached | main_inboard_sym/CD | 0.161044 |
| controls | attached | main_inboard_sym/CY | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cm | 0.25356 |
| controls | attached | main_inboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/CL | 0.343333 |
| controls | post-stall | main_outboard_sym/CD | 0.310243 |
| controls | post-stall | main_outboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cm | 0.363579 |
| controls | post-stall | main_outboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_antisym/CL | 0.458961 |
| controls | post-stall | main_outboard_antisym/CD | 0.348112 |
| controls | post-stall | main_outboard_antisym/CY | 0.341804 |
| controls | post-stall | main_outboard_antisym/Cl | 0.219611 |
| controls | post-stall | main_outboard_antisym/Cm | 0.570426 |
| controls | post-stall | main_outboard_antisym/Cn | 0.351779 |
| controls | post-stall | second_sym/CL | 0.343446 |
| controls | post-stall | second_sym/CD | 0.371818 |
| controls | post-stall | second_sym/CY | 0 (zero scale) |
| controls | post-stall | second_sym/Cl | 0 (zero scale) |
| controls | post-stall | second_sym/Cm | 0.414068 |
| controls | post-stall | second_sym/Cn | 0 (zero scale) |
| controls | post-stall | second_antisym/CL | 0.455726 |
| controls | post-stall | second_antisym/CD | 0.346775 |
| controls | post-stall | second_antisym/CY | 0.27875 |
| controls | post-stall | second_antisym/Cl | 0.287928 |
| controls | post-stall | second_antisym/Cm | 0.457893 |
| controls | post-stall | second_antisym/Cn | 0.276919 |
| controls | post-stall | vertical/CL | 0.391658 |
| controls | post-stall | vertical/CD | 0.322825 |
| controls | post-stall | vertical/CY | 0.208761 |
| controls | post-stall | vertical/Cl | 0.314593 |
| controls | post-stall | vertical/Cm | 0.444969 |
| controls | post-stall | vertical/Cn | 0.250207 |
| controls | post-stall | main_inboard_sym/CL | 0.345087 |
| controls | post-stall | main_inboard_sym/CD | 0.305491 |
| controls | post-stall | main_inboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cm | 0.353373 |
| controls | post-stall | main_inboard_sym/Cn | 0 (zero scale) |

| Derived sign | Agreement | Matched / total | O5 |
|---|---:|---:|---|
| Cm_alpha | 98.352% | 15939 / 16206 | fail |
| Cn_beta | 94.533% | 15320 / 16206 | fail |
| Cl_beta | 97.550% | 15809 / 16206 | fail |
| main_outboard_sym/CL power | 98.180% | 12085 / 12309 | fail |
| main_outboard_sym/CD power | 95.337% | 11735 / 12309 | fail |
| main_outboard_sym/Cm power | 96.580% | 11888 / 12309 | fail |
| main_outboard_antisym/CL curvature | 82.964% | 10232 / 12333 | fail |
| main_outboard_antisym/CD curvature | 91.875% | 11331 / 12333 | fail |
| main_outboard_antisym/CY power | 96.011% | 11841 / 12333 | fail |
| main_outboard_antisym/Cl power | 98.881% | 12195 / 12333 | fail |
| main_outboard_antisym/Cm curvature | 76.162% | 9393 / 12333 | fail |
| main_outboard_antisym/Cn power | 91.105% | 11236 / 12333 | fail |
| second_sym/CL power | 86.159% | 7744 / 8988 | fail |
| second_sym/CD power | 85.926% | 7723 / 8988 | fail |
| second_sym/Cm power | 88.574% | 7961 / 8988 | fail |
| second_antisym/CL curvature | 73.033% | 6527 / 8937 | fail |
| second_antisym/CD curvature | 81.302% | 7266 / 8937 | fail |
| second_antisym/CY power | 81.012% | 7240 / 8937 | fail |
| second_antisym/Cl power | 72.642% | 6492 / 8937 | fail |
| second_antisym/Cm curvature | 73.447% | 6564 / 8937 | fail |
| second_antisym/Cn power | 78.527% | 7018 / 8937 | fail |
| vertical/CL curvature | 38.572% | 2879 / 7464 | fail |
| vertical/CD curvature | 89.778% | 6701 / 7464 | fail |
| vertical/CY power | 99.544% | 7430 / 7464 | pass |
| vertical/Cl power | 93.730% | 6996 / 7464 | fail |
| vertical/Cm curvature | 89.429% | 6675 / 7464 | fail |
| vertical/Cn power | 95.204% | 7106 / 7464 | fail |
| main_inboard_sym/CL power | 99.959% | 12334 / 12339 | pass |
| main_inboard_sym/CD power | 95.956% | 11840 / 12339 | fail |
| main_inboard_sym/Cm power | 97.155% | 11988 / 12339 | fail |

Neutral-point absolute p95 is 38.298% MAC (16206/16206 finite predictions where truth is defined, 0 undefined truth points), O5 fail.

OOD fraction 23.621%. Median normalized spread 0.08058, median geometry distance 1.737.

| Truth speed slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |
|---|---:|---:|---:|---:|---:|---|
| 1 | 9.15 | 173/5402 | 128 | 3.58 | 10.1 (128) | fail / fail |
| 2 | 14 | 236/5402 | 171 | 3.46 | 10 (171) | fail / fail |
| 3 | 18.9 | 102/5402 | 42 | 3.56 | 9.72 (42) | fail / fail |

Tier-1 agreement 93.729% over 303 evaluated pairs, 5099 unevaluated, O5 fail.
Confusion matrix (truth rows, prediction columns, false then true) `[[280, 9], [10, 4]]`.

