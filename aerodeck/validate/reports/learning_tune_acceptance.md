# Aero-deck acceptance

Base commit `81d7d63d7bf8c6cba23931bd498ca10f83e15393`

Python source SHA-256 `74fdd80c02c1167f90ba88948918db519b2260806ea09b8f7d0e1ca144301fec`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.acceptance --data data/tune2 --checkpoint data/tune2/production-pilot.pt --device cuda --batch-size 64 --limit 128 --closed-loop-designs 0 --output data/tune2/production-acceptance.md`

Scores compare the ensemble with the generator or the supplied synthetic corpus. See the M0 anchor report for generator-to-publication error.
Channel NRMSE uses the raw truth RMS, including any generator residual outside the imposed symmetry. The α grid's dense segment defines attached flow.
Control signs use the centered slope for symmetric and odd responses and the centered second difference for even responses. The vertical channel assumes a centered rudder or a mirror-symmetric twin-fin pair at β = 0.
Tables only = False. Synthetic runtime = False. Limit = 128. Corpus contains 28416 finite unique designs.

## test_random

128 of 2292 held-out designs.

Mean NRMSE over nonzero channels = 0.339392.

| Table | Alpha region | Channel | NRMSE |
|---|---|---|---:|
| static | attached | CL | 0.104473 |
| static | attached | CD | 0.193905 |
| static | attached | CY | 0.159445 |
| static | attached | Cl | 0.158334 |
| static | attached | Cm | 0.224751 |
| static | attached | Cn | 0.196129 |
| static | post-stall | CL | 0.0675558 |
| static | post-stall | CD | 0.046475 |
| static | post-stall | CY | 0.175043 |
| static | post-stall | Cl | 0.217776 |
| static | post-stall | Cm | 0.134711 |
| static | post-stall | Cn | 0.260622 |
| rates | attached | CLq | 0.295216 |
| rates | attached | CDq | 0.600975 |
| rates | attached | Cmq | 0.330815 |
| rates | attached | CYp | 0.513011 |
| rates | attached | Clp | 0.505228 |
| rates | attached | Cnp | 0.567837 |
| rates | attached | CYr | 0.427071 |
| rates | attached | Clr | 0.446075 |
| rates | attached | Cnr | 0.466161 |
| rates | post-stall | CLq | 0.494868 |
| rates | post-stall | CDq | 0.256399 |
| rates | post-stall | Cmq | 0.326001 |
| rates | post-stall | CYp | 0.421349 |
| rates | post-stall | Clp | 0.392338 |
| rates | post-stall | Cnp | 0.490332 |
| rates | post-stall | CYr | 0.593771 |
| rates | post-stall | Clr | 0.98438 |
| rates | post-stall | Cnr | 0.428009 |
| controls | attached | main_outboard_sym/CL | 0.251219 |
| controls | attached | main_outboard_sym/CD | 0.268981 |
| controls | attached | main_outboard_sym/CY | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cm | 0.304759 |
| controls | attached | main_outboard_sym/Cn | 0 (zero scale) |
| controls | attached | main_outboard_antisym/CL | 0.270757 |
| controls | attached | main_outboard_antisym/CD | 0.191966 |
| controls | attached | main_outboard_antisym/CY | 0.216236 |
| controls | attached | main_outboard_antisym/Cl | 0.146168 |
| controls | attached | main_outboard_antisym/Cm | 0.399923 |
| controls | attached | main_outboard_antisym/Cn | 0.271069 |
| controls | attached | second_sym/CL | 0.26318 |
| controls | attached | second_sym/CD | 0.354055 |
| controls | attached | second_sym/CY | 0 (zero scale) |
| controls | attached | second_sym/Cl | 0 (zero scale) |
| controls | attached | second_sym/Cm | 0.290424 |
| controls | attached | second_sym/Cn | 0 (zero scale) |
| controls | attached | second_antisym/CL | 0.37473 |
| controls | attached | second_antisym/CD | 0.302761 |
| controls | attached | second_antisym/CY | 0.277807 |
| controls | attached | second_antisym/Cl | 0.239355 |
| controls | attached | second_antisym/Cm | 0.514109 |
| controls | attached | second_antisym/Cn | 0.315543 |
| controls | attached | vertical/CL | 0.536892 |
| controls | attached | vertical/CD | 0.220171 |
| controls | attached | vertical/CY | 0.196789 |
| controls | attached | vertical/Cl | 0.315783 |
| controls | attached | vertical/Cm | 0.474917 |
| controls | attached | vertical/Cn | 0.208807 |
| controls | attached | main_inboard_sym/CL | 0.192129 |
| controls | attached | main_inboard_sym/CD | 0.239564 |
| controls | attached | main_inboard_sym/CY | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cm | 0.387434 |
| controls | attached | main_inboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/CL | 0.365531 |
| controls | post-stall | main_outboard_sym/CD | 0.312514 |
| controls | post-stall | main_outboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cm | 0.389183 |
| controls | post-stall | main_outboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_antisym/CL | 0.438499 |
| controls | post-stall | main_outboard_antisym/CD | 0.249107 |
| controls | post-stall | main_outboard_antisym/CY | 0.379453 |
| controls | post-stall | main_outboard_antisym/Cl | 0.209118 |
| controls | post-stall | main_outboard_antisym/Cm | 0.631301 |
| controls | post-stall | main_outboard_antisym/Cn | 0.322118 |
| controls | post-stall | second_sym/CL | 0.378733 |
| controls | post-stall | second_sym/CD | 0.460782 |
| controls | post-stall | second_sym/CY | 0 (zero scale) |
| controls | post-stall | second_sym/Cl | 0 (zero scale) |
| controls | post-stall | second_sym/Cm | 0.43716 |
| controls | post-stall | second_sym/Cn | 0 (zero scale) |
| controls | post-stall | second_antisym/CL | 0.499672 |
| controls | post-stall | second_antisym/CD | 0.446656 |
| controls | post-stall | second_antisym/CY | 0.306146 |
| controls | post-stall | second_antisym/Cl | 0.294576 |
| controls | post-stall | second_antisym/Cm | 0.661612 |
| controls | post-stall | second_antisym/Cn | 0.358801 |
| controls | post-stall | vertical/CL | 0.541102 |
| controls | post-stall | vertical/CD | 0.225996 |
| controls | post-stall | vertical/CY | 0.212091 |
| controls | post-stall | vertical/Cl | 0.365425 |
| controls | post-stall | vertical/Cm | 0.326102 |
| controls | post-stall | vertical/Cn | 0.240502 |
| controls | post-stall | main_inboard_sym/CL | 0.29069 |
| controls | post-stall | main_inboard_sym/CD | 0.249189 |
| controls | post-stall | main_inboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cm | 0.412289 |
| controls | post-stall | main_inboard_sym/Cn | 0 (zero scale) |

| Derived sign | Agreement | Matched / total | O5 |
|---|---:|---:|---|
| Cm_alpha | 98.177% | 377 / 384 | fail |
| Cn_beta | 93.750% | 360 / 384 | fail |
| Cl_beta | 97.135% | 373 / 384 | fail |
| main_outboard_sym/CL power | 100.000% | 246 / 246 | pass |
| main_outboard_sym/CD power | 98.374% | 242 / 246 | fail |
| main_outboard_sym/Cm power | 96.341% | 237 / 246 | fail |
| main_outboard_antisym/CL curvature | 87.988% | 293 / 333 | fail |
| main_outboard_antisym/CD curvature | 87.087% | 290 / 333 | fail |
| main_outboard_antisym/CY power | 96.096% | 320 / 333 | fail |
| main_outboard_antisym/Cl power | 100.000% | 333 / 333 | pass |
| main_outboard_antisym/Cm curvature | 79.580% | 265 / 333 | fail |
| main_outboard_antisym/Cn power | 84.685% | 282 / 333 | fail |
| second_sym/CL power | 93.427% | 199 / 213 | fail |
| second_sym/CD power | 81.221% | 173 / 213 | fail |
| second_sym/Cm power | 92.958% | 198 / 213 | fail |
| second_antisym/CL curvature | 79.762% | 134 / 168 | fail |
| second_antisym/CD curvature | 77.976% | 131 / 168 | fail |
| second_antisym/CY power | 82.738% | 139 / 168 | fail |
| second_antisym/Cl power | 75.000% | 126 / 168 | fail |
| second_antisym/Cm curvature | 73.810% | 124 / 168 | fail |
| second_antisym/Cn power | 80.952% | 136 / 168 | fail |
| vertical/CL curvature | 36.905% | 93 / 252 | fail |
| vertical/CD curvature | 90.079% | 227 / 252 | fail |
| vertical/CY power | 97.619% | 246 / 252 | fail |
| vertical/Cl power | 91.667% | 231 / 252 | fail |
| vertical/Cm curvature | 78.571% | 198 / 252 | fail |
| vertical/Cn power | 92.460% | 233 / 252 | fail |
| main_inboard_sym/CL power | 99.603% | 251 / 252 | pass |
| main_inboard_sym/CD power | 94.048% | 237 / 252 | fail |
| main_inboard_sym/Cm power | 91.270% | 230 / 252 | fail |

Neutral-point absolute p95 is 31.061% MAC (384/384 finite predictions where truth is defined, 0 undefined truth points), O5 fail.

OOD fraction 14.062%. Median normalized spread 0.05556, median geometry distance 1.603.

| Truth speed slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |
|---|---:|---:|---:|---:|---:|---|
| 1 | 8.71 | 23/128 | 18 | 1.35 | 3.48 (18) | fail / fail |
| 2 | 20.3 | 40/128 | 34 | 0.817 | 3.29 (34) | fail / fail |
| 3 | undefined | 17/128 | 0 | undefined | undefined (0) | unevaluated / unevaluated |

Tier-1 agreement 90.909% over 11 evaluated pairs, 117 unevaluated, O5 fail.
Confusion matrix (truth rows, prediction columns, false then true) `[[9, 0], [1, 1]]`.

## test_canard

128 of 3688 held-out designs.

Mean NRMSE over nonzero channels = 0.567589.

| Table | Alpha region | Channel | NRMSE |
|---|---|---|---:|
| static | attached | CL | 0.158814 |
| static | attached | CD | 0.304864 |
| static | attached | CY | 0.339637 |
| static | attached | Cl | 0.379757 |
| static | attached | Cm | 1.081 |
| static | attached | Cn | 1.09452 |
| static | post-stall | CL | 0.12697 |
| static | post-stall | CD | 0.11392 |
| static | post-stall | CY | 0.338274 |
| static | post-stall | Cl | 0.453946 |
| static | post-stall | Cm | 0.96218 |
| static | post-stall | Cn | 1.1308 |
| rates | attached | CLq | 1.01125 |
| rates | attached | CDq | 1.10874 |
| rates | attached | Cmq | 0.997817 |
| rates | attached | CYp | 0.414904 |
| rates | attached | Clp | 0.443518 |
| rates | attached | Cnp | 1.19828 |
| rates | attached | CYr | 1.26665 |
| rates | attached | Clr | 1.31216 |
| rates | attached | Cnr | 1.33683 |
| rates | post-stall | CLq | 1.0087 |
| rates | post-stall | CDq | 1.03664 |
| rates | post-stall | Cmq | 0.954064 |
| rates | post-stall | CYp | 0.657002 |
| rates | post-stall | Clp | 0.628506 |
| rates | post-stall | Cnp | 1.15105 |
| rates | post-stall | CYr | 0.769831 |
| rates | post-stall | Clr | 1.05604 |
| rates | post-stall | Cnr | 1.2558 |
| controls | attached | main_outboard_sym/CL | 0.295001 |
| controls | attached | main_outboard_sym/CD | 0.331147 |
| controls | attached | main_outboard_sym/CY | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cm | 0.387382 |
| controls | attached | main_outboard_sym/Cn | 0 (zero scale) |
| controls | attached | main_outboard_antisym/CL | 0.314509 |
| controls | attached | main_outboard_antisym/CD | 0.225358 |
| controls | attached | main_outboard_antisym/CY | 0.288724 |
| controls | attached | main_outboard_antisym/Cl | 0.159269 |
| controls | attached | main_outboard_antisym/Cm | 0.448945 |
| controls | attached | main_outboard_antisym/Cn | 0.306369 |
| controls | attached | second_sym/CL | 0.310729 |
| controls | attached | second_sym/CD | 0.410049 |
| controls | attached | second_sym/CY | 0 (zero scale) |
| controls | attached | second_sym/Cl | 0 (zero scale) |
| controls | attached | second_sym/Cm | 0.971843 |
| controls | attached | second_sym/Cn | 0 (zero scale) |
| controls | attached | second_antisym/CL | 0.615602 |
| controls | attached | second_antisym/CD | 0.312591 |
| controls | attached | second_antisym/CY | 0.420795 |
| controls | attached | second_antisym/Cl | 0.318199 |
| controls | attached | second_antisym/Cm | 0.791726 |
| controls | attached | second_antisym/Cn | 1.07705 |
| controls | attached | vertical/CL | 0.455448 |
| controls | attached | vertical/CD | 0.259431 |
| controls | attached | vertical/CY | 0.161986 |
| controls | attached | vertical/Cl | 0.273558 |
| controls | attached | vertical/Cm | 0.420383 |
| controls | attached | vertical/Cn | 0.400819 |
| controls | attached | main_inboard_sym/CL | 0.195171 |
| controls | attached | main_inboard_sym/CD | 0.233667 |
| controls | attached | main_inboard_sym/CY | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cm | 0.378421 |
| controls | attached | main_inboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/CL | 0.40024 |
| controls | post-stall | main_outboard_sym/CD | 0.391715 |
| controls | post-stall | main_outboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cm | 0.494413 |
| controls | post-stall | main_outboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_antisym/CL | 0.480117 |
| controls | post-stall | main_outboard_antisym/CD | 0.300056 |
| controls | post-stall | main_outboard_antisym/CY | 0.41088 |
| controls | post-stall | main_outboard_antisym/Cl | 0.246407 |
| controls | post-stall | main_outboard_antisym/Cm | 0.720257 |
| controls | post-stall | main_outboard_antisym/Cn | 0.37102 |
| controls | post-stall | second_sym/CL | 0.486598 |
| controls | post-stall | second_sym/CD | 0.4667 |
| controls | post-stall | second_sym/CY | 0 (zero scale) |
| controls | post-stall | second_sym/Cl | 0 (zero scale) |
| controls | post-stall | second_sym/Cm | 1.00063 |
| controls | post-stall | second_sym/Cn | 0 (zero scale) |
| controls | post-stall | second_antisym/CL | 0.698117 |
| controls | post-stall | second_antisym/CD | 0.469316 |
| controls | post-stall | second_antisym/CY | 0.480963 |
| controls | post-stall | second_antisym/Cl | 0.414755 |
| controls | post-stall | second_antisym/Cm | 0.816111 |
| controls | post-stall | second_antisym/Cn | 1.25854 |
| controls | post-stall | vertical/CL | 0.482664 |
| controls | post-stall | vertical/CD | 0.229531 |
| controls | post-stall | vertical/CY | 0.194286 |
| controls | post-stall | vertical/Cl | 0.292155 |
| controls | post-stall | vertical/Cm | 0.384492 |
| controls | post-stall | vertical/Cn | 0.362683 |
| controls | post-stall | main_inboard_sym/CL | 0.310084 |
| controls | post-stall | main_inboard_sym/CD | 0.265719 |
| controls | post-stall | main_inboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cm | 0.392414 |
| controls | post-stall | main_inboard_sym/Cn | 0 (zero scale) |

| Derived sign | Agreement | Matched / total | O5 |
|---|---:|---:|---|
| Cm_alpha | 60.156% | 231 / 384 | fail |
| Cn_beta | 67.448% | 259 / 384 | fail |
| Cl_beta | 93.490% | 359 / 384 | fail |
| main_outboard_sym/CL power | 99.061% | 211 / 213 | pass |
| main_outboard_sym/CD power | 92.019% | 196 / 213 | fail |
| main_outboard_sym/Cm power | 92.019% | 196 / 213 | fail |
| main_outboard_antisym/CL curvature | 89.216% | 273 / 306 | fail |
| main_outboard_antisym/CD curvature | 80.392% | 246 / 306 | fail |
| main_outboard_antisym/CY power | 96.405% | 295 / 306 | fail |
| main_outboard_antisym/Cl power | 99.673% | 305 / 306 | pass |
| main_outboard_antisym/Cm curvature | 72.876% | 223 / 306 | fail |
| main_outboard_antisym/Cn power | 91.503% | 280 / 306 | fail |
| second_sym/CL power | 94.921% | 299 / 315 | fail |
| second_sym/CD power | 89.206% | 281 / 315 | fail |
| second_sym/Cm power | 71.746% | 226 / 315 | fail |
| second_antisym/CL curvature | 72.381% | 152 / 210 | fail |
| second_antisym/CD curvature | 72.381% | 152 / 210 | fail |
| second_antisym/CY power | 66.190% | 139 / 210 | fail |
| second_antisym/Cl power | 84.762% | 178 / 210 | fail |
| second_antisym/Cm curvature | 36.667% | 77 / 210 | fail |
| second_antisym/Cn power | 63.810% | 134 / 210 | fail |
| vertical/CL curvature | 19.209% | 34 / 177 | fail |
| vertical/CD curvature | 96.045% | 170 / 177 | fail |
| vertical/CY power | 98.870% | 175 / 177 | fail |
| vertical/Cl power | 99.435% | 176 / 177 | pass |
| vertical/Cm curvature | 84.181% | 149 / 177 | fail |
| vertical/Cn power | 85.876% | 152 / 177 | fail |
| main_inboard_sym/CL power | 99.694% | 326 / 327 | pass |
| main_inboard_sym/CD power | 96.636% | 316 / 327 | fail |
| main_inboard_sym/Cm power | 95.107% | 311 / 327 | fail |

Neutral-point absolute p95 is 257.087% MAC (384/384 finite predictions where truth is defined, 0 undefined truth points), O5 fail.

OOD fraction 18.750%. Median normalized spread 0.09256, median geometry distance 1.673.

| Truth speed slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |
|---|---:|---:|---:|---:|---:|---|
| 1 | 8.88 | 21/128 | 3 | 2.58 | 10.5 (3) | fail / fail |
| 2 | 20.3 | 39/128 | 28 | 2.5 | 10.6 (28) | fail / fail |
| 3 | undefined | 6/128 | 0 | undefined | undefined (0) | unevaluated / unevaluated |

Tier-1 agreement 100.000% over 2 evaluated pairs, 126 unevaluated, O5 pass.
Confusion matrix (truth rows, prediction columns, false then true) `[[2, 0], [0, 0]]`.

## test_corner

128 of 1543 held-out designs.

Mean NRMSE over nonzero channels = 0.375394.

| Table | Alpha region | Channel | NRMSE |
|---|---|---|---:|
| static | attached | CL | 0.123192 |
| static | attached | CD | 0.253456 |
| static | attached | CY | 0.185957 |
| static | attached | Cl | 0.18132 |
| static | attached | Cm | 0.191269 |
| static | attached | Cn | 0.169372 |
| static | post-stall | CL | 0.0828351 |
| static | post-stall | CD | 0.0621852 |
| static | post-stall | CY | 0.212289 |
| static | post-stall | Cl | 0.2723 |
| static | post-stall | Cm | 0.15377 |
| static | post-stall | Cn | 0.270282 |
| rates | attached | CLq | 0.279045 |
| rates | attached | CDq | 0.482809 |
| rates | attached | Cmq | 0.385651 |
| rates | attached | CYp | 0.364914 |
| rates | attached | Clp | 0.40656 |
| rates | attached | Cnp | 0.374968 |
| rates | attached | CYr | 0.306192 |
| rates | attached | Clr | 0.351015 |
| rates | attached | Cnr | 0.361527 |
| rates | post-stall | CLq | 0.448853 |
| rates | post-stall | CDq | 0.183651 |
| rates | post-stall | Cmq | 0.392963 |
| rates | post-stall | CYp | 0.483835 |
| rates | post-stall | Clp | 0.542582 |
| rates | post-stall | Cnp | 0.521384 |
| rates | post-stall | CYr | 0.831188 |
| rates | post-stall | Clr | 0.92095 |
| rates | post-stall | Cnr | 0.772421 |
| controls | attached | main_outboard_sym/CL | 0.268294 |
| controls | attached | main_outboard_sym/CD | 0.288523 |
| controls | attached | main_outboard_sym/CY | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_outboard_sym/Cm | 0.348601 |
| controls | attached | main_outboard_sym/Cn | 0 (zero scale) |
| controls | attached | main_outboard_antisym/CL | 0.360147 |
| controls | attached | main_outboard_antisym/CD | 0.199417 |
| controls | attached | main_outboard_antisym/CY | 0.243874 |
| controls | attached | main_outboard_antisym/Cl | 0.215978 |
| controls | attached | main_outboard_antisym/Cm | 0.429092 |
| controls | attached | main_outboard_antisym/Cn | 0.31205 |
| controls | attached | second_sym/CL | 0.321217 |
| controls | attached | second_sym/CD | 0.397756 |
| controls | attached | second_sym/CY | 0 (zero scale) |
| controls | attached | second_sym/Cl | 0 (zero scale) |
| controls | attached | second_sym/Cm | 0.364443 |
| controls | attached | second_sym/Cn | 0 (zero scale) |
| controls | attached | second_antisym/CL | 0.421136 |
| controls | attached | second_antisym/CD | 0.297031 |
| controls | attached | second_antisym/CY | 0.285336 |
| controls | attached | second_antisym/Cl | 0.300762 |
| controls | attached | second_antisym/Cm | 0.409047 |
| controls | attached | second_antisym/Cn | 0.351092 |
| controls | attached | vertical/CL | 0.37317 |
| controls | attached | vertical/CD | 0.448021 |
| controls | attached | vertical/CY | 0.26506 |
| controls | attached | vertical/Cl | 0.49167 |
| controls | attached | vertical/Cm | 0.621964 |
| controls | attached | vertical/Cn | 0.280258 |
| controls | attached | main_inboard_sym/CL | 0.264084 |
| controls | attached | main_inboard_sym/CD | 0.337579 |
| controls | attached | main_inboard_sym/CY | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cl | 0 (zero scale) |
| controls | attached | main_inboard_sym/Cm | 0.366079 |
| controls | attached | main_inboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/CL | 0.404718 |
| controls | post-stall | main_outboard_sym/CD | 0.370576 |
| controls | post-stall | main_outboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_outboard_sym/Cm | 0.452644 |
| controls | post-stall | main_outboard_sym/Cn | 0 (zero scale) |
| controls | post-stall | main_outboard_antisym/CL | 0.523163 |
| controls | post-stall | main_outboard_antisym/CD | 0.326273 |
| controls | post-stall | main_outboard_antisym/CY | 0.366602 |
| controls | post-stall | main_outboard_antisym/Cl | 0.272953 |
| controls | post-stall | main_outboard_antisym/Cm | 0.670543 |
| controls | post-stall | main_outboard_antisym/Cn | 0.445881 |
| controls | post-stall | second_sym/CL | 0.395702 |
| controls | post-stall | second_sym/CD | 0.489656 |
| controls | post-stall | second_sym/CY | 0 (zero scale) |
| controls | post-stall | second_sym/Cl | 0 (zero scale) |
| controls | post-stall | second_sym/Cm | 0.443278 |
| controls | post-stall | second_sym/Cn | 0 (zero scale) |
| controls | post-stall | second_antisym/CL | 0.547554 |
| controls | post-stall | second_antisym/CD | 0.411571 |
| controls | post-stall | second_antisym/CY | 0.361 |
| controls | post-stall | second_antisym/Cl | 0.375919 |
| controls | post-stall | second_antisym/Cm | 0.602979 |
| controls | post-stall | second_antisym/Cn | 0.424156 |
| controls | post-stall | vertical/CL | 0.405023 |
| controls | post-stall | vertical/CD | 0.461931 |
| controls | post-stall | vertical/CY | 0.286439 |
| controls | post-stall | vertical/Cl | 0.590008 |
| controls | post-stall | vertical/Cm | 0.514715 |
| controls | post-stall | vertical/Cn | 0.315676 |
| controls | post-stall | main_inboard_sym/CL | 0.406731 |
| controls | post-stall | main_inboard_sym/CD | 0.357026 |
| controls | post-stall | main_inboard_sym/CY | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cl | 0 (zero scale) |
| controls | post-stall | main_inboard_sym/Cm | 0.479987 |
| controls | post-stall | main_inboard_sym/Cn | 0 (zero scale) |

| Derived sign | Agreement | Matched / total | O5 |
|---|---:|---:|---|
| Cm_alpha | 98.958% | 380 / 384 | fail |
| Cn_beta | 92.708% | 356 / 384 | fail |
| Cl_beta | 97.135% | 373 / 384 | fail |
| main_outboard_sym/CL power | 96.181% | 277 / 288 | fail |
| main_outboard_sym/CD power | 96.181% | 277 / 288 | fail |
| main_outboard_sym/Cm power | 97.569% | 281 / 288 | fail |
| main_outboard_antisym/CL curvature | 80.556% | 232 / 288 | fail |
| main_outboard_antisym/CD curvature | 80.903% | 233 / 288 | fail |
| main_outboard_antisym/CY power | 97.222% | 280 / 288 | fail |
| main_outboard_antisym/Cl power | 99.306% | 286 / 288 | pass |
| main_outboard_antisym/Cm curvature | 79.167% | 228 / 288 | fail |
| main_outboard_antisym/Cn power | 90.278% | 260 / 288 | fail |
| second_sym/CL power | 86.869% | 172 / 198 | fail |
| second_sym/CD power | 66.162% | 131 / 198 | fail |
| second_sym/Cm power | 88.384% | 175 / 198 | fail |
| second_antisym/CL curvature | 60.199% | 121 / 201 | fail |
| second_antisym/CD curvature | 75.124% | 151 / 201 | fail |
| second_antisym/CY power | 85.572% | 172 / 201 | fail |
| second_antisym/Cl power | 71.642% | 144 / 201 | fail |
| second_antisym/Cm curvature | 60.199% | 121 / 201 | fail |
| second_antisym/Cn power | 80.100% | 161 / 201 | fail |
| vertical/CL curvature | 40.984% | 75 / 183 | fail |
| vertical/CD curvature | 86.339% | 158 / 183 | fail |
| vertical/CY power | 97.814% | 179 / 183 | fail |
| vertical/Cl power | 87.432% | 160 / 183 | fail |
| vertical/Cm curvature | 75.410% | 138 / 183 | fail |
| vertical/Cn power | 92.896% | 170 / 183 | fail |
| main_inboard_sym/CL power | 100.000% | 309 / 309 | pass |
| main_inboard_sym/CD power | 93.851% | 290 / 309 | fail |
| main_inboard_sym/Cm power | 95.793% | 296 / 309 | fail |

Neutral-point absolute p95 is 64.338% MAC (384/384 finite predictions where truth is defined, 0 undefined truth points), O5 fail.

OOD fraction 20.312%. Median normalized spread 0.1054, median geometry distance 1.744.

| Truth speed slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |
|---|---:|---:|---:|---:|---:|---|
| 1 | 8.47 | 6/128 | 5 | 2.51 | 3.84 (5) | fail / fail |
| 2 | 16.4 | 9/128 | 7 | 3.68 | 6.93 (7) | fail / fail |
| 3 | undefined | 3/128 | 0 | undefined | undefined (0) | unevaluated / unevaluated |

Tier-1 agreement 80.000% over 5 evaluated pairs, 123 unevaluated, O5 fail.
Confusion matrix (truth rows, prediction columns, false then true) `[[4, 1], [0, 0]]`.

