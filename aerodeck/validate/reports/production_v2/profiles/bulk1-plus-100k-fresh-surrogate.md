# Aircraft profiles

Base commit `unavailable in this checkout`

Python source SHA-256 `a1661af6ca7b7811a1292f67c3e6b9d9d5afb1ca48941702f8bd7d9c806eebcb`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.profiles --source surrogate --data data/bulk1 --checkpoint data/bulk1/production-drag.pt --fresh 100000 --fresh-seed 20261205 --batch-size 2048 --device cuda --out data/profiles/bulk1-plus-100k-fresh-surrogate`

Peak PyTorch CUDA allocation 1355 MiB.

190,112 unique designs. Profile generation and Parquet writing took 361.57 s.

Profile Tier 1 samples 3 speeds from the stall margin to maximum level speed within the shared aerodynamic and powertrain speed grid. The top test speed reserves 5% of the upper grid speed for the step response, matching the fraction used for the step's final speed tolerance. `tier1_envelope_censored` marks a grid-limited or guarded endpoint. No usable interval, a failed prerequisite, or an out-of-grid step test yields a failed label. With step testing enabled, every numerically valid deck gets a decision.
Closed-loop step testing was enabled.

Continuous descriptors use the runtime neutral-control, zero-sideslip polar estimates at standard sea-level density. Maximum L/D uses the same attached-flow angle and covered speed samples for truth and surrogate. The climb estimate is signed. Endurance uses nominal catalogue energy. A censored maximum level speed has a lower bound and an empty point estimate. A below-grid stall estimate uses the lowest-speed lift polar. Out-of-grid includes trim or step exits and envelope speed coverage flags. Missing required part data checks mass inputs and servo transit rates. Servo lag, APC coverage, and cell AC-impedance substitution have separate fields.

Fresh designs can be reproduced from `fresh_sample_index` and the seed and payload stored in the Parquet metadata.

## Surrogate profiles

### Tier 1 by layout

| Layout | Designs | Pass | Fail | Unevaluated | Pass / all | Pass / evaluated |
| --- | --- | --- | --- | --- | --- | --- |
| All | 190,112 | 2,468 | 178,447 | 9,197 | 1.3% | 1.4% |
| All (fresh_global) | 100,000 | 251 | 94,081 | 5,668 | 0.3% | 0.3% |
| All (o7_index) | 90,112 | 2,217 | 84,366 | 3,529 | 2.5% | 2.6% |
| canard | 26,023 | 14 | 24,728 | 1,281 | 0.1% | 0.1% |
| conventional | 32,902 | 2,103 | 29,292 | 1,507 | 6.4% | 6.7% |
| tailless | 47,599 | 65 | 45,363 | 2,171 | 0.1% | 0.1% |
| tandem | 18,133 | 58 | 17,201 | 874 | 0.3% | 0.3% |
| twin-fin | 10,596 | 37 | 10,096 | 463 | 0.3% | 0.4% |
| v-tail | 54,859 | 191 | 51,767 | 2,901 | 0.3% | 0.4% |

### Tier 1 criteria and validity flags

| Criterion or flag | True | False | Unknown | True / known |
| --- | --- | --- | --- | --- |
| Linear Tier 1 candidate | 11,115 | 169,800 | 9,197 | 6.1% |
| Full envelope covered | 13,950 | 166,965 | 9,197 | 7.7% |
| Trim at all speeds | 11,922 | 168,993 | 9,197 | 6.6% |
| Controllable at all trim speeds | 11,239 | 683 | 178,190 | 94.3% |
| Actuator response at all trim speeds | 11,655 | 267 | 178,190 | 97.8% |
| Servo transit rates known | 190,112 | 0 | 0 | 100.0% |
| LQR solved at all trim speeds | 11,115 | 0 | 178,997 | 100.0% |
| Closed-loop step passed at all trim speeds | 2,468 | 8,647 | 178,997 | 22.2% |
| Numerically valid | 180,915 | 9,197 | 0 | 95.2% |
| Within MTOW class | 173,201 | 16,911 | 0 | 91.1% |
| Battery placement meets target balance | 28,318 | 161,794 | 0 | 14.9% |
| Battery fits | 144,043 | 46,069 | 0 | 75.8% |
| Powertrain compatible | 51,787 | 138,325 | 0 | 27.2% |
| Out of grid | 111,750 | 78,362 | 0 | 58.8% |
| Missing required part data | 9,197 | 180,915 | 0 | 4.8% |
| APC map fully covered | 25,193 | 164,919 | 0 | 13.3% |
| Propeller RPM limit known | 180,915 | 9,197 | 0 | 95.2% |
| Servo lag known | 319 | 189,793 | 0 | 0.2% |
| Uses cell AC-impedance proxy | 27,244 | 162,868 | 0 | 14.3% |
| Stall outside grid | 106,583 | 74,332 | 9,197 | 58.9% |
| Maximum level speed right-censored | 23,680 | 157,235 | 9,197 | 13.1% |
| Tier 1 envelope censored by speed grid | 32,126 | 148,789 | 9,197 | 17.8% |
| Ensemble OOD | 28,044 | 162,068 | 0 | 14.8% |

### Tier 2 levels at converged trim points

| Mode | Outside levels or unidentified | Level 1 | Level 2 | Level 3 | Untrimmed |
| --- | --- | --- | --- | --- | --- |
| Overall | 35554 | 8186 | 14809 | 12236 | 499551 |
| Short period | 24159 | 15108 | 19148 | 12370 | 499551 |
| Dutch roll | 18590 | 51103 | 735 | 357 | 499551 |
| Roll | 78 | 70707 | 0 | 0 | 499551 |
| Spiral | 6269 | 51462 | 5881 | 7173 | 499551 |
| Coupled roll spiral | 70776 | 8 | 0 | 1 | 499551 |

### Descriptor percentiles

| Descriptor | Finite | Unavailable | P5 | P25 | P50 | P75 | P95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static margin at 16 m/s (MAC fraction) | 180,915 | 9,197 | -1.738 | -0.49318 | -0.083435 | 0.26527 | 2.1449 |
| Maximum L/D | 180,915 | 9,197 | 12.139 | 15.307 | 17.834 | 20.401 | 24.686 |
| Stall speed (m/s) | 177,671 | 12,441 | 6.1814 | 6.8309 | 7.5947 | 9.623 | 19.12 |
| Maximum level speed (m/s) | 16,063 | 174,049 | 11.426 | 17.344 | 22.938 | 28.586 | 30.593 |
| Best climb rate (m/s) | 177,671 | 12,441 | -1.7112 | -0.859 | -0.62286 | -0.37179 | 16.402 |
| Sustained turn rate (rad/s) | 35,243 | 154,869 | 0.76007 | 1.9569 | 3.2709 | 3.699 | 4.0614 |
| Endurance (s) | 39,947 | 150,165 | 4135.7 | 10096 | 12610 | 17697 | 26060 |
| Best endurance speed (m/s) | 39,947 | 150,165 | 8 | 8 | 9 | 10 | 14 |

### Top 20 Tier 1 passes by Endurance (s)

| Design hash | Layout | Endurance (s) | Maximum L/D |
| --- | --- | --- | --- |
| 2b597ea76c757a35 | twin-fin | 50520 | 26.196 |
| 658310afcc967765 | tailless | 47847 | 23.311 |
| 3f411f7c4bf9d2d8 | conventional | 45499 | 26.431 |
| d4e4670a2e9b26d4 | conventional | 44561 | 23.082 |
| 4736ce04a82ac6ff | conventional | 42044 | 18.542 |
| 8d4a6334d4891fed | v-tail | 39564 | 21.996 |
| 07cad8704af11510 | conventional | 39194 | 24.096 |
| c9b8deee3d3fc0b1 | tailless | 38075 | 24.25 |
| 94e5b877de0ebcfb | twin-fin | 38032 | 23.193 |
| e19bdac2cb002d8e | tailless | 37672 | 25.333 |
| 03a526cbc36f83f3 | twin-fin | 37541 | 20.133 |
| 9fc0bd2c82ed74a1 | v-tail | 37361 | 26.785 |
| af919eeabd4165dd | v-tail | 36776 | 24.432 |
| 77b95d61985bca9b | v-tail | 36646 | 20.521 |
| b98305a11e4598be | tandem | 36419 | 20.52 |
| 630243ebec8481da | conventional | 35102 | 24.183 |
| e5310b71b6d7756e | conventional | 34731 | 23.016 |
| 36fa6e5ce6b2d5dc | conventional | 33622 | 22.094 |
| 112c274aaaeb7d33 | tailless | 33522 | 21.777 |
| 79f1c43641573a3b | tailless | 33488 | 21.494 |

### Top 20 Tier 1 passes by Maximum L/D

| Design hash | Layout | Endurance (s) | Maximum L/D |
| --- | --- | --- | --- |
| 9fb484480aef2aab | v-tail | 20466 | 30.72 |
| 3dd611d3d88baa6b | tailless | 26860 | 29.309 |
| 5b3711edb6245219 | v-tail | 32535 | 28.785 |
| 4f1c6d389ec0b5db | v-tail | 15327 | 27.966 |
| e754f85b277b8f0b | v-tail | 12653 | 27.753 |
| 9fc0bd2c82ed74a1 | v-tail | 37361 | 26.785 |
| 3f411f7c4bf9d2d8 | conventional | 45499 | 26.431 |
| 23e5d864f6782a00 | tailless | 32235 | 26.359 |
| a94c3c2f0d57eba6 | v-tail | 30953 | 26.327 |
| 5288e11ca3330d4a | tailless | 12743 | 26.265 |
| 2b597ea76c757a35 | twin-fin | 50520 | 26.196 |
| 237904719c69e41b | tailless | 8415 | 25.968 |
| 3ba6c686ab46e6c9 | v-tail | 6398.5 | 25.559 |
| 1baf0c18f25ba254 | tailless | 16378 | 25.43 |
| e19bdac2cb002d8e | tailless | 37672 | 25.333 |
| 035e129617a61b18 | conventional | 18418 | 25.303 |
| 1ca0460f2f03d5ca | tailless | 9259.4 | 25.286 |
| db0db9cc6a0154fc | twin-fin | 10575 | 25.233 |
| 4a0fe898345452bd | conventional | 8577.1 | 25.148 |
| 0c191cb3b048352b | conventional | 9441.9 | 24.92 |

