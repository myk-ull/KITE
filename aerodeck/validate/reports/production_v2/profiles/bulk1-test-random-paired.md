# Aircraft profiles

Base commit `unavailable in this checkout`

Python source SHA-256 `a1661af6ca7b7811a1292f67c3e6b9d9d5afb1ca48941702f8bd7d9c806eebcb`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.profiles --source both --data data/bulk1 --checkpoint data/bulk1/production-drag.pt --split test_random --batch-size 512 --device cuda --out data/profiles/bulk1-test-random-paired`

Peak PyTorch CUDA allocation 432 MiB.

7,349 unique designs. Profile generation and Parquet writing took 106.90 s.

Profile Tier 1 samples 3 speeds from the stall margin to maximum level speed within the shared aerodynamic and powertrain speed grid. The top test speed reserves 5% of the upper grid speed for the step response, matching the fraction used for the step's final speed tolerance. `tier1_envelope_censored` marks a grid-limited or guarded endpoint. No usable interval, a failed prerequisite, or an out-of-grid step test yields a failed label. With step testing enabled, every numerically valid deck gets a decision.
Closed-loop step testing was enabled.

Continuous descriptors use the runtime neutral-control, zero-sideslip polar estimates at standard sea-level density. Maximum L/D uses the same attached-flow angle and covered speed samples for truth and surrogate. The climb estimate is signed. Endurance uses nominal catalogue energy. A censored maximum level speed has a lower bound and an empty point estimate. A below-grid stall estimate uses the lowest-speed lift polar. Out-of-grid includes trim or step exits and envelope speed coverage flags. Missing required part data checks mass inputs and servo transit rates. Servo lag, APC coverage, and cell AC-impedance substitution have separate fields.

## Surrogate profiles

### Tier 1 by layout

| Layout | Designs | Pass | Fail | Unevaluated | Pass / all | Pass / evaluated |
| --- | --- | --- | --- | --- | --- | --- |
| All | 7,349 | 209 | 6,897 | 243 | 2.8% | 2.9% |
| conventional | 1,555 | 200 | 1,312 | 43 | 12.9% | 13.2% |
| tailless | 2,255 | 1 | 2,186 | 68 | 0.0% | 0.0% |
| tandem | 848 | 1 | 821 | 26 | 0.1% | 0.1% |
| twin-fin | 556 | 1 | 545 | 10 | 0.2% | 0.2% |
| v-tail | 2,135 | 6 | 2,033 | 96 | 0.3% | 0.3% |

### Tier 1 criteria and validity flags

| Criterion or flag | True | False | Unknown | True / known |
| --- | --- | --- | --- | --- |
| Linear Tier 1 candidate | 983 | 6,123 | 243 | 13.8% |
| Full envelope covered | 750 | 6,356 | 243 | 10.6% |
| Trim at all speeds | 1,039 | 6,067 | 243 | 14.6% |
| Controllable at all trim speeds | 990 | 49 | 6,310 | 95.3% |
| Actuator response at all trim speeds | 1,017 | 22 | 6,310 | 97.9% |
| Servo transit rates known | 7,349 | 0 | 0 | 100.0% |
| LQR solved at all trim speeds | 983 | 0 | 6,366 | 100.0% |
| Closed-loop step passed at all trim speeds | 209 | 774 | 6,366 | 21.3% |
| Numerically valid | 7,106 | 243 | 0 | 96.7% |
| Within MTOW class | 6,831 | 518 | 0 | 93.0% |
| Battery placement meets target balance | 1,237 | 6,112 | 0 | 16.8% |
| Battery fits | 5,616 | 1,733 | 0 | 76.4% |
| Powertrain compatible | 3,121 | 4,228 | 0 | 42.5% |
| Out of grid | 4,913 | 2,436 | 0 | 66.9% |
| Missing required part data | 243 | 7,106 | 0 | 3.3% |
| APC map fully covered | 781 | 6,568 | 0 | 10.6% |
| Propeller RPM limit known | 7,106 | 243 | 0 | 96.7% |
| Servo lag known | 16 | 7,333 | 0 | 0.2% |
| Uses cell AC-impedance proxy | 840 | 6,509 | 0 | 11.4% |
| Stall outside grid | 4,539 | 2,567 | 243 | 63.9% |
| Maximum level speed right-censored | 1,871 | 5,235 | 243 | 26.3% |
| Tier 1 envelope censored by speed grid | 2,225 | 4,881 | 243 | 31.3% |
| Ensemble OOD | 695 | 6,654 | 0 | 9.5% |

### Tier 2 levels at converged trim points

| Mode | Outside levels or unidentified | Level 1 | Level 2 | Level 3 | Untrimmed |
| --- | --- | --- | --- | --- | --- |
| Overall | 2335 | 710 | 1320 | 1055 | 16627 |
| Short period | 1869 | 1204 | 1522 | 825 | 16627 |
| Dutch roll | 994 | 4369 | 36 | 21 | 16627 |
| Roll | 2 | 5418 | 0 | 0 | 16627 |
| Spiral | 336 | 4139 | 414 | 531 | 16627 |
| Coupled roll spiral | 5420 | 0 | 0 | 0 | 16627 |

### Descriptor percentiles

| Descriptor | Finite | Unavailable | P5 | P25 | P50 | P75 | P95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static margin at 16 m/s (MAC fraction) | 7,106 | 243 | -1.5712 | -0.53429 | -0.15442 | 0.10264 | 1.0261 |
| Maximum L/D | 7,106 | 243 | 12.377 | 15.802 | 18.304 | 20.51 | 23.452 |
| Stall speed (m/s) | 6,999 | 350 | 6.1526 | 6.67 | 7.3187 | 9.375 | 17.518 |
| Maximum level speed (m/s) | 883 | 6,466 | 12.978 | 22.31 | 23.784 | 30.054 | 30.595 |
| Best climb rate (m/s) | 6,999 | 350 | -1.5758 | -0.80072 | -0.535 | 11.365 | 18.62 |
| Sustained turn rate (rad/s) | 2,626 | 4,723 | 1.1864 | 2.6431 | 3.4031 | 3.7739 | 4.0971 |
| Endurance (s) | 2,761 | 4,588 | 7567 | 11011 | 13586 | 18228 | 25509 |
| Best endurance speed (m/s) | 2,761 | 4,588 | 8 | 8 | 9 | 9 | 12 |

### Top 20 Tier 1 passes by Endurance (s)

| Design hash | Layout | Endurance (s) | Maximum L/D |
| --- | --- | --- | --- |
| 8a006ad033209fe0 | conventional | 31885 | 13.572 |
| 00d4e109598f7d79 | conventional | 28224 | 20.645 |
| 0ef5a970cde15cb7 | conventional | 28158 | 23.698 |
| 4d80cf48c0ab1cd7 | conventional | 27954 | 22.748 |
| 1c01e963ca6cb7a9 | conventional | 27354 | 22.773 |
| b352a96c8b1ea1c1 | conventional | 27327 | 22.573 |
| 40a2262644bd271f | conventional | 27271 | 22.662 |
| d2a0ef9ab6c7f583 | conventional | 27081 | 22.233 |
| b742ee11919d46d6 | conventional | 27065 | 22.409 |
| 25a534f024479c53 | conventional | 27055 | 22.731 |
| f761f4fbb4fc81ef | conventional | 27024 | 22.566 |
| 4c74ed7aa48bd277 | conventional | 27019 | 22.733 |
| 9508ff3890f79c31 | conventional | 26897 | 22.333 |
| 13476a6dd9a9a1d0 | conventional | 26855 | 22.617 |
| 1fb3687f7126d2a9 | conventional | 26819 | 21.77 |
| 69ad43eea58ba4f6 | conventional | 26814 | 22.93 |
| 10688714259289ea | conventional | 26760 | 21.876 |
| d4d505fd2cd09b76 | conventional | 26731 | 22.565 |
| 75bd0feb96c11392 | conventional | 26656 | 22.371 |
| c349c265fdcb7924 | conventional | 26418 | 23.033 |

### Top 20 Tier 1 passes by Maximum L/D

| Design hash | Layout | Endurance (s) | Maximum L/D |
| --- | --- | --- | --- |
| 0ef5a970cde15cb7 | conventional | 28158 | 23.698 |
| 7ba133e74abb48c5 | conventional | 26385 | 23.367 |
| c349c265fdcb7924 | conventional | 26418 | 23.033 |
| 69ad43eea58ba4f6 | conventional | 26814 | 22.93 |
| 0461e9467d0932a6 | conventional | 26145 | 22.829 |
| d25133eff030552e | conventional | 25996 | 22.826 |
| 1278565dd1a442f6 | conventional | 26019 | 22.779 |
| 1c01e963ca6cb7a9 | conventional | 27354 | 22.773 |
| 4d80cf48c0ab1cd7 | conventional | 27954 | 22.748 |
| 4c74ed7aa48bd277 | conventional | 27019 | 22.733 |
| 25a534f024479c53 | conventional | 27055 | 22.731 |
| 602459d21fb4fbac | conventional | 25725 | 22.685 |
| db041e8ca47d550d | conventional | 25985 | 22.679 |
| 40a2262644bd271f | conventional | 27271 | 22.662 |
| 5a626d182030fbaf | conventional | 25319 | 22.651 |
| f75f3ca7d766c32e | conventional | 25589 | 22.628 |
| 13476a6dd9a9a1d0 | conventional | 26855 | 22.617 |
| 39e4f0544d44f6a5 | conventional | 25558 | 22.613 |
| ad6b0a07205101b4 | conventional | 26191 | 22.588 |
| 9455c5e9b5dc2c90 | conventional | 25736 | 22.579 |

## Truth profiles

### Tier 1 by layout

| Layout | Designs | Pass | Fail | Unevaluated | Pass / all | Pass / evaluated |
| --- | --- | --- | --- | --- | --- | --- |
| All | 7,349 | 212 | 6,894 | 243 | 2.9% | 3.0% |
| conventional | 1,555 | 197 | 1,315 | 43 | 12.7% | 13.0% |
| tailless | 2,255 | 0 | 2,187 | 68 | 0.0% | 0.0% |
| tandem | 848 | 2 | 820 | 26 | 0.2% | 0.2% |
| twin-fin | 556 | 3 | 543 | 10 | 0.5% | 0.5% |
| v-tail | 2,135 | 10 | 2,029 | 96 | 0.5% | 0.5% |

### Tier 1 criteria and validity flags

| Criterion or flag | True | False | Unknown | True / known |
| --- | --- | --- | --- | --- |
| Linear Tier 1 candidate | 1,120 | 5,986 | 243 | 15.8% |
| Full envelope covered | 720 | 6,386 | 243 | 10.1% |
| Trim at all speeds | 1,157 | 5,949 | 243 | 16.3% |
| Controllable at all trim speeds | 1,123 | 34 | 6,192 | 97.1% |
| Actuator response at all trim speeds | 1,148 | 9 | 6,192 | 99.2% |
| Servo transit rates known | 7,349 | 0 | 0 | 100.0% |
| LQR solved at all trim speeds | 1,120 | 0 | 6,229 | 100.0% |
| Closed-loop step passed at all trim speeds | 212 | 908 | 6,229 | 18.9% |
| Numerically valid | 7,106 | 243 | 0 | 96.7% |
| Within MTOW class | 6,831 | 518 | 0 | 93.0% |
| Battery placement meets target balance | 1,245 | 6,104 | 0 | 16.9% |
| Battery fits | 5,616 | 1,733 | 0 | 76.4% |
| Powertrain compatible | 3,121 | 4,228 | 0 | 42.5% |
| Out of grid | 4,895 | 2,454 | 0 | 66.6% |
| Missing required part data | 243 | 7,106 | 0 | 3.3% |
| APC map fully covered | 781 | 6,568 | 0 | 10.6% |
| Propeller RPM limit known | 7,106 | 243 | 0 | 96.7% |
| Servo lag known | 16 | 7,333 | 0 | 0.2% |
| Uses cell AC-impedance proxy | 840 | 6,509 | 0 | 11.4% |
| Stall outside grid | 4,524 | 2,582 | 243 | 63.7% |
| Maximum level speed right-censored | 1,876 | 5,230 | 243 | 26.4% |
| Tier 1 envelope censored by speed grid | 2,302 | 4,804 | 243 | 32.4% |
| Ensemble OOD | 0 | 0 | 7,349 | — |

### Tier 2 levels at converged trim points

| Mode | Outside levels or unidentified | Level 1 | Level 2 | Level 3 | Untrimmed |
| --- | --- | --- | --- | --- | --- |
| Overall | 2568 | 733 | 1342 | 1088 | 16316 |
| Short period | 2012 | 1219 | 1686 | 814 | 16316 |
| Dutch roll | 1092 | 4576 | 47 | 16 | 16316 |
| Roll | 2 | 5729 | 0 | 0 | 16316 |
| Spiral | 349 | 4492 | 320 | 570 | 16316 |
| Coupled roll spiral | 5731 | 0 | 0 | 0 | 16316 |

### Descriptor percentiles

| Descriptor | Finite | Unavailable | P5 | P25 | P50 | P75 | P95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static margin at 16 m/s (MAC fraction) | 7,106 | 243 | -1.5924 | -0.53711 | -0.15466 | 0.10262 | 1.0282 |
| Maximum L/D | 7,106 | 243 | 12.532 | 16.099 | 18.736 | 20.954 | 24.065 |
| Stall speed (m/s) | 7,001 | 348 | 6.1044 | 6.6018 | 7.2722 | 9.3239 | 17.745 |
| Maximum level speed (m/s) | 870 | 6,479 | 14.013 | 22.494 | 23.856 | 30.136 | 30.681 |
| Best climb rate (m/s) | 7,001 | 348 | -1.6596 | -0.86575 | -0.56327 | 11.375 | 18.665 |
| Sustained turn rate (rad/s) | 2,634 | 4,715 | 1.1969 | 2.4827 | 3.4138 | 3.7682 | 4.1138 |
| Endurance (s) | 2,755 | 4,594 | 7620.6 | 10917 | 13489 | 18235 | 25192 |
| Best endurance speed (m/s) | 2,755 | 4,594 | 8 | 9 | 9 | 10 | 12 |

### Top 20 Tier 1 passes by Endurance (s)

| Design hash | Layout | Endurance (s) | Maximum L/D |
| --- | --- | --- | --- |
| 8a006ad033209fe0 | conventional | 29793 | 14.781 |
| 00d4e109598f7d79 | conventional | 29247 | 22.557 |
| 0ef5a970cde15cb7 | conventional | 27744 | 23.717 |
| 4c74ed7aa48bd277 | conventional | 26880 | 22.959 |
| 4d80cf48c0ab1cd7 | conventional | 26817 | 22.949 |
| d48db344c5cff864 | conventional | 26728 | 22.771 |
| 1c01e963ca6cb7a9 | conventional | 26705 | 22.8 |
| 4b0dd8825afa551e | conventional | 26622 | 22.763 |
| 75bd0feb96c11392 | conventional | 26616 | 22.698 |
| f761f4fbb4fc81ef | conventional | 26505 | 22.656 |
| 9508ff3890f79c31 | conventional | 26492 | 22.88 |
| b352a96c8b1ea1c1 | conventional | 26475 | 22.585 |
| 69ad43eea58ba4f6 | conventional | 26426 | 23.274 |
| 13476a6dd9a9a1d0 | conventional | 26395 | 22.835 |
| d2a0ef9ab6c7f583 | conventional | 26380 | 22.599 |
| 25a534f024479c53 | conventional | 26316 | 22.896 |
| b742ee11919d46d6 | conventional | 26293 | 22.814 |
| 1a5cb244bcb94c1f | conventional | 26260 | 23.03 |
| c349c265fdcb7924 | conventional | 26175 | 23.229 |
| 0461e9467d0932a6 | conventional | 26171 | 23.084 |

### Top 20 Tier 1 passes by Maximum L/D

| Design hash | Layout | Endurance (s) | Maximum L/D |
| --- | --- | --- | --- |
| 0ef5a970cde15cb7 | conventional | 27744 | 23.717 |
| 7ba133e74abb48c5 | conventional | 25814 | 23.627 |
| 65bf2b8555e66193 | twin-fin | 12602 | 23.564 |
| 1d6f3478f920beaf | tandem | 22464 | 23.499 |
| 69ad43eea58ba4f6 | conventional | 26426 | 23.274 |
| c349c265fdcb7924 | conventional | 26175 | 23.229 |
| d25133eff030552e | conventional | 25983 | 23.168 |
| 0461e9467d0932a6 | conventional | 26171 | 23.084 |
| 1a5cb244bcb94c1f | conventional | 26260 | 23.03 |
| 1278565dd1a442f6 | conventional | 25788 | 23.029 |
| 39e4f0544d44f6a5 | conventional | 25315 | 23 |
| 9455c5e9b5dc2c90 | conventional | 26001 | 22.97 |
| b57b9be2996f2c73 | conventional | 15990 | 22.962 |
| 4c74ed7aa48bd277 | conventional | 26880 | 22.959 |
| 4d80cf48c0ab1cd7 | conventional | 26817 | 22.949 |
| 25a534f024479c53 | conventional | 26316 | 22.896 |
| 9508ff3890f79c31 | conventional | 26492 | 22.88 |
| 13476a6dd9a9a1d0 | conventional | 26395 | 22.835 |
| db041e8ca47d550d | conventional | 25796 | 22.828 |
| b742ee11919d46d6 | conventional | 26293 | 22.814 |

## Truth versus surrogate agreement

Pairing uses the design hash. Tier 1 agreement uses designs evaluated by both sources. The sources can have different covered speed intervals. Tier 2 compares corresponding low, middle and high trim slots with a converged solution in both decks. Their absolute airspeeds can differ when the envelopes differ.

| Label | Pairs | Matches | Agreement | Truth only known | Surrogate only known |
| --- | --- | --- | --- | --- | --- |
| Tier 1 flyable | 7,106 | 7,035 | 99.0% | 0 | 0 |
| Tier 1 evaluated | 7,349 | 7,349 | 100.0% | 0 | 0 |
| Linear Tier 1 candidate | 7,106 | 6,853 | 96.4% | 0 | 0 |
| Full envelope covered | 7,106 | 7,066 | 99.4% | 0 | 0 |
| Trim at all speeds | 7,106 | 6,848 | 96.4% | 0 | 0 |
| Controllable at all trim speeds | 969 | 936 | 96.6% | 188 | 70 |
| Actuator response at all trim speeds | 969 | 960 | 99.1% | 188 | 70 |
| Servo transit rates known | 7,349 | 7,349 | 100.0% | 0 | 0 |
| LQR solved at all trim speeds | 925 | 925 | 100.0% | 195 | 58 |
| Closed-loop step passed at all trim speeds | 925 | 900 | 97.3% | 195 | 58 |
| Maximum level speed right-censored | 7,106 | 7,097 | 99.9% | 0 | 0 |
| Tier 1 envelope censored by speed grid | 7,106 | 6,985 | 98.3% | 0 | 0 |
| Tier 2 overall | 5,018 | 4,098 | 81.7% | 713 | 402 |
| Tier 2 short period | 5,018 | 4,069 | 81.1% | 713 | 402 |
| Tier 2 dutch roll | 5,018 | 4,781 | 95.3% | 713 | 402 |
| Tier 2 roll | 5,018 | 5,018 | 100.0% | 713 | 402 |
| Tier 2 spiral | 5,018 | 4,314 | 86.0% | 713 | 402 |
| Tier 2 coupled roll spiral | 5,018 | 5,018 | 100.0% | 713 | 402 |

Paired trim slots differ in speed by a median of 0.024444 m/s and a P95 of 0.20248 m/s.

### Tier 1 outcome counts

| Truth / surrogate | Pass | Fail | Unevaluated |
| --- | --- | --- | --- |
| Pass | 175 | 37 | 0 |
| Fail | 34 | 6860 | 0 |
| Unevaluated | 0 | 0 | 243 |

Errors are surrogate minus truth. Maximum level speed errors use two finite, uncensored estimates. The censoring agreement is reported above.

| Descriptor | Pairs | Truth finite | Surrogate finite | Bias | RMSE | Median abs. error | P95 abs. error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static margin at 16 m/s (MAC fraction) | 7,106 | 7,106 | 7,106 | -0.068819 | 4.1784 | 0.013637 | 0.20322 |
| Maximum L/D | 7,106 | 7,106 | 7,106 | -0.38943 | 0.80803 | 0.42916 | 1.704 |
| Stall speed (m/s) | 6,995 | 7,001 | 6,999 | 0.04208 | 0.36425 | 0.13499 | 0.74919 |
| Maximum level speed (m/s) | 866 | 870 | 883 | -0.23195 | 0.65487 | 0.1282 | 1.4542 |
| Best climb rate (m/s) | 6,995 | 7,001 | 6,999 | 0.015271 | 0.19887 | 0.055487 | 0.25412 |
| Sustained turn rate (rad/s) | 2,622 | 2,634 | 2,626 | 0.0064851 | 0.14189 | 0.044211 | 0.28558 |
| Endurance (s) | 2,752 | 2,755 | 2,761 | 110.83 | 501.3 | 138.34 | 910.15 |
| Best endurance speed (m/s) | 2,752 | 2,755 | 2,761 | -0.24891 | 0.64784 | 0 | 1 |

### Paired maximum L/D error distribution

The surrogate underpredicted 5,476 of 7,106 paired designs. Relative errors use pairs with positive truth L/D.

| Maximum L/D error | Pairs | P5 | P25 | P50 | P75 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Signed error | 7,106 | -1.6504 | -0.73615 | -0.32303 | -0.028913 | 0.71578 |
| Absolute error | 7,106 | 0.037363 | 0.19772 | 0.42916 | 0.84048 | 1.704 |
| Signed relative error (%) | 7,106 | -8.5512 | -3.9903 | -1.7132 | -0.15724 | 4.6746 |

