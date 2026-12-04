# Top design truth check

Of 190,112 input profiles, 2,468 pass the original surrogate Tier 1 check. The top 100 finite scores per metric overlap by 47 designs. The union contains **153** designs (115 indexed, 38 fresh) with **103 truth Tier 1 passes**, 50 failures and 0 unevaluated.

All rank comparisons use only this regenerated union. Truth rank (all) includes any finite truth descriptor. Truth Tier 1 rank (cohort) uses the original top cohort for that metric. Truth Tier 1 rank (union) includes qualifying designs selected by either metric. A dash indicates no applicable rank. Ties use the design hash.

Errors use the original surrogate minus truth, with finite pairs as the denominator. Maximum L/D and stall use the neutral-control polar. A stall below the grid uses the lift at the lowest aero knot. Static margin is compared in percentage points of mean aerodynamic chord, at the central aero knot. Each deck solves battery placement with its own neutral point.

Profile Tier 1 uses the baseline's covered speed interval and the closed-loop step test. The pack and balance screen in the tables requires battery fit, target balance, MTOW, structural and powertrain compatibility. Profile Tier 1 can pass on a deck whose mass model places an oversized battery at the bay midpoint.

The checkpoint flags OOD when normalized ensemble spread exceeds 0.14593 or geometry distance exceeds 1.842. Both thresholds are validation P95 values from `surrogate/train.py`. The outlier tables show the original surrogate uncertainty and low-Reynolds warnings from the truth generator. Distance is averaged over the five nearest normalized-geometry landmarks. Ensemble spread describes disagreement in table coefficients.

## Do the 14-hour results survive?

Designs with a nominal polar estimate of at least 14 h in the union number 1 on the surrogate and 1 on truth. Among the truth designs at that duration, 0 pass Tier 1 and 0 pass both Tier 1 and the existing build checks.

| Screen | Highest-endurance hash | Truth polar hours |
| --- | --- | --- |
| Truth polar | 2b597ea76c757a35 | 14.69 |
| Truth Tier 1 | 658310afcc967765 | 13.18 |
| Truth Tier 1 plus pack and balance screen | d4e4670a2e9b26d4 | 11.85 |

The envelope descriptor divides nominal catalogue Wh by terminal electrical power required by the neutral-control, zero-sideslip polar. It omits moment balance, the stall-margin requirement and hotel loads, and uses a fixed nominal battery voltage. The powertrain map includes resistance and voltage cutoffs at that operating voltage. The duration uses the full nominal energy without a discharge/SOC curve, reserve, or a thermal mission model. Real loiter time needs those inputs and flight validation.

The trim probe uses the existing constrained solver at the truth polar optimum and the existing envelope speed sweep plus the endpoints of the profile's test interval. It reports the best converged positive-power equilibrium inside that interval. Trim-only hours still use the full nominal battery energy and can describe a design that failed Tier 1 or battery packaging.

| Hash | Original endurance rank | Catalogue cell | Pack | Nominal Wh | Surrogate h | Truth polar h | Truth polar W | Truth polar m/s | Low Tier 1 m/s | Trimmed h at polar speed | Best trim m/s in interval | Best trim h in interval | Truth Tier 1 | Pack fits | Target balance | OOD | Low Re | Failed checks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2b597ea76c757a35 | 1 | Molicel INR-21700-P42A | 5S8P | 604.8 | 14.03 | 14.69 | 41.2 | 10 | 10.58 | 6.89 | 11 | 12.03 | Fail | no | no | no | yes | trim |
| 658310afcc967765 | 2 | Molicel INR-21700-P45B | 10S8P | 1296.0 | 13.29 | 13.18 | 98.3 | 19 | 19.53 | 10.41 | 22 | 11.40 | Pass | no | no | no | no | — |
| 3f411f7c4bf9d2d8 | 3 | Molicel INR-21700-P45B | 4S8P | 518.4 | 12.64 | 13.57 | 38.2 | 11 | 12.67 | — | 19 | 5.35 | Fail | no | no | no | yes | trim |
| d4e4670a2e9b26d4 | 4 | Molicel INR-21700-P45B | 10S7P | 1134.0 | 12.38 | 11.85 | 95.7 | 12 | 12.84 | 11.98 | 12.84 | 11.27 | Pass | yes | yes | no | yes | — |
| 4736ce04a82ac6ff | 5 | Molicel INR-21700-P45B | 6S7P | 680.4 | 11.68 | 11.27 | 60.3 | 12 | 12.56 | 10.23 | 12.56 | 10.41 | Pass | no | no | no | no | — |

- `2b597ea76c757a35` has truth polar endurance 14.69 h, Tier 1 fail, pack fit no, and target balance no. Truth trim failed at 30.40 m/s.

A failed trim probe records the solver outcome at the requested speed and tolerances. A below-margin equilibrium can still produce a trim-only duration. [Endurance implementation](../../../runtime/envelope.py) · [Component catalogue](../../../analytic/parts.json)

## Selection by endurance

Truth Tier 1 **67/100 pass**, 33 fail, 0 unevaluated. 19 also pass the pack, target balance, MTOW, structure and powertrain checks. The optimum endurance speed equals the 8 m/s table floor for 0/100 original and 1/100 truth profiles.

The stall crossing falls outside the speed grid for 9/100 original and 12/100 truth profiles.

Original surrogate OOD is flagged on 2/100 designs (0 unknown), including 0/67 truth passes. 66 truth passes with a finite ranking score have a censored or guarded test envelope.

Counts of failed checks can overlap. trim 31, step 1, controllability 1.

### Paired descriptor error

| Descriptor | Finite pairs | Bias | RMSE | Median absolute error | P95 absolute error |
| --- | --- | --- | --- | --- | --- |
| Endurance (s) | 100 | 414.6 | 1410 | 748.3 | 2979 |
| Maximum L/D | 100 | -0.4105 | 0.8233 | 0.3421 | 1.923 |
| Stall speed (m/s) | 100 | 0.08284 | 0.2471 | 0.1191 | 0.53 |
| Static margin at 16 m/s (% MAC) | 100 | -0.6329 | 6.073 | 1.015 | 12.92 |

### Original top 20 on truth tables

8/20 of the original top designs retain Tier 1. 8/20 appear in the truth Tier 1 top 20 of the verified union.

| Original rank | Hash | Layout | Surrogate | Truth | Truth Tier 1 | Truth rank (all) | Truth Tier 1 rank (cohort) | Truth Tier 1 rank (union) | Failed checks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2b597ea76c757a35 | twin-fin | 50,520 | 52,899 | Fail | 1 | — | — | trim |
| 2 | 658310afcc967765 | tailless | 47,847 | 47,465 | Pass | 3 | 1 | 1 | — |
| 3 | 3f411f7c4bf9d2d8 | conventional | 45,499 | 48,836 | Fail | 2 | — | — | trim |
| 4 | d4e4670a2e9b26d4 | conventional | 44,561 | 42,667 | Pass | 4 | 2 | 2 | — |
| 5 | 4736ce04a82ac6ff | conventional | 42,044 | 40,590 | Pass | 6 | 3 | 3 | — |
| 6 | 8d4a6334d4891fed | v-tail | 39,564 | 41,960 | Fail | 5 | — | — | trim |
| 7 | 07cad8704af11510 | conventional | 39,194 | 39,003 | Fail | 7 | — | — | trim |
| 8 | c9b8deee3d3fc0b1 | tailless | 38,075 | 38,080 | Pass | 11 | 6 | 6 | — |
| 9 | 94e5b877de0ebcfb | twin-fin | 38,032 | 38,840 | Pass | 8 | 4 | 4 | — |
| 10 | e19bdac2cb002d8e | tailless | 37,672 | 35,046 | Fail | 18 | — | — | trim |
| 11 | 03a526cbc36f83f3 | twin-fin | 37,541 | 38,451 | Pass | 9 | 5 | 5 | — |
| 12 | 9fc0bd2c82ed74a1 | v-tail | 37,361 | 38,226 | Fail | 10 | — | — | trim |
| 13 | af919eeabd4165dd | v-tail | 36,776 | 38,013 | Fail | 12 | — | — | trim |
| 14 | 77b95d61985bca9b | v-tail | 36,646 | 35,094 | Fail | 17 | — | — | trim |
| 15 | b98305a11e4598be | tandem | 36,419 | 36,126 | Fail | 13 | — | — | trim |
| 16 | 630243ebec8481da | conventional | 35,102 | 33,834 | Pass | 21 | 9 | 9 | — |
| 17 | e5310b71b6d7756e | conventional | 34,731 | 36,072 | Fail | 14 | — | — | trim |
| 18 | 36fa6e5ce6b2d5dc | conventional | 33,622 | 34,378 | Pass | 20 | 8 | 8 | — |
| 19 | 112c274aaaeb7d33 | tailless | 33,522 | 29,269 | Fail | 32 | — | — | trim |
| 20 | 79f1c43641573a3b | tailless | 33,488 | 31,165 | Fail | 24 | — | — | trim |

### Truth Tier 1 top 20 of the verified union

| Truth rank | Hash | Layout | Truth | Original surrogate | Original cohort rank | Pack and balance screen | OOD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 658310afcc967765 | tailless | 47,465 | 47,847 | 2 | no | no |
| 2 | d4e4670a2e9b26d4 | conventional | 42,667 | 44,561 | 4 | yes | no |
| 3 | 4736ce04a82ac6ff | conventional | 40,590 | 42,044 | 5 | no | no |
| 4 | 94e5b877de0ebcfb | twin-fin | 38,840 | 38,032 | 9 | no | no |
| 5 | 03a526cbc36f83f3 | twin-fin | 38,451 | 37,541 | 11 | no | no |
| 6 | c9b8deee3d3fc0b1 | tailless | 38,080 | 38,075 | 8 | no | no |
| 7 | bb8329ef8a7affb2 | twin-fin | 35,618 | 32,658 | 23 | no | no |
| 8 | 36fa6e5ce6b2d5dc | conventional | 34,378 | 33,622 | 18 | no | no |
| 9 | 630243ebec8481da | conventional | 33,834 | 35,102 | 16 | no | no |
| 10 | 43b758ff137507c1 | v-tail | 31,002 | 33,288 | 21 | no | no |
| 11 | d591b078b45a51e5 | v-tail | 30,071 | 29,021 | 35 | yes | no |
| 12 | f637c2c2fb49a47a | twin-fin | 29,977 | 29,414 | 34 | no | no |
| 13 | 5232dd70f6ec1cf3 | v-tail | 29,928 | 28,602 | 41 | yes | no |
| 14 | 8a006ad033209fe0 | conventional | 29,793 | 31,885 | 27 | no | no |
| 15 | 00d4e109598f7d79 | conventional | 29,247 | 28,224 | 48 | no | no |
| 16 | 3623d37994a43380 | twin-fin | 29,138 | 28,518 | 44 | no | no |
| 17 | c456512ca4736415 | conventional | 28,440 | 28,892 | 36 | no | no |
| 18 | f8e7d949938aa213 | conventional | 28,214 | 28,699 | 38 | no | no |
| 19 | 6cd973a2e290caea | twin-fin | 28,145 | 28,493 | 45 | yes | no |
| 20 | 1b22ec551e8abf69 | conventional | 28,067 | 28,822 | 37 | yes | no |

### Largest paired errors and uncertainty

| Descriptor | Hash | Original rank | Truth Tier 1 | Surrogate | Truth | Error | OOD | Spread | Distance | Low Re |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Endurance (s) | 112c274aaaeb7d33 | 19 | Fail | 3.352e+04 | 2.927e+04 | +4253 | no | 0.04804 | 1.465 | no |
| Endurance (s) | 19778130fc7c6a91 | 22 | Fail | 3.304e+04 | 2.881e+04 | +4228 | no | 0.05356 | 1.753 | yes |
| Endurance (s) | 51db86a448e86410 | 28 | Pass | 3.143e+04 | 2.728e+04 | +4155 | no | 0.09775 | 1.791 | no |
| Endurance (s) | b7451f09692e4631 | 32 | Pass | 3.012e+04 | 2.601e+04 | +4116 | no | 0.05254 | 1.566 | no |
| Endurance (s) | 3f411f7c4bf9d2d8 | 3 | Fail | 4.55e+04 | 4.884e+04 | -3337 | no | 0.07748 | 1.569 | yes |
| Maximum L/D | 8a396d785f91f93e | 33 | Fail | 23.08 | 25.71 | -2.631 | yes | 0.1539 | 1.842 | yes |
| Maximum L/D | af919eeabd4165dd | 13 | Fail | 24.43 | 26.97 | -2.534 | no | 0.05174 | 1.765 | yes |
| Maximum L/D | 2b597ea76c757a35 | 1 | Fail | 26.2 | 28.63 | -2.431 | no | 0.06324 | 1.763 | yes |
| Maximum L/D | 07cad8704af11510 | 7 | Fail | 24.1 | 26.26 | -2.165 | no | 0.05051 | 1.554 | no |
| Maximum L/D | c9b8deee3d3fc0b1 | 8 | Pass | 24.25 | 26.39 | -2.142 | no | 0.05054 | 1.625 | no |
| Stall speed (m/s) | e19bdac2cb002d8e | 10 | Fail | 9.099 | 10.06 | -0.9619 | no | 0.1244 | 1.802 | no |
| Stall speed (m/s) | 03a526cbc36f83f3 | 11 | Pass | 15.32 | 14.66 | +0.6656 | no | 0.1457 | 1.73 | yes |
| Stall speed (m/s) | f637c2c2fb49a47a | 34 | Pass | 15.65 | 15 | +0.6467 | no | 0.07591 | 1.603 | yes |
| Stall speed (m/s) | 91dbc2bca15fad97 | 65 | Pass | 10.29 | 10.91 | -0.6215 | no | 0.1022 | 1.64 | no |
| Stall speed (m/s) | 658310afcc967765 | 2 | Pass | 15.6 | 15.02 | +0.5786 | no | 0.04809 | 1.511 | no |
| Static margin at 16 m/s (% MAC) | bb8329ef8a7affb2 | 23 | Pass | 17.04 | 52.48 | -35.44 | no | 0.09118 | 1.623 | yes |
| Static margin at 16 m/s (% MAC) | 79f1c43641573a3b | 20 | Fail | 194 | 167.3 | +26.66 | no | 0.09397 | 1.728 | no |
| Static margin at 16 m/s (% MAC) | 00d4e109598f7d79 | 48 | Pass | -19.35 | -1.046 | -18.3 | no | 0.059 | 1.692 | no |
| Static margin at 16 m/s (% MAC) | 8a396d785f91f93e | 33 | Fail | 111.1 | 94.44 | +16.68 | yes | 0.1539 | 1.842 | yes |
| Static margin at 16 m/s (% MAC) | e5310b71b6d7756e | 17 | Fail | -37.53 | -22.72 | -14.81 | no | 0.052 | 1.465 | no |

## Selection by maximum L/D

Truth Tier 1 **69/100 pass**, 31 fail, 0 unevaluated. 23 also pass the pack, target balance, MTOW, structure and powertrain checks. The optimum endurance speed equals the 8 m/s table floor for 16/100 original and 4/100 truth profiles.

The stall crossing falls outside the speed grid for 30/100 original and 31/100 truth profiles.

Original surrogate OOD is flagged on 3/100 designs (0 unknown), including 0/69 truth passes. 62 truth passes with a finite ranking score have a censored or guarded test envelope.

Counts of failed checks can overlap. trim 27, step 4.

### Paired descriptor error

| Descriptor | Finite pairs | Bias | RMSE | Median absolute error | P95 absolute error |
| --- | --- | --- | --- | --- | --- |
| Endurance (s) | 100 | 244.3 | 897.5 | 458.7 | 2080 |
| Maximum L/D | 100 | -0.3293 | 0.8198 | 0.2588 | 2.166 |
| Stall speed (m/s) | 100 | 0.08958 | 0.2293 | 0.1263 | 0.4669 |
| Static margin at 16 m/s (% MAC) | 100 | -0.516 | 5.272 | 0.9233 | 9.044 |

### Original top 20 on truth tables

5/20 of the original top designs retain Tier 1. 5/20 appear in the truth Tier 1 top 20 of the verified union.

| Original rank | Hash | Layout | Surrogate | Truth | Truth Tier 1 | Truth rank (all) | Truth Tier 1 rank (cohort) | Truth Tier 1 rank (union) | Failed checks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 9fb484480aef2aab | v-tail | 30.720 | 32.376 | Fail | 1 | — | — | trim |
| 2 | 3dd611d3d88baa6b | tailless | 29.309 | 28.172 | Fail | 4 | — | — | step |
| 3 | 5b3711edb6245219 | v-tail | 28.785 | 29.460 | Fail | 2 | — | — | trim |
| 4 | 4f1c6d389ec0b5db | v-tail | 27.966 | 27.754 | Pass | 7 | 2 | 2 | — |
| 5 | e754f85b277b8f0b | v-tail | 27.753 | 28.047 | Pass | 6 | 1 | 1 | — |
| 6 | 9fc0bd2c82ed74a1 | v-tail | 26.785 | 28.128 | Fail | 5 | — | — | trim |
| 7 | 3f411f7c4bf9d2d8 | conventional | 26.431 | 27.624 | Fail | 9 | — | — | trim |
| 8 | 23e5d864f6782a00 | tailless | 26.359 | 27.683 | Fail | 8 | — | — | trim |
| 9 | a94c3c2f0d57eba6 | v-tail | 26.327 | 27.123 | Fail | 11 | — | — | trim |
| 10 | 5288e11ca3330d4a | tailless | 26.265 | 27.133 | Fail | 10 | — | — | trim |
| 11 | 2b597ea76c757a35 | twin-fin | 26.196 | 28.627 | Fail | 3 | — | — | trim |
| 12 | 237904719c69e41b | tailless | 25.968 | 25.346 | Fail | 19 | — | — | trim |
| 13 | 3ba6c686ab46e6c9 | v-tail | 25.559 | 25.195 | Pass | 23 | 8 | 8 | — |
| 14 | 1baf0c18f25ba254 | tailless | 25.430 | 26.771 | Pass | 13 | 3 | 3 | — |
| 15 | e19bdac2cb002d8e | tailless | 25.333 | 24.280 | Fail | 29 | — | — | trim |
| 16 | 035e129617a61b18 | conventional | 25.303 | 24.739 | Fail | 27 | — | — | trim |
| 17 | 1ca0460f2f03d5ca | tailless | 25.286 | 25.318 | Pass | 21 | 7 | 7 | — |
| 18 | db0db9cc6a0154fc | twin-fin | 25.233 | 25.334 | Fail | 20 | — | — | trim |
| 19 | 4a0fe898345452bd | conventional | 25.148 | 25.114 | Fail | 25 | — | — | trim |
| 20 | 0c191cb3b048352b | conventional | 24.920 | 24.920 | Fail | 26 | — | — | step |

### Truth Tier 1 top 20 of the verified union

| Truth rank | Hash | Layout | Truth | Original surrogate | Original cohort rank | Pack and balance screen | OOD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | e754f85b277b8f0b | v-tail | 28.047 | 27.753 | 5 | yes | no |
| 2 | 4f1c6d389ec0b5db | v-tail | 27.754 | 27.966 | 4 | yes | no |
| 3 | 1baf0c18f25ba254 | tailless | 26.771 | 25.430 | 14 | no | no |
| 4 | c9b8deee3d3fc0b1 | tailless | 26.392 | 24.250 | 26 | no | no |
| 5 | 8f694b9db70f1c05 | tailless | 26.194 | 23.164 | 81 | no | no |
| 6 | d287d578c3e3bc75 | conventional | 25.669 | 24.851 | 21 | no | no |
| 7 | 1ca0460f2f03d5ca | tailless | 25.318 | 25.286 | 17 | no | no |
| 8 | 3ba6c686ab46e6c9 | v-tail | 25.195 | 25.559 | 13 | no | no |
| 9 | 658310afcc967765 | tailless | 24.301 | 23.311 | 70 | no | no |
| 10 | 42af9846d7a98118 | v-tail | 24.274 | 24.658 | 23 | yes | no |
| 11 | c456512ca4736415 | conventional | 24.199 | 23.756 | 41 | no | no |
| 12 | 6cd973a2e290caea | twin-fin | 24.198 | 24.801 | 22 | yes | no |
| 13 | 2f805f12102c3ce0 | v-tail | 24.162 | 23.149 | 84 | no | no |
| 14 | 1b22ec551e8abf69 | conventional | 24.096 | 23.885 | 35 | yes | no |
| 15 | 94e5b877de0ebcfb | twin-fin | 24.060 | 23.193 | 77 | no | no |
| 16 | a9c7938ea7d181ba | conventional | 23.949 | 23.934 | 34 | yes | no |
| 17 | f8e7d949938aa213 | conventional | 23.904 | 23.782 | 40 | no | no |
| 18 | fa09fe693d8d4423 | conventional | 23.903 | 23.793 | 38 | no | no |
| 19 | 730d329baf15aee9 | conventional | 23.896 | 23.938 | 32 | no | no |
| 20 | b1eb94c12819bd33 | twin-fin | 23.889 | 23.383 | 61 | yes | no |

### Largest paired errors and uncertainty

| Descriptor | Hash | Original rank | Truth Tier 1 | Surrogate | Truth | Error | OOD | Spread | Distance | Low Re |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Endurance (s) | 3f411f7c4bf9d2d8 | 7 | Fail | 4.55e+04 | 4.884e+04 | -3337 | no | 0.07748 | 1.569 | yes |
| Endurance (s) | e19bdac2cb002d8e | 15 | Fail | 3.767e+04 | 3.505e+04 | +2625 | no | 0.1244 | 1.802 | no |
| Endurance (s) | 5b3711edb6245219 | 3 | Fail | 3.254e+04 | 3.51e+04 | -2563 | no | 0.08004 | 1.606 | yes |
| Endurance (s) | 23e5d864f6782a00 | 8 | Fail | 3.224e+04 | 3.478e+04 | -2549 | no | 0.04673 | 1.535 | no |
| Endurance (s) | 2b597ea76c757a35 | 11 | Fail | 5.052e+04 | 5.29e+04 | -2379 | no | 0.06324 | 1.763 | yes |
| Maximum L/D | 8f694b9db70f1c05 | 81 | Pass | 23.16 | 26.19 | -3.03 | no | 0.04965 | 1.84 | no |
| Maximum L/D | 8a396d785f91f93e | 93 | Fail | 23.08 | 25.71 | -2.631 | yes | 0.1539 | 1.842 | yes |
| Maximum L/D | af919eeabd4165dd | 24 | Fail | 24.43 | 26.97 | -2.534 | no | 0.05174 | 1.765 | yes |
| Maximum L/D | 2b597ea76c757a35 | 11 | Fail | 26.2 | 28.63 | -2.431 | no | 0.06324 | 1.763 | yes |
| Maximum L/D | 604ee55490582809 | 31 | Fail | 24 | 21.83 | +2.172 | no | 0.05049 | 1.611 | yes |
| Stall speed (m/s) | e19bdac2cb002d8e | 15 | Fail | 9.099 | 10.06 | -0.9619 | no | 0.1244 | 1.802 | no |
| Stall speed (m/s) | 604ee55490582809 | 31 | Fail | 7.56 | 8.411 | -0.851 | no | 0.05049 | 1.611 | yes |
| Stall speed (m/s) | 658310afcc967765 | 70 | Pass | 15.6 | 15.02 | +0.5786 | no | 0.04809 | 1.511 | no |
| Stall speed (m/s) | 3f411f7c4bf9d2d8 | 7 | Fail | 10.27 | 9.746 | +0.5275 | no | 0.07748 | 1.569 | yes |
| Stall speed (m/s) | 9fb484480aef2aab | 1 | Fail | 6.56 | 6.075 | +0.4851 | no | 0.09132 | 1.566 | yes |
| Static margin at 16 m/s (% MAC) | 1ca0460f2f03d5ca | 17 | Pass | 76.99 | 112.9 | -35.92 | no | 0.08384 | 1.668 | yes |
| Static margin at 16 m/s (% MAC) | 8a396d785f91f93e | 93 | Fail | 111.1 | 94.44 | +16.68 | yes | 0.1539 | 1.842 | yes |
| Static margin at 16 m/s (% MAC) | 347328211b5b7578 | 29 | Fail | 3.213 | 19.54 | -16.32 | no | 0.08942 | 1.701 | no |
| Static margin at 16 m/s (% MAC) | 035e129617a61b18 | 16 | Fail | -97.32 | -87.19 | -10.13 | no | 0.09884 | 1.63 | no |
| Static margin at 16 m/s (% MAC) | 9fb484480aef2aab | 1 | Fail | 83.2 | 92.38 | -9.184 | no | 0.09132 | 1.566 | yes |

## Provenance and limitations

Base commit `fa60539142650ef38d1722c9b127b94d49f65bc7`. Generator `0.1`, O7 source hash `9de03a83ef440ba7e41a5e34389f40158561770bbd62fad08fb2cd6438db3e78`, raw queue SHA-256 `9029920c68c0b21ebd49dcf0108255e479f32f8e4c442d459ad35e1495b2d700`.

Original ranking `data/profiles/bulk1-plus-100k-fresh-surrogate.parquet`, SHA-256 `4ba1e1d9b0a358219b1d0ba65ea6476a4760145948994b16dfe6e1ee11345395`.

Checkpoint `data/bulk1/production-drag.pt`, SHA-256 `92f57c1c58da64ff69566da09e95ea82da4b916353e54796e533fa77536c977e`.

Truth run `data/top-verify`. Paired profiles `data/top-verify/paired.parquet`.

The surrogate rerun changed 0 Tier 1 decisions in the union. Maximum absolute original-to-rerun descriptor differences were Endurance (s) 4.254, Maximum L/D 0, Stall speed (m/s) 1.907e-06, Static margin at 16 m/s (% MAC) 0.0001162.

153/153 truth profiles are numerically valid, 8/153 pass full-grid generator sanity, and 134/153 pass with the M1 attached-alpha criterion, against the 99% M1 threshold. 38/153 decks trigger the low-Reynolds warning at the lowest aero knot. All generated rows remain in the comparison. AeroBuildup is the reference model and has known flight-validation discrepancies, including clean-airframe drag. [Anchor review](../m0_gate_review.md)

Full-grid generator sanity failures by check were aileron sign 1, smoothness 145.

Fresh Sobol seed `20261205`, payload 0.0 kg at 0.0 m aft of the nose.

Truth generation took 28.19 s across the recorded shard runs with worker counts 32. The adjacent paired summary records profile time and the profiler flags.

## Reproduce the report

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.verify_top report --profiles data/profiles/bulk1-plus-100k-fresh-surrogate.parquet --paired data/top-verify/paired.parquet --data data/top-verify --checkpoint data/bulk1/production-drag.pt --out aerodeck/validate/reports/production_v2/top_designs_truth_check.md --device cuda`
