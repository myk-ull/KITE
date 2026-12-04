# Control-power sign breakdown

Analysis base commit `unavailable in this checkout`.
Analysis module SHA-256 `4bb7d7c354fe6c61d01569178e87bc7658cef483acd3056af8e7c16f80d530b8`.
Checkpoint base commit `unavailable in this checkout`.
Checkpoint SHA-256 `92f57c1c58da64ff69566da09e95ea82da4b916353e54796e533fa77536c977e`.

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.control_breakdown --data data/bulk1 --checkpoint data/bulk1/production-drag.pt --device cuda --output /home/aether/control_sign_breakdown.md`

Acceptance calls `surrogate.loss.derived` at interpolated α = 0°. Its centered difference uses the first nonzero ± normalized deflection knots at β = 0. Each present truth channel contributes one sign comparison per A.2 table speed. Power is per unit normalized deflection. A.2 alpha knots use the same deflection secant directly.
All cutoffs use 10% of a median absolute truth power within each split and channel at α = 0°. The point cutoff pools eligible design-speed points. For the design cutoff, take each design's median over its speeds first. Designs strictly above 10% of the resulting cohort median contribute all speeds to the design-filtered agreement. The breakdown cells show misses / eligible points and miss rate. The overview shows matches.
Geometry and spread cuts use pooled design quartiles. Fin area sums all fins. Rudder span is the fraction of fin span covered. The signed fin volume proxy uses total fin area times the aft arm from the geometric reference to the area-weighted fin quarter-chord, divided by wing area × span. The ensemble OOD flag and spread are the checkpoint's whole-deck outputs.
The cuts overlap across dimensions. These associations do not identify causes on their own.
Corpus has 90,112 finite unique designs. Design limit per split = None.

## Acceptance and meaningful-power agreement

| Split | Power | Designs with control | Matched / points | Designs with ≥1 miss | Point median | Agreement above point cutoff | Design median | Retained designs | Agreement on retained designs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test_random | vertical/Cn | 4,270 | 12,257/12,810 (95.68%) | 210 | 0.041086 | 11,826/12,010 (98.47%) | 0.041504 | 4,011 | 11,840/12,033 (98.40%) |
| test_random | second_sym/Cm | 4,210 | 11,241/12,630 (89.00%) | 554 | 0.77979 | 10,260/10,523 (97.50%) | 0.79835 | 3,515 | 10,273/10,545 (97.42%) |
| test_canard | vertical/Cn | 5,659 | 13,754/16,977 (81.02%) | 1,173 | 0.028839 | 13,203/15,417 (85.64%) | 0.028854 | 5,155 | 13,209/15,465 (85.41%) |
| test_canard | second_sym/Cm | 9,765 | 25,870/29,295 (88.31%) | 1,484 | 0.79443 | 21,364/24,190 (88.32%) | 0.80884 | 8,077 | 21,359/24,231 (88.15%) |

## Where the yaw signs diverge

### test_random

- Weak yaw power accounts for 369/553 (66.73%) of yaw misses. Its miss rate is 369/800 (46.12%). Above the cutoff the miss rate is 184/12,010 (1.53%).
- The rudder CY sign agrees on 535/553 (96.75%) of the yaw misses. Among meaningful points, aft fins miss 117/9,204 (1.27%) and wingtip fins miss 67/2,806 (2.39%). The miss rates for nonpositive and positive fin volume proxies are 35/129 (27.13%) and 149/11,881 (1.25%), respectively.
- Among meaningful points, OOD-flagged designs miss 48/1,003 (4.79%) and unflagged designs miss 136/11,007 (1.24%).

### test_canard

- Weak yaw power accounts for 1,009/3,223 (31.31%) of yaw misses. Its miss rate is 1,009/1,560 (64.68%). Above the cutoff the miss rate is 2,214/15,417 (14.36%).
- The rudder CY sign agrees on 3,129/3,223 (97.08%) of the yaw misses. Among meaningful points, aft fins miss 2,115/14,362 (14.73%) and wingtip fins miss 99/1,055 (9.38%). The miss rates for nonpositive and positive fin volume proxies are 147/433 (33.95%) and 2,067/14,984 (13.79%), respectively.
- Among meaningful points, OOD-flagged designs miss 1,444/3,199 (45.14%) and unflagged designs miss 770/12,218 (6.30%).

## test_random

7,349 designs.

### At α = 0°

| Dimension | Bin | vertical/Cn misses | second_sym/Cm misses |
|---|---|---:|---:|
| Layout | conventional | 6/2,835 (0.21%) | 417/3,972 (10.50%) |
| Layout | tailless | 393/4,527 (8.68%) | — |
| Layout | tandem | 29/1,584 (1.83%) | 27/2,157 (1.25%) |
| Layout | twin-fin | 29/1,461 (1.98%) | 188/1,479 (12.71%) |
| Layout | v-tail | 96/2,403 (4.00%) | 757/5,022 (15.07%) |
| Fin count | 0 | — | 563/4,446 (12.66%) |
| Fin count | 1 | 91/6,531 (1.39%) | 454/5,700 (7.96%) |
| Fin count | 2 | 462/6,279 (7.36%) | 372/2,484 (14.98%) |
| Fin mount | fuselage aft | 167/9,285 (1.80%) | 683/7,878 (8.67%) |
| Fin mount | no fins | — | 563/4,446 (12.66%) |
| Fin mount | wingtips | 386/3,525 (10.95%) | 143/306 (46.73%) |
| Fin cant (degrees) | ≤ 0.44603 | 181/2,853 (6.34%) | 17/1,722 (0.99%) |
| Fin cant (degrees) | > 0.44603 and ≤ 6.3062 | 129/3,333 (3.87%) | 109/1,605 (6.79%) |
| Fin cant (degrees) | > 6.3062 and ≤ 22.088 | 124/3,726 (3.33%) | 352/2,733 (12.88%) |
| Fin cant (degrees) | > 22.088 | 119/2,898 (4.11%) | 348/2,124 (16.38%) |
| Fin cant (degrees) | not applicable / missing | — | 563/4,446 (12.66%) |
| Fin / wing area | ≤ 0.088347 | 267/3,573 (7.47%) | 179/1,668 (10.73%) |
| Fin / wing area | > 0.088347 and ≤ 0.1269 | 94/3,183 (2.95%) | 216/2,355 (9.17%) |
| Fin / wing area | > 0.1269 and ≤ 0.17671 | 85/3,051 (2.79%) | 161/2,142 (7.52%) |
| Fin / wing area | > 0.17671 | 107/3,003 (3.56%) | 270/2,019 (13.37%) |
| Fin / wing area | not applicable / missing | — | 563/4,446 (12.66%) |
| Signed fin volume proxy | ≤ 0 | 64/207 (30.92%) | 14/33 (42.42%) |
| Signed fin volume proxy | > 0 and ≤ 0.015249 | 336/1,716 (19.58%) | 41/141 (29.08%) |
| Signed fin volume proxy | > 0.015249 and ≤ 0.031352 | 110/2,157 (5.10%) | 127/918 (13.83%) |
| Signed fin volume proxy | > 0.031352 and ≤ 0.053465 | 30/3,288 (0.91%) | 245/2,562 (9.56%) |
| Signed fin volume proxy | > 0.053465 | 13/5,442 (0.24%) | 399/4,530 (8.81%) |
| Signed fin volume proxy | not applicable / missing | — | 563/4,446 (12.66%) |
| Rudder chord fraction | ≤ 0.30468 | 212/3,282 (6.46%) | 186/1,791 (10.39%) |
| Rudder chord fraction | > 0.30468 and ≤ 0.32757 | 116/3,159 (3.67%) | 36/1,761 (2.04%) |
| Rudder chord fraction | > 0.32757 and ≤ 0.37321 | 108/3,081 (3.51%) | 89/1,746 (5.10%) |
| Rudder chord fraction | > 0.37321 | 117/3,288 (3.56%) | 290/1,785 (16.25%) |
| Rudder chord fraction | not applicable / missing | — | 788/5,547 (14.21%) |
| Rudder span fraction | ≤ 0.53665 | 241/3,378 (7.13%) | 258/1,749 (14.75%) |
| Rudder span fraction | > 0.53665 and ≤ 0.80503 | 86/3,246 (2.65%) | 279/1,788 (15.60%) |
| Rudder span fraction | > 0.80503 and ≤ 0.8649 | 120/3,009 (3.99%) | 37/1,755 (2.11%) |
| Rudder span fraction | > 0.8649 | 106/3,177 (3.34%) | 27/1,791 (1.51%) |
| Rudder span fraction | not applicable / missing | — | 788/5,547 (14.21%) |
| Rudder span per fin (m) | ≤ 0.13961 | 431/4,287 (10.05%) | 193/1,470 (13.13%) |
| Rudder span per fin (m) | > 0.13961 and ≤ 0.20208 | 59/3,072 (1.92%) | 92/1,722 (5.34%) |
| Rudder span per fin (m) | > 0.20208 and ≤ 0.25893 | 27/2,007 (1.35%) | 82/1,569 (5.23%) |
| Rudder span per fin (m) | > 0.25893 | 36/3,444 (1.05%) | 234/2,322 (10.08%) |
| Rudder span per fin (m) | not applicable / missing | — | 788/5,547 (14.21%) |
| Ensemble OOD flag | False | 476/11,757 (4.05%) | 1,284/11,433 (11.23%) |
| Ensemble OOD flag | True | 77/1,053 (7.31%) | 105/1,197 (8.77%) |
| Ensemble spread | ≤ 0.05155 | 292/7,770 (3.76%) | 682/6,684 (10.20%) |
| Ensemble spread | > 0.05155 and ≤ 0.072248 | 107/2,004 (5.34%) | 372/2,307 (16.12%) |
| Ensemble spread | > 0.072248 and ≤ 0.11036 | 100/1,860 (5.38%) | 228/2,028 (11.24%) |
| Ensemble spread | > 0.11036 | 54/1,176 (4.59%) | 107/1,611 (6.64%) |
| Speed | 8 m/s | 181/4,270 (4.24%) | 476/4,210 (11.31%) |
| Speed | 16 m/s | 186/4,270 (4.36%) | 469/4,210 (11.14%) |
| Speed | 32 m/s | 186/4,270 (4.36%) | 444/4,210 (10.55%) |
| Truth sign, vertical/Cn | negative | 116/259 (44.79%) | — |
| Truth sign, vertical/Cn | zero | — | — |
| Truth sign, vertical/Cn | positive | 437/12,551 (3.48%) | — |
| Truth magnitude, vertical/Cn | ≤ 0.1× median | 369/800 (46.12%) | — |
| Truth magnitude, vertical/Cn | > 0.1× to 0.5× median | 175/2,708 (6.46%) | — |
| Truth magnitude, vertical/Cn | > 0.5× to 1× median | 8/2,897 (0.28%) | — |
| Truth magnitude, vertical/Cn | > 1× to 2× median | 0/3,696 (0.00%) | — |
| Truth magnitude, vertical/Cn | > 2× median | 1/2,709 (0.04%) | — |
| Truth sign, second_sym/Cm | negative | — | 1,347/12,541 (10.74%) |
| Truth sign, second_sym/Cm | zero | — | — |
| Truth sign, second_sym/Cm | positive | — | 42/89 (47.19%) |
| Truth magnitude, second_sym/Cm | ≤ 0.1× median | — | 1,126/2,107 (53.44%) |
| Truth magnitude, second_sym/Cm | > 0.1× to 0.5× median | — | 224/1,969 (11.38%) |
| Truth magnitude, second_sym/Cm | > 0.5× to 1× median | — | 33/2,239 (1.47%) |
| Truth magnitude, second_sym/Cm | > 1× to 2× median | — | 6/2,864 (0.21%) |
| Truth magnitude, second_sym/Cm | > 2× median | — | 0/3,451 (0.00%) |

### Alpha by speed

| Alpha (degrees) | Region | vertical/Cn 8 m/s | vertical/Cn 16 m/s | vertical/Cn 32 m/s | second_sym/Cm 8 m/s | second_sym/Cm 16 m/s | second_sym/Cm 32 m/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | acceptance | 181/4,270 (4.24%) | 186/4,270 (4.36%) | 186/4,270 (4.36%) | 476/4,210 (11.31%) | 469/4,210 (11.14%) | 444/4,210 (10.55%) |
| -90 | post-stall grid | 375/4,270 (8.78%) | 400/4,270 (9.37%) | 412/4,270 (9.65%) | 3,551/4,210 (84.35%) | 3,547/4,210 (84.25%) | 3,552/4,210 (84.37%) |
| -60 | post-stall grid | 367/4,270 (8.59%) | 381/4,270 (8.92%) | 342/4,270 (8.01%) | 2,522/4,210 (59.90%) | 2,509/4,210 (59.60%) | 2,478/4,210 (58.86%) |
| -40 | post-stall grid | 290/4,270 (6.79%) | 259/4,270 (6.07%) | 235/4,270 (5.50%) | 1,488/4,210 (35.34%) | 1,545/4,210 (36.70%) | 1,556/4,210 (36.96%) |
| -25 | post-stall grid | 208/4,270 (4.87%) | 192/4,270 (4.50%) | 178/4,270 (4.17%) | 741/4,210 (17.60%) | 781/4,210 (18.55%) | 1,159/4,210 (27.53%) |
| -15 | post-stall grid | 190/4,270 (4.45%) | 184/4,270 (4.31%) | 183/4,270 (4.29%) | 724/4,210 (17.20%) | 911/4,210 (21.64%) | 614/4,210 (14.58%) |
| -10 | attached | 185/4,270 (4.33%) | 187/4,270 (4.38%) | 186/4,270 (4.36%) | 567/4,210 (13.47%) | 527/4,210 (12.52%) | 549/4,210 (13.04%) |
| -8.5 | attached | 185/4,270 (4.33%) | 190/4,270 (4.45%) | 188/4,270 (4.40%) | 540/4,210 (12.83%) | 541/4,210 (12.85%) | 540/4,210 (12.83%) |
| -7 | attached | 183/4,270 (4.29%) | 190/4,270 (4.45%) | 187/4,270 (4.38%) | 546/4,210 (12.97%) | 536/4,210 (12.73%) | 517/4,210 (12.28%) |
| -5.5 | attached | 183/4,270 (4.29%) | 188/4,270 (4.40%) | 187/4,270 (4.38%) | 543/4,210 (12.90%) | 526/4,210 (12.49%) | 489/4,210 (11.62%) |
| -4 | attached | 180/4,270 (4.22%) | 189/4,270 (4.43%) | 184/4,270 (4.31%) | 518/4,210 (12.30%) | 501/4,210 (11.90%) | 473/4,210 (11.24%) |
| -2.5 | attached | 180/4,270 (4.22%) | 187/4,270 (4.38%) | 183/4,270 (4.29%) | 514/4,210 (12.21%) | 482/4,210 (11.45%) | 452/4,210 (10.74%) |
| -1 | attached | 183/4,270 (4.29%) | 190/4,270 (4.45%) | 185/4,270 (4.33%) | 493/4,210 (11.71%) | 469/4,210 (11.14%) | 455/4,210 (10.81%) |
| 0.5 | attached | 177/4,270 (4.15%) | 183/4,270 (4.29%) | 183/4,270 (4.29%) | 476/4,210 (11.31%) | 463/4,210 (11.00%) | 432/4,210 (10.26%) |
| 2 | attached | 179/4,270 (4.19%) | 186/4,270 (4.36%) | 186/4,270 (4.36%) | 476/4,210 (11.31%) | 454/4,210 (10.78%) | 447/4,210 (10.62%) |
| 3.5 | attached | 176/4,270 (4.12%) | 184/4,270 (4.31%) | 187/4,270 (4.38%) | 476/4,210 (11.31%) | 465/4,210 (11.05%) | 440/4,210 (10.45%) |
| 5 | attached | 180/4,270 (4.22%) | 183/4,270 (4.29%) | 183/4,270 (4.29%) | 495/4,210 (11.76%) | 474/4,210 (11.26%) | 459/4,210 (10.90%) |
| 6.5 | attached | 182/4,270 (4.26%) | 188/4,270 (4.40%) | 186/4,270 (4.36%) | 486/4,210 (11.54%) | 489/4,210 (11.62%) | 461/4,210 (10.95%) |
| 8 | attached | 177/4,270 (4.15%) | 183/4,270 (4.29%) | 181/4,270 (4.24%) | 510/4,210 (12.11%) | 489/4,210 (11.62%) | 462/4,210 (10.97%) |
| 9.5 | attached | 179/4,270 (4.19%) | 183/4,270 (4.29%) | 185/4,270 (4.33%) | 502/4,210 (11.92%) | 497/4,210 (11.81%) | 476/4,210 (11.31%) |
| 11 | attached | 182/4,270 (4.26%) | 183/4,270 (4.29%) | 185/4,270 (4.33%) | 570/4,210 (13.54%) | 514/4,210 (12.21%) | 499/4,210 (11.85%) |
| 12.5 | attached | 183/4,270 (4.29%) | 182/4,270 (4.26%) | 188/4,270 (4.40%) | 751/4,210 (17.84%) | 536/4,210 (12.73%) | 515/4,210 (12.23%) |
| 14 | attached | 184/4,270 (4.31%) | 180/4,270 (4.22%) | 187/4,270 (4.38%) | 798/4,210 (18.95%) | 719/4,210 (17.08%) | 521/4,210 (12.38%) |
| 15.5 | attached | 187/4,270 (4.38%) | 178/4,270 (4.17%) | 182/4,270 (4.26%) | 740/4,210 (17.58%) | 793/4,210 (18.84%) | 550/4,210 (13.06%) |
| 17 | attached | 185/4,270 (4.33%) | 178/4,270 (4.17%) | 182/4,270 (4.26%) | 693/4,210 (16.46%) | 692/4,210 (16.44%) | 725/4,210 (17.22%) |
| 18.5 | attached | 186/4,270 (4.36%) | 186/4,270 (4.36%) | 182/4,270 (4.26%) | 858/4,210 (20.38%) | 752/4,210 (17.86%) | 792/4,210 (18.81%) |
| 20 | attached | 190/4,270 (4.45%) | 188/4,270 (4.40%) | 187/4,270 (4.38%) | 1,079/4,210 (25.63%) | 803/4,210 (19.07%) | 718/4,210 (17.05%) |
| 25 | post-stall grid | 204/4,270 (4.78%) | 188/4,270 (4.40%) | 185/4,270 (4.33%) | 928/4,210 (22.04%) | 877/4,210 (20.83%) | 1,175/4,210 (27.91%) |
| 30 | post-stall grid | 231/4,270 (5.41%) | 219/4,270 (5.13%) | 193/4,270 (4.52%) | 1,031/4,210 (24.49%) | 1,093/4,210 (25.96%) | 1,030/4,210 (24.47%) |
| 40 | post-stall grid | 295/4,270 (6.91%) | 280/4,270 (6.56%) | 252/4,270 (5.90%) | 1,607/4,210 (38.17%) | 1,581/4,210 (37.55%) | 1,605/4,210 (38.12%) |
| 60 | post-stall grid | 375/4,270 (8.78%) | 373/4,270 (8.74%) | 356/4,270 (8.34%) | 2,576/4,210 (61.19%) | 2,562/4,210 (60.86%) | 2,566/4,210 (60.95%) |
| 90 | post-stall grid | 372/4,270 (8.71%) | 403/4,270 (9.44%) | 411/4,270 (9.63%) | 3,598/4,210 (85.46%) | 3,593/4,210 (85.34%) | 3,586/4,210 (85.18%) |

### Largest truth powers with a sign miss at α = 0°

| Power | Design hash | Speed (m/s) | Truth | Prediction |
|---|---|---:|---:|---:|
| vertical/Cn | `e9c8f16328b14c1a` | 8 | -0.0888837 | 0.000809856 |
| vertical/Cn | `11ecb035868e0f49` | 8 | -0.0290506 | 0.0335439 |
| vertical/Cn | `11ecb035868e0f49` | 16 | -0.0281174 | 0.0290747 |
| second_sym/Cm | `b905dee6bdeb15ff` | 8 | 1.00063 | -1.21298 |
| second_sym/Cm | `3799043093d69002` | 8 | 0.948568 | -0.009323 |
| second_sym/Cm | `406b25e91914e846` | 8 | -0.855143 | 0.80672 |

## test_canard

11,897 designs.

### At α = 0°

| Dimension | Bin | vertical/Cn misses | second_sym/Cm misses |
|---|---|---:|---:|
| Layout | canard | 3,223/16,977 (18.98%) | 3,425/29,295 (11.69%) |
| Fin count | 0 | — | 1,813/12,411 (14.61%) |
| Fin count | 1 | 588/10,317 (5.70%) | 594/10,242 (5.80%) |
| Fin count | 2 | 2,635/6,660 (39.56%) | 1,018/6,642 (15.33%) |
| Fin mount | fuselage aft | 3,052/15,762 (19.36%) | 1,433/15,630 (9.17%) |
| Fin mount | no fins | — | 1,813/12,411 (14.61%) |
| Fin mount | wingtips | 171/1,215 (14.07%) | 179/1,254 (14.27%) |
| Fin cant (degrees) | ≤ 0.44603 | 51/5,676 (0.90%) | 242/5,658 (4.28%) |
| Fin cant (degrees) | > 0.44603 and ≤ 6.3062 | 485/4,620 (10.50%) | 359/4,602 (7.80%) |
| Fin cant (degrees) | > 6.3062 and ≤ 22.088 | 1,355/3,078 (44.02%) | 450/3,036 (14.82%) |
| Fin cant (degrees) | > 22.088 | 1,332/3,603 (36.97%) | 561/3,588 (15.64%) |
| Fin cant (degrees) | not applicable / missing | — | 1,813/12,411 (14.61%) |
| Fin / wing area | ≤ 0.088347 | 877/4,083 (21.48%) | 305/4,077 (7.48%) |
| Fin / wing area | > 0.088347 and ≤ 0.1269 | 662/4,392 (15.07%) | 356/4,362 (8.16%) |
| Fin / wing area | > 0.1269 and ≤ 0.17671 | 757/4,587 (16.50%) | 320/4,554 (7.03%) |
| Fin / wing area | > 0.17671 | 927/3,915 (23.68%) | 631/3,891 (16.22%) |
| Fin / wing area | not applicable / missing | — | 1,813/12,411 (14.61%) |
| Signed fin volume proxy | ≤ 0 | 217/723 (30.01%) | 125/765 (16.34%) |
| Signed fin volume proxy | > 0 and ≤ 0.015249 | 2,038/4,332 (47.05%) | 578/4,281 (13.50%) |
| Signed fin volume proxy | > 0.015249 and ≤ 0.031352 | 809/5,430 (14.90%) | 383/5,367 (7.14%) |
| Signed fin volume proxy | > 0.031352 and ≤ 0.053465 | 145/4,446 (3.26%) | 307/4,422 (6.94%) |
| Signed fin volume proxy | > 0.053465 | 14/2,046 (0.68%) | 219/2,049 (10.69%) |
| Signed fin volume proxy | not applicable / missing | — | 1,813/12,411 (14.61%) |
| Rudder chord fraction | ≤ 0.30468 | 1,082/4,167 (25.97%) | 346/3,630 (9.53%) |
| Rudder chord fraction | > 0.30468 and ≤ 0.32757 | 226/4,287 (5.27%) | 216/4,179 (5.17%) |
| Rudder chord fraction | > 0.32757 and ≤ 0.37321 | 466/4,365 (10.68%) | 312/4,053 (7.70%) |
| Rudder chord fraction | > 0.37321 | 1,449/4,158 (34.85%) | 449/3,186 (14.09%) |
| Rudder chord fraction | not applicable / missing | — | 2,102/14,247 (14.75%) |
| Rudder span fraction | ≤ 0.53665 | 2,168/4,071 (53.25%) | 494/3,060 (16.14%) |
| Rudder span fraction | > 0.53665 and ≤ 0.80503 | 945/4,200 (22.50%) | 405/3,456 (11.72%) |
| Rudder span fraction | > 0.80503 and ≤ 0.8649 | 53/4,437 (1.19%) | 231/4,356 (5.30%) |
| Rudder span fraction | > 0.8649 | 57/4,269 (1.34%) | 193/4,176 (4.62%) |
| Rudder span fraction | not applicable / missing | — | 2,102/14,247 (14.75%) |
| Rudder span per fin (m) | ≤ 0.13961 | 1,446/3,162 (45.73%) | 553/2,406 (22.98%) |
| Rudder span per fin (m) | > 0.13961 and ≤ 0.20208 | 548/4,374 (12.53%) | 285/4,065 (7.01%) |
| Rudder span per fin (m) | > 0.20208 and ≤ 0.25893 | 345/5,439 (6.34%) | 272/5,244 (5.19%) |
| Rudder span per fin (m) | > 0.25893 | 884/4,002 (22.09%) | 213/3,333 (6.39%) |
| Rudder span per fin (m) | not applicable / missing | — | 2,102/14,247 (14.75%) |
| Ensemble OOD flag | False | 1,250/13,044 (9.58%) | 2,180/21,987 (9.91%) |
| Ensemble OOD flag | True | 1,973/3,933 (50.17%) | 1,245/7,308 (17.04%) |
| Ensemble spread | ≤ 0.05155 | 14/909 (1.54%) | 260/1,815 (14.33%) |
| Ensemble spread | > 0.05155 and ≤ 0.072248 | 231/5,874 (3.93%) | 639/9,024 (7.08%) |
| Ensemble spread | > 0.072248 and ≤ 0.11036 | 752/5,613 (13.40%) | 822/9,174 (8.96%) |
| Ensemble spread | > 0.11036 | 2,226/4,581 (48.59%) | 1,704/9,282 (18.36%) |
| Speed | 8 m/s | 1,087/5,659 (19.21%) | 1,353/9,765 (13.86%) |
| Speed | 16 m/s | 1,064/5,659 (18.80%) | 1,134/9,765 (11.61%) |
| Speed | 32 m/s | 1,072/5,659 (18.94%) | 938/9,765 (9.61%) |
| Truth sign, vertical/Cn | negative | 264/827 (31.92%) | — |
| Truth sign, vertical/Cn | zero | — | — |
| Truth sign, vertical/Cn | positive | 2,959/16,150 (18.32%) | — |
| Truth magnitude, vertical/Cn | ≤ 0.1× median | 1,009/1,560 (64.68%) | — |
| Truth magnitude, vertical/Cn | > 0.1× to 0.5× median | 1,919/4,156 (46.17%) | — |
| Truth magnitude, vertical/Cn | > 0.5× to 1× median | 276/2,773 (9.95%) | — |
| Truth magnitude, vertical/Cn | > 1× to 2× median | 19/4,857 (0.39%) | — |
| Truth magnitude, vertical/Cn | > 2× median | 0/3,631 (0.00%) | — |
| Truth sign, second_sym/Cm | negative | — | 518/582 (89.00%) |
| Truth sign, second_sym/Cm | zero | — | — |
| Truth sign, second_sym/Cm | positive | — | 2,907/28,713 (10.12%) |
| Truth magnitude, second_sym/Cm | ≤ 0.1× median | — | 599/5,105 (11.73%) |
| Truth magnitude, second_sym/Cm | > 0.1× to 0.5× median | — | 445/4,946 (9.00%) |
| Truth magnitude, second_sym/Cm | > 0.5× to 1× median | — | 567/4,597 (12.33%) |
| Truth magnitude, second_sym/Cm | > 1× to 2× median | — | 580/7,956 (7.29%) |
| Truth magnitude, second_sym/Cm | > 2× median | — | 1,234/6,691 (18.44%) |

### Alpha by speed

| Alpha (degrees) | Region | vertical/Cn 8 m/s | vertical/Cn 16 m/s | vertical/Cn 32 m/s | second_sym/Cm 8 m/s | second_sym/Cm 16 m/s | second_sym/Cm 32 m/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | acceptance | 1,087/5,659 (19.21%) | 1,064/5,659 (18.80%) | 1,072/5,659 (18.94%) | 1,353/9,765 (13.86%) | 1,134/9,765 (11.61%) | 938/9,765 (9.61%) |
| -90 | post-stall grid | 1,174/5,659 (20.75%) | 1,149/5,659 (20.30%) | 1,075/5,659 (19.00%) | 8,551/9,765 (87.57%) | 8,484/9,765 (86.88%) | 8,491/9,765 (86.95%) |
| -60 | post-stall grid | 1,067/5,659 (18.85%) | 1,006/5,659 (17.78%) | 924/5,659 (16.33%) | 6,307/9,765 (64.59%) | 6,419/9,765 (65.73%) | 6,455/9,765 (66.10%) |
| -40 | post-stall grid | 878/5,659 (15.52%) | 855/5,659 (15.11%) | 971/5,659 (17.16%) | 1,124/9,765 (11.51%) | 1,373/9,765 (14.06%) | 1,652/9,765 (16.92%) |
| -25 | post-stall grid | 1,070/5,659 (18.91%) | 1,135/5,659 (20.06%) | 1,158/5,659 (20.46%) | 1,314/9,765 (13.46%) | 2,499/9,765 (25.59%) | 5,671/9,765 (58.07%) |
| -15 | post-stall grid | 1,058/5,659 (18.70%) | 1,066/5,659 (18.84%) | 1,077/5,659 (19.03%) | 4,383/9,765 (44.88%) | 2,098/9,765 (21.48%) | 1,279/9,765 (13.10%) |
| -10 | attached | 1,075/5,659 (19.00%) | 1,042/5,659 (18.41%) | 1,073/5,659 (18.96%) | 1,285/9,765 (13.16%) | 1,179/9,765 (12.07%) | 1,177/9,765 (12.05%) |
| -8.5 | attached | 1,058/5,659 (18.70%) | 1,053/5,659 (18.61%) | 1,074/5,659 (18.98%) | 1,201/9,765 (12.30%) | 1,185/9,765 (12.14%) | 1,148/9,765 (11.76%) |
| -7 | attached | 1,059/5,659 (18.71%) | 1,040/5,659 (18.38%) | 1,069/5,659 (18.89%) | 1,149/9,765 (11.77%) | 1,164/9,765 (11.92%) | 1,112/9,765 (11.39%) |
| -5.5 | attached | 1,073/5,659 (18.96%) | 1,055/5,659 (18.64%) | 1,071/5,659 (18.93%) | 1,196/9,765 (12.25%) | 1,100/9,765 (11.26%) | 1,091/9,765 (11.17%) |
| -4 | attached | 1,087/5,659 (19.21%) | 1,049/5,659 (18.54%) | 1,071/5,659 (18.93%) | 1,200/9,765 (12.29%) | 1,100/9,765 (11.26%) | 1,027/9,765 (10.52%) |
| -2.5 | attached | 1,071/5,659 (18.93%) | 1,050/5,659 (18.55%) | 1,050/5,659 (18.55%) | 1,267/9,765 (12.97%) | 1,104/9,765 (11.31%) | 997/9,765 (10.21%) |
| -1 | attached | 1,117/5,659 (19.74%) | 1,031/5,659 (18.22%) | 1,073/5,659 (18.96%) | 1,473/9,765 (15.08%) | 1,200/9,765 (12.29%) | 997/9,765 (10.21%) |
| 0.5 | attached | 1,079/5,659 (19.07%) | 1,080/5,659 (19.08%) | 1,068/5,659 (18.87%) | 1,348/9,765 (13.80%) | 1,130/9,765 (11.57%) | 918/9,765 (9.40%) |
| 2 | attached | 1,094/5,659 (19.33%) | 1,077/5,659 (19.03%) | 1,058/5,659 (18.70%) | 1,382/9,765 (14.15%) | 1,211/9,765 (12.40%) | 913/9,765 (9.35%) |
| 3.5 | attached | 1,087/5,659 (19.21%) | 1,056/5,659 (18.66%) | 1,093/5,659 (19.31%) | 1,310/9,765 (13.42%) | 1,272/9,765 (13.03%) | 1,018/9,765 (10.42%) |
| 5 | attached | 1,085/5,659 (19.17%) | 1,060/5,659 (18.73%) | 1,081/5,659 (19.10%) | 1,372/9,765 (14.05%) | 1,346/9,765 (13.78%) | 1,075/9,765 (11.01%) |
| 6.5 | attached | 1,092/5,659 (19.30%) | 1,063/5,659 (18.78%) | 1,084/5,659 (19.16%) | 1,316/9,765 (13.48%) | 1,321/9,765 (13.53%) | 1,211/9,765 (12.40%) |
| 8 | attached | 1,092/5,659 (19.30%) | 1,072/5,659 (18.94%) | 1,090/5,659 (19.26%) | 1,460/9,765 (14.95%) | 1,422/9,765 (14.56%) | 1,352/9,765 (13.85%) |
| 9.5 | attached | 1,100/5,659 (19.44%) | 1,082/5,659 (19.12%) | 1,098/5,659 (19.40%) | 1,560/9,765 (15.98%) | 1,588/9,765 (16.26%) | 1,427/9,765 (14.61%) |
| 11 | attached | 1,087/5,659 (19.21%) | 1,071/5,659 (18.93%) | 1,110/5,659 (19.61%) | 1,758/9,765 (18.00%) | 1,684/9,765 (17.25%) | 1,530/9,765 (15.67%) |
| 12.5 | attached | 1,096/5,659 (19.37%) | 1,083/5,659 (19.14%) | 1,119/5,659 (19.77%) | 2,165/9,765 (22.17%) | 1,773/9,765 (18.16%) | 1,726/9,765 (17.68%) |
| 14 | attached | 1,104/5,659 (19.51%) | 1,095/5,659 (19.35%) | 1,124/5,659 (19.86%) | 3,963/9,765 (40.58%) | 2,023/9,765 (20.72%) | 1,758/9,765 (18.00%) |
| 15.5 | attached | 1,126/5,659 (19.90%) | 1,106/5,659 (19.54%) | 1,131/5,659 (19.99%) | 4,954/9,765 (50.73%) | 3,086/9,765 (31.60%) | 1,824/9,765 (18.68%) |
| 17 | attached | 1,134/5,659 (20.04%) | 1,122/5,659 (19.83%) | 1,141/5,659 (20.16%) | 5,086/9,765 (52.08%) | 4,600/9,765 (47.11%) | 2,127/9,765 (21.78%) |
| 18.5 | attached | 1,175/5,659 (20.76%) | 1,148/5,659 (20.29%) | 1,161/5,659 (20.52%) | 5,294/9,765 (54.21%) | 5,073/9,765 (51.95%) | 2,886/9,765 (29.55%) |
| 20 | attached | 1,196/5,659 (21.13%) | 1,181/5,659 (20.87%) | 1,166/5,659 (20.60%) | 4,646/9,765 (47.58%) | 5,093/9,765 (52.16%) | 4,576/9,765 (46.86%) |
| 25 | post-stall grid | 1,214/5,659 (21.45%) | 1,223/5,659 (21.61%) | 1,221/5,659 (21.58%) | 1,342/9,765 (13.74%) | 2,143/9,765 (21.95%) | 5,395/9,765 (55.25%) |
| 30 | post-stall grid | 1,177/5,659 (20.80%) | 1,213/5,659 (21.43%) | 1,241/5,659 (21.93%) | 1,654/9,765 (16.94%) | 1,528/9,765 (15.65%) | 1,839/9,765 (18.83%) |
| 40 | post-stall grid | 1,148/5,659 (20.29%) | 1,157/5,659 (20.45%) | 1,180/5,659 (20.85%) | 2,386/9,765 (24.43%) | 2,025/9,765 (20.74%) | 1,747/9,765 (17.89%) |
| 60 | post-stall grid | 1,242/5,659 (21.95%) | 1,179/5,659 (20.83%) | 1,126/5,659 (19.90%) | 6,232/9,765 (63.82%) | 6,184/9,765 (63.33%) | 6,401/9,765 (65.55%) |
| 90 | post-stall grid | 1,176/5,659 (20.78%) | 1,145/5,659 (20.23%) | 1,071/5,659 (18.93%) | 8,666/9,765 (88.75%) | 8,637/9,765 (88.45%) | 8,613/9,765 (88.20%) |

### Largest truth powers with a sign miss at α = 0°

| Power | Design hash | Speed (m/s) | Truth | Prediction |
|---|---|---:|---:|---:|
| vertical/Cn | `ad0b3cb2aee528a8` | 16 | 0.0523307 | -0.00259122 |
| vertical/Cn | `d409c01f676fa266` | 16 | 0.0501725 | -0.000269163 |
| vertical/Cn | `d409c01f676fa266` | 8 | 0.0496347 | -0.000187793 |
| second_sym/Cm | `2249f5aa8620785d` | 32 | 21.3164 | -0.18686 |
| second_sym/Cm | `2249f5aa8620785d` | 8 | 21.2955 | -0.629906 |
| second_sym/Cm | `3c5053396216c82d` | 32 | 21.0233 | -0.677377 |

