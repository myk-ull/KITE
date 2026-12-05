# Fixed-wing bank truth check

The bank draws from a trust-screened, adaptive search that expands around promising rows in each layout.
The random held-out profile estimates baseline truth Tier 1 pass rates across random designs. It found
0% for tailless and 0.5% for V-tail. The bank audit measures the share of
surrogate-selected designs that pass when regenerated. Both adaptive sampling and surrogate false passes can
raise the counts of a layout in the source bank. [Sampling code](build.py) · [Random profile](../../aerodeck/REPORT.md)

## Conventional layouts at the two densities

The reported site mix matches the run log at 198.9 seconds. At that point the site run had 9,190 accepted
designs, including 2,125 conventional designs. The sea-level log had 5,478 accepted designs at 198.8
seconds, all tailless, V-tail and tandem. Its first conventional design passed at 285.9 seconds and 557
had passed by 308.2 seconds. The completed sea-level artifact has 9,145 conventional designs. The
adaptive draw expands around the parents it has found at each density, making early passes and their
timing consequential.

The first 9,190 accepted rows of the previous site artifact reproduce the logged layout counts.
A sample of 50 conventional designs from that cohort was re-gated across density with the same
surrogate and trust region.

| Density (kg/m³) | Full gate | Closed-loop step test | Trim at all speeds | Linear Tier 1 |
| ---: | ---: | ---: | ---: | ---: |
| 1.1117 | 50/50 | 50/50 | 50/50 | 50/50 |
| 1.1705 | 26/50 | 26/50 | 49/50 | 49/50 |
| 1.2250 | 2/50 | 2/50 | 50/50 | 50/50 |

At sea level all 50 met the linear criteria and 48 failed the closed-loop step test. Maximum speed was
inside the grid for all 50 at all three densities. A second sample of 50 conventional designs drawn across
the entire previous site artifact returned 50, 38, and 7 full passes at the three respective densities.
The site advantage for these designs comes mainly from the density-sensitive closed-loop dynamics,
and the finite search amplifies this difference by expanding around the candidates it discovers.
[Flight gate](build.py) · [Density-aware deck derivation](../../aerodeck/runtime/builder.py)

## Gallery design `160aa490c23afc40`

The raw Sobol row was reconstructed from the profile metadata and verified against the gallery hash.
It is tailless with zero fins. At 1.1705 kg/m³ both decks failed Tier 1, the step-test flag, battery fit
and balance. Both passed LQR, numerical validity and RK4 margin. The surrogate also failed calibrated
trust. The generator flagged a lack of smoothness in the tables, which was recorded alongside the
flight gates. The design fails the truth-confirmed site bank's inclusion gate. [Gallery card](../../aerodeck/validate/reports/gallery/gallery.md)

## Family audit

The audit draws up to 50 rows per family without replacement using seed 0. Each row is regenerated with
AeroBuildup and NeuralFoil and re-gated at the source bank density. The derivative signs are compared at
zero angle of attack and sideslip over the three schema airspeed knots, using the same geometric moment
reference and difference scheme as surrogate acceptance. Sign counts are reported over finite paired
derivatives. Tier 1 pass counts use all sampled rows. [Audit code](truth.py) · [Surrogate acceptance](../../aerodeck/validate/acceptance.py)

<!-- bank-truth-sample-start -->
### Blue Mountains at 1.1705 kg/m³

| Layout | Truth Tier 1 | Joint full gate | Surrogate Tier 1 passed, truth failed | Cm_alpha | Cn_beta | Cl_beta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| canard | 0/50 (0.0%) | 0/50 | 50 | 150/150 (100.0%) | 139/150 (92.7%) | 150/150 (100.0%) |
| conventional | 3/50 (6.0%) | 3/50 | 47 | 150/150 (100.0%) | 150/150 (100.0%) | 150/150 (100.0%) |
| tailless | 23/50 (46.0%) | 23/50 | 27 | 150/150 (100.0%) | 145/150 (96.7%) | 147/150 (98.0%) |
| tandem | 0/50 (0.0%) | 0/50 | 50 | 150/150 (100.0%) | 122/150 (81.3%) | 150/150 (100.0%) |
| twin-fin | 0/50 (0.0%) | 0/50 | 50 | 150/150 (100.0%) | 150/150 (100.0%) | 150/150 (100.0%) |
| v-tail | 0/50 (0.0%) | 0/50 | 50 | 150/150 (100.0%) | 148/150 (98.7%) | 150/150 (100.0%) |

Most surrogate Tier 1 passes failed under truth for canard, conventional, tailless, tandem, twin-fin, v-tail. Keep truth confirmation for those families. For a surrogate-only run, exclude the affected families until their trust criteria have been recalibrated on independent data from the same search and checked for Tier 1 precision by family.

### Sea level

| Layout | Truth Tier 1 | Surrogate Tier 1 passed, truth failed | Cm_alpha | Cn_beta | Cl_beta |
| --- | ---: | ---: | ---: | ---: | ---: |
| canard | 0/50 (0.0%) | 50 | 150/150 (100.0%) | 135/150 (90.0%) | 150/150 (100.0%) |
| conventional | 37/50 (74.0%) | 13 | 150/150 (100.0%) | 150/150 (100.0%) | 150/150 (100.0%) |
| tailless | 24/50 (48.0%) | 26 | 150/150 (100.0%) | 146/150 (97.3%) | 148/150 (98.7%) |
| tandem | 36/50 (72.0%) | 14 | 150/150 (100.0%) | 150/150 (100.0%) | 150/150 (100.0%) |
| twin-fin | 35/50 (70.0%) | 15 | 150/150 (100.0%) | 150/150 (100.0%) | 150/150 (100.0%) |
| v-tail | 4/50 (8.0%) | 46 | 150/150 (100.0%) | 150/150 (100.0%) | 150/150 (100.0%) |

Most surrogate Tier 1 passes failed under truth for canard, tailless, v-tail. Keep truth confirmation for those families. For a surrogate-only run, exclude the affected families until their trust criteria have been recalibrated on independent data from the same search and checked for Tier 1 precision by family.
<!-- bank-truth-sample-end -->

The sea-level V-tail sample shows the limits of a sign check. All 450 sign comparisons agreed, while
46 of 50 designs failed truth Tier 1. The tailless sample shows how the bank can find genuine passes
that are rare in random sampling and still contain many false passes. The two effects both contribute
to the difference between the bank and the random profile.

## Full confirmation

The full audit keeps every design that passes the surrogate and regenerated-deck gates. A dedicated fin
is present when the grammar's `fin_count` is positive. The no-vertical-surface count treats a V-tail's
canted secondary surfaces as providing a vertical surface even with zero dedicated fins. Both counts
are preserved in the audit. MIL-F-8785C Class I, Category B levels are computed at every truth trim speed.
[Handling-qualities specification](../../docs/plan-aerodeck.md#9-flyability-labels) · [Layout classifier](../../aerodeck/grammar/geometry.py)

In the sea-level sample, 115 of 300 rows passed the full joint gate. Those 115 rows were saved and
reloaded with all seven truth gate flags and six handling-quality arrays at three trim speeds per row.

The site run reuses the 812 rows checked before it switched to round-robin scheduling. Within each
layout it shuffles with seed 0. Canard and V-tail go in the second pass because both went 0/50 at
the site, and their sea-level joint pass counts were 0/50 and 4/50, respectively. Tandem and twin-fin
remain in the first pass. They returned 33/50 and 18/50 joint passes at sea level and 0/50 each in
the site sample. The sea-level job was stopped with 3,884 of 41,517 rows saved for resumption.

<!-- bank-truth-full-start -->
The local Blue Mountains snapshot has **416 confirmed designs** from **3,116 of 16,979 checked rows**.
The first snapshot with at least 200 confirmed designs across three layouts had 221 confirmed from
1,836 checked rows, 233 seconds after the restart. The latest copied snapshot took 515 seconds,
averaging 4.47 newly checked rows per second after reusing the initial 812.

| Layout | Source rows | Checked | Joint full gate |
| --- | ---: | ---: | ---: |
| canard | 523 | 50 | 0 |
| conventional | 2,744 | 665 | 27 |
| tailless | 5,023 | 849 | 381 |
| tandem | 550 | 550 | 8 |
| twin-fin | 1,172 | 643 | 0 |
| v-tail | 6,967 | 359 | 0 |
| **Total** | **16,979** | **3,116** | **416** |

The Mac CPU loader restored the aerodynamic tables and admitted all 416 rows under the current trust
and geometry gates. The snapshot has `complete: false`. Aether is still checking the remaining rows
and publishing newer snapshots. [Pull instructions](README.md#truth-confirmation)
<!-- bank-truth-full-end -->
