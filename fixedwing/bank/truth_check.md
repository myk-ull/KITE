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
Blue Mountains sample is still in progress on aether.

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

<!-- bank-truth-full-start -->
Full confirmation is in progress on aether.
<!-- bank-truth-full-end -->
