# Fixed-wing bank truth check

## Continuation gate

MIL-F-8785C §3.1.7, Table I gives **“1.4 Vₛ”** in the Category B **Descent (D)** row under minimum
operating airspeed. The simulator uses that row for its project stall multiplier. Category B
Cruise uses `V_range` and Category B Loiter uses `0.85 V_end`. Section 3.1.8.1 defines maximum
service speed. Airleague's `V_omax` comes from the full-thrust continuation endpoint per
plan-aerodeck §9.1. [MIL-F-8785C Revision C, Table I](https://www.abbottaerospace.com/downloads/mil-f-8785c-flying-qualities-of-piloted-airplanes/?ind=1506521340699&wpdmdl=39986#page=7) · [DLA record](https://quicksearch.dla.mil/qsDocDetails.aspx?ident_number=7180)

The envelope uses zero-sideslip, wings-level longitudinal continuation. The probes are warm-started
from that branch and checked against all six normalized force and moment residuals. The full probe
trim lets the lateral controls, bank and sideslip balance the lateral residuals and propeller
reaction torque. The attached-flow cutoff uses the table's neutral-control, zero-sideslip CL peak
at the queried speed. The 30 s RK4 check holds each probe's trim reference with the deck's LQR. The
legacy step telemetry is computed separately.

The powertrain can deliver its maximum thrust across several neighboring throttle commands because
the catalogue bounds limit current, voltage or RPM. Trim solves for delivered thrust and maps it
to a hardware throttle command at each speed. Full thrust evaluates at command 1.0. This retains
a Newton derivative at the flat parts of the throttle map.

**OPEN** Top probe spacing defaults to 10% of the distance from `V_omax` to the geometric
midpoint until the sim defines command increments. Continuation granularity also awaits calibration.
`EnvelopeConfig` uses 25 initial samples over 8–32 m/s, extends the same spacing downward,
and uses 10 bisections per transition. The choice of Category B phase for a generic operating
envelope is also open. This implementation uses the Descent row.

## Continuation below 8 m/s

The downward sweep crosses the aerodynamic speed grid floor at the same initial spacing as the
upward sweep. It reuses the last equilibrium as its seed and refines the first stop with the
existing bisection. `Deck.evaluate` clamps the coefficient lookups at the 8 m/s knot while
using true speed for dynamic pressure and powertrain interpolation. Both trim solvers permit
the resulting low-speed lookup flag while checking the other table axes. The upper edge still
limits continuation. [Simulator §6.5](../../docs/plan-sim.md#65-the-models-validity-envelope)

### No-equilibrium sample

On aether's RTX 3090, replayed the previous gate on 50 site truth rows per direction, drawn
without replacement from the previous audit's code-4 stops with PyTorch seed 0. The replay used
the cached regenerated tables and the original 1 m/s sweep. Each reproduced stop was retried at
the exact failed speed with the nearest successful bracket seed and a fresh trim seed. A retry
counts only if it meets the §9.2 residual tolerances with alpha, pitch and thrust in the interior.
The half-spacing column counts changes out of code 4 in a separate 0.5 m/s sweep. Counts overlap.

| Direction | Previous stops | Reproduced / sampled | Warm, 8 iterations | Fresh, 8 iterations | Warm, 32 iterations | Fresh, 32 iterations | Any exact-speed retry | Half spacing changed stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Up | 278 | 48/50 | 23 | 21 | 23 | 21 | 35 | 10 |
| Down | 402 | 50/50 | 7 | 19 | 8 | 21 | 26 | 3 |

For tandem `7865ae7e5c86b646`, a fresh seed recovered the upward failure at 17.131836 m/s
where the warm retry still failed. For tandem `481ee7c8293152b8`, the nearest successful seed
recovered the downward failure at 10.875000 m/s. These cases establish solver sensitivity.
Rows that remained unresolved in the sample have an undetermined cause. The denser sweep and
longer solves were diagnostic runs. The production continuation keeps the existing settings.

<!-- job-s-results-start -->
### Bank snapshots

Both surrogate re-gates ran on aether’s RTX 3090 at the stored map densities, using the same
candidate banks as Job M. The truth columns show joint passes over checked rows. The audits
interleave layouts in seed-0 order and share the existing design-hash table cache. The truth
cohorts differ across gate versions. The new columns describe the exact snapshots published
to the simulator’s default paths. The full audits continue on aether.

| Layout | Site surrogate before → after | Site truth before → after | Sea-level surrogate before → after | Sea-level truth before → after |
| --- | ---: | ---: | ---: | ---: |
| canard | 0 → 0 | 0/0 → 0/0 | 0 → 0 | 0/0 → 0/0 |
| conventional | 2 → 3 | 0/2 → 0/3 | 102 → 162 | 2/102 → 2/128 |
| tailless | 1,372 → 4,874 | 45/1,372 → 195/196 | 1,465 → 8,119 | 14/1,465 → 127/128 |
| tandem | 395 → 411 | 66/395 → 34/195 | 409 → 487 | 21/409 → 3/128 |
| twin-fin | 84 → 118 | 0/84 → 4/118 | 622 → 1,198 | 124/622 → 58/128 |
| v-tail | 0 → 0 | 0/0 → 0/0 | 0 → 0 | 0/0 → 0/0 |
| **Total** | 1,853 → 5,406 | 111/1,853 → 233/512 | 2,598 → 9,966 | 161/2,598 → 190/512 |

| Stop reason | Site surrogate up / down | Site truth up / down | Sea-level surrogate up / down | Sea-level truth up / down |
| --- | ---: | ---: | ---: | ---: |
| Thrust | 8,270 / 2,577 → 8,337 / 3,043 | 1,558 / 4 → 336 / 8 | 27,742 / 16,571 → 27,742 / 17,648 | 2,467 / 352 → 475 / 220 |
| Pitch control | 331 / 650 → 355 / 727 | 17 / 58 → 10 / 79 | 722 / 886 → 722 / 986 | 14 / 30 → 3 / 11 |
| Attached flow | 8 / 26 → 7 / 1,099 | 0 / 10 → 0 / 102 | 23 / 106 → 23 / 3,372 | 0 / 18 → 0 / 101 |
| No equilibrium found | 712 / 1,936 → 790 / 4,620 | 278 / 402 → 166 / 323 | 1,082 / 2,468 → 1,082 / 7,755 | 117 / 533 → 34 / 180 |
| Table edge | 0 / 4,132 → 0 / 0 | 0 / 1,379 → 0 / 0 | 192 / 9,730 → 192 / 0 | 0 / 1,665 → 0 / 0 |
| Unevaluated | 7,658 / 7,658 → 7,490 / 7,490 | 0 / 0 → 0 / 0 | 11,756 / 11,756 → 11,756 / 11,756 | 0 / 0 → 0 / 0 |

Each stop cell shows before → after. Surrogate counts cover the full candidate cohorts. Truth counts
cover checked rows in the published snapshots. Unevaluated rows have no continuation result.
The Job M site re-gate used the Mac CPU. The site comparison also includes a difference of 168
pre-trim exclusions between the two runs.

The remaining site conventional bottleneck was downward thrust saturation. The re-gate classified
2,741 of the 2,744 original conventional rows as downward thrust stops.

Site re-gate took 64.8 s. 3,546 of 5,406 retained surrogate rows and 194 of 233 confirmed truth rows have a stall endpoint below 8 m/s. The published truth slice reused 268 cached records among 512 checks.

Sea level re-gate took 175.6 s. 7,364 of 9,966 retained surrogate rows and 178 of 190 confirmed truth rows have a stall endpoint below 8 m/s. The published truth slice reused 271 cached records among 512 checks.

The separate 30 s closed-loop flight check can still reject speeds below 8 m/s. Across all covered
surrogate candidates, the lowest probe was 9.190 m/s at the site (5,558 covered) and 9.012 m/s at sea
level (10,295 covered). The audited truth cohorts had minima of 8.973 m/s (265 covered) and 8.724 m/s
(254 covered), respectively. The closed-loop floor therefore had no sub-8 m/s starting probes in
these cohorts.

The Mac CPU simulator loaded three truth-deck rows from each default path and advanced all six
lanes through 30 physics ticks.

<!-- job-s-results-end -->

## Previous continuation gate (Job M)

<!-- job-m-results-start -->
The surrogate comparison re-gates each map's existing rows at its stored density. The truth columns show joint passes over checked rows. Legacy and new truth snapshots cover different subsets, so their rates describe their respective audited cohorts. Both new audits finished and published their complete banks.

| Layout | Site surrogate before → after | Site truth before → after | Sea-level surrogate before → after | Sea-level truth before → after |
| --- | ---: | ---: | ---: | ---: |
| canard | 523 → 0 | 0/50 → 0/0 | 547 → 0 | 0/50 → 0/0 |
| conventional | 2,744 → 2 | 94/2,088 → 0/2 | 9,145 → 102 | 36/50 → 2/102 |
| tailless | 5,023 → 1,372 | 1,125/2,225 → 45/1,372 | 8,499 → 1,465 | 350/1,448 → 14/1,465 |
| tandem | 550 → 395 | 8/550 → 66/395 | 7,966 → 409 | 33/88 → 21/409 |
| twin-fin | 1,172 → 84 | 0/1,172 → 0/84 | 4,151 → 622 | 18/50 → 124/622 |
| v-tail | 6,967 → 0 | 0/359 → 0/0 | 11,209 → 0 | 90/2,198 → 0/0 |
| **Total** | **16,979 → 1,853** | **1,227/6,444 → 111/1,853** | **41,517 → 2,598** | **527/3,884 → 161/2,598** |

The site surrogate re-gate took 183.5 s on the Mac CPU. The sea-level surrogate re-gate took 253.0 s on aether's RTX 3090.
The retained surrogate rows include one site design and eight sea-level designs that failed the legacy step diagnostics.

The site truth audit completed in 520.6 s. Rebuilding one confirmed tandem and one confirmed tailless row on the Mac CPU preserved both Tier 1 passes. The largest normalized probe force and moment residuals in that replay were each approximately 1.2e-7. The current simulator loader admitted 105 of the 111 site rows on the Mac. Six tandem rows failed its CPU Tier 1 recheck. Three hit an upward no-equilibrium stop on the Mac and three failed to converge at one probe. The one-lane demo ended at 5.06 s.

| Stop reason | Site surrogate up / down | Site truth up / down | Sea-level surrogate up / down | Sea-level truth up / down |
| --- | ---: | ---: | ---: | ---: |
| Thrust | 8,270 / 2,577 | 1,558 / 4 | 27,742 / 16,571 | 2,467 / 352 |
| Pitch control | 331 / 650 | 17 / 58 | 722 / 886 | 14 / 30 |
| Attached flow | 8 / 26 | 0 / 10 | 23 / 106 | 0 / 18 |
| No equilibrium found | 712 / 1,936 | 278 / 402 | 1,082 / 2,468 | 117 / 533 |
| Table edge | 0 / 4,132 | 0 / 1,379 | 192 / 9,730 | 0 / 1,665 |
| Unevaluated | 7,658 / 7,658 | 0 / 0 | 11,756 / 11,756 | 0 / 0 |

Unevaluated surrogate rows failed layout, trust or geometry screening before trim. A lower thrust stop or a table edge leaves the stall speed unmeasured. Stops at the upper table edge leave the thrust endpoint unmeasured.

Job H's aether run was stopped after 6,444 site checks. Its decision shards were preserved. They had no coefficient tables. Job M seeded the shared aether cache with 436 matching records from the Mac and reused tables saved by the initial Job M run. The two density audits share that cache and generate only cache misses.

Site reused 314 cache records in the snapshot cohort.
Sea level reused 192 cache records in the snapshot cohort.

[Bank commands and pull instructions](README.md#truth-confirmation-on-aether)
<!-- job-m-results-end -->

## Historical measurements under the previous gate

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
and geometry gates. The snapshot has `complete: false`. This snapshot predates the Job M re-gate. [Current pull instructions](README.md#truth-confirmation-on-aether)
<!-- bank-truth-full-end -->
