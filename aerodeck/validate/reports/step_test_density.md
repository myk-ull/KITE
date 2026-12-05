# Fixed-wing truth Tier 1 across density

At the Blue Mountains datum, **19 of 20 truth decks failed trim before the closed-loop step test ran**. The one deck that reached the test passed at all three speeds. Across all three densities, the two attempted truth runs passed all six speed cases. The closest attempted truth trim to the 32 m/s grid ceiling was at **10.467 m/s**, with **21.533 m/s** of headroom and zero grid exits. Shortening the tested interval to an already-trimmed midpoint raised the site result from **1/20 to 5/20**. Removing the step requirement or applying a 30.4 m/s ceiling each left it at **1/20**.

## Sample and build path

Seed 0 selected 10 conventional, 5 tandem and 5 twin-fin rows without replacement from the site `bank_v0.pt`. Every row passed its source bank's surrogate gate. The diagnostic held the raw designs fixed and rebuilt both decks at 1.1117, 1.1705 and 1.225 kg/m³. It restored or generated all 20 finite AeroBuildup/NeuralFoil coefficient decks through `aerodeck.validate.confirm._restore_tables`, with eight workers sharing the versioned truth cache. It ran on an arm64 Mac CPU with PyTorch 2.15.0. The bank SHA-256 begins `8266d6d9de7f`. The deployed checkpoint and current trust region were used for surrogate measurements. The current region trusts 17/20 of the historical selections, including 2/5 twin-fin. The truth flight counts below use all 20 source selections. [Bank documentation](../../../fixedwing/bank/README.md) · [Diagnostic](../step_diag.py) · [Confirmation cache](../confirm.py)

The earlier 50-row cross-density table tracks **surrogate** conventional decks from an earlier site cohort. Its step-test column combines skipped cases and failed flights. The 50-per-family truth audits at site and sea level draw from **separate surrogate-selected banks**. Their different pass rates do not isolate the effect of density. For this fixed site-bank sample, sea-level truth remained at 1/20 and both tandem and twin-fin remained at 0/5. This sample measures the failure stage for those selected rows. It cannot apportion the full site-versus-sea-level audit difference between density and bank composition. [Earlier cross-density and family audits](../../../fixedwing/bank/truth_check.md)

## Which checks failed

All counts are out of 20. “Step attempted” requires a covered envelope, valid trim and linear Tier 1 at every probe, known servo rates, and a successful LQR solve at every probe. A skipped probe has a stored `step_test_outside=false` and `step_test_ok=false`. It has no measured trajectory. All selected truth decks had successful LQR solves at all three requested points, including the linearizations about unsolved trims. [Builder eligibility](../../runtime/builder.py) · [Linear Tier 1](../../runtime/labels.py)

| Density (kg/m³) | Truth trim all | Truth linear Tier 1 | Truth step attempted / passed | Surrogate trim all | Surrogate linear Tier 1 | Surrogate step attempted / passed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.1117 | 0 | 0 | 0 / 0 | 9 | 9 | 9 / 9 |
| 1.1705 | 1 | 1 | 1 / 1 | 20 | 20 | 20 / 20 |
| 1.2250 | 1 | 1 | 1 / 1 | 18 | 18 | 18 / 16 |

The truth builder generated exact 8, 20 and 32 m/s fallback probes for 9, 4 and 1 conventional rows respectively as density increased. Those rows lacked a covered envelope, and none flew its fallback probes. All 180 final truth trim probes reported `trim.outside=false`. At the site, eligible truth flight trim topped out at 10.242 m/s. The largest site truth trim probe on a covered envelope was 26.052 m/s, 5.948 m/s inside the grid. The maximum over all attempted surrogate RK4 lookups at any density was 25.902 m/s.

REPORT fix #3 applies the 5% headroom to `tier1_covered_envelope=True`. The production validation profiles opt in. The bank, confirmation and pool builders use default coverage. Their generated trim requests can reach 32 m/s, as these fallback rows show. Both actual truth runs and every attempted surrogate run in this sample met the 1.6 m/s upper margin. [REPORT fix #3](../../REPORT.md#fixes-made-during-the-run-all-committed) · [Profile call](../profiles.py) · [Envelope](../../runtime/envelope.py) · [Bank builder](../../../fixedwing/bank/build.py) · [Pool build](../../../fixedwing/pool.py)

### Truth trim by design

Each cell shows low / middle / high probe speeds in m/s and the corresponding trim results. `F` marks an uncovered fallback triplet, and `P` marks a flown step-test pass at all three speeds. Every cell without `P` skipped all three flights. The last column gives the site upper probe's maximum absolute force residual as a percentage of weight and moment residual as a percentage of weight times span or chord. Their trim limits are **0.50% / 0.30%**. [Trim normalization and limits](../../runtime/trim.py)

| Design | Layout | 1.1117 | 1.1705 | 1.225 | Site upper residual % F / M |
| --- | --- | --- | --- | --- | ---: |
| `c04e27d709f204b7` | conventional | 8.00 / 20.00 / 32.00 ××× F | 10.00 / 10.06 / 10.11 ××× | 10.00 / 10.31 / 10.62 ××× | 0.69 / 0.06 |
| `72596793e8f0d6f4` | conventional | 10.00 / 10.64 / 11.28 ××× | 9.00 / 10.15 / 11.31 ✓×× | 9.00 / 10.14 / 11.27 ✓×× | 0.98 / 0.04 |
| `97f4e7eafd6f0481` | conventional | 8.00 / 20.00 / 32.00 ××× F | 8.00 / 20.00 / 32.00 ××× F | 10.00 / 10.09 / 10.17 ××× | 27.24 / 26.38 |
| `03c3ae706a88c863` | conventional | 8.00 / 20.00 / 32.00 ××× F | 8.00 / 20.00 / 32.00 ××× F | 10.00 / 10.23 / 10.47 ✓✓✓ P | 56.84 / 26.44 |
| `4ad3917b303ae153` | conventional | 8.00 / 20.00 / 32.00 ××× F | 10.00 / 10.12 / 10.24 ✓✓✓ P | 9.00 / 9.76 / 10.53 ✓✓× | 0.40 / 0.04 |
| `379de915dc221cda` | conventional | 8.00 / 20.00 / 32.00 ××× F | 10.00 / 10.62 / 11.24 ✓✓× | 9.00 / 10.13 / 11.25 ✓✓× | 0.53 / 0.05 |
| `5f5f12aab64d5bf1` | conventional | 8.00 / 20.00 / 32.00 ××× F | 10.00 / 10.09 / 10.18 ××× | 9.00 / 9.79 / 10.57 ✓×× | 0.69 / 0.09 |
| `e2f97bb7295d4a7f` | conventional | 8.00 / 20.00 / 32.00 ××× F | 10.00 / 10.25 / 10.50 ✓×× | 9.00 / 9.84 / 10.69 ✓✓× | 0.66 / 0.06 |
| `507871478296aca5` | conventional | 8.00 / 20.00 / 32.00 ××× F | 8.00 / 20.00 / 32.00 ××× F | 8.00 / 20.00 / 32.00 ××× F | 25.82 / 22.66 |
| `c67f9a0ddf06b995` | conventional | 8.00 / 20.00 / 32.00 ××× F | 8.00 / 20.00 / 32.00 ××× F | 10.00 / 10.24 / 10.48 ××× | 24.26 / 7.97 |
| `fd5274d623590e07` | tandem | 11.70 / 18.75 / 25.81 ✓✓× | 11.39 / 18.61 / 25.84 ✓✓× | 11.13 / 18.49 / 25.86 ✓✓× | 20.00 / 69.74 |
| `80ace1f2a99bf05c` | tandem | 12.04 / 18.95 / 25.86 ×✓× | 11.75 / 18.81 / 25.88 ×✓× | 11.48 / 18.69 / 25.89 ×✓× | 35.01 / 0.14 |
| `8a3b8bb973479795` | tandem | 11.73 / 18.71 / 25.70 ✓✓× | 11.42 / 18.56 / 25.69 ✓✓× | 11.16 / 18.42 / 25.69 ✓✓× | 20.05 / 25.97 |
| `5336941f0df80a9b` | tandem | 11.99 / 18.94 / 25.90 ✓✓× | 11.70 / 18.80 / 25.91 ✓✓× | 11.42 / 18.67 / 25.93 ✓✓× | 19.11 / 25.08 |
| `d0b2442c9bb8cf25` | tandem | 12.09 / 19.07 / 26.04 ×✓× | 11.80 / 18.92 / 26.05 ×✓× | 11.53 / 18.80 / 26.06 ×✓× | 30.82 / 0.49 |
| `2ab31c1d5195c746` | twin-fin | 10.84 / 13.72 / 16.61 ×✓× | 10.58 / 13.30 / 16.01 ××× | 10.36 / 12.94 / 15.53 ××× | 7.37 / 29.64 |
| `c87bef46fc6a7191` | twin-fin | 10.43 / 13.52 / 16.62 ✓✓× | 10.16 / 13.10 / 16.05 ✓✓× | 9.93 / 12.74 / 15.56 ✓✓× | 23.39 / 41.34 |
| `23832628c9f4800f` | twin-fin | 10.43 / 13.52 / 16.62 ✓✓× | 10.17 / 13.10 / 16.03 ×✓× | 9.94 / 12.74 / 15.54 ×✓× | 20.48 / 3.76 |
| `41b3fbde2fc6ad1a` | twin-fin | 10.93 / 13.85 / 16.77 ×✓× | 10.67 / 13.42 / 16.17 ×✓× | 10.45 / 13.06 / 15.67 ××× | 40.44 / 9.85 |
| `f3f47efde7b66686` | twin-fin | 10.69 / 13.58 / 16.48 ✓✓× | 10.44 / 13.16 / 15.89 ×✓× | 10.21 / 12.81 / 15.41 ×✓× | 27.19 / 28.58 |

### Cause of the site rejections

The neutral-control envelope estimates a level-flight speed interval by equating lift to weight and comparing projected thrust with drag. The actual trim then solves for six force and moment residuals subject to surface and throttle bounds. The polar sweep advances in 1 m/s increments from 8 to 32 m/s. In this conventional sample, the first feasible point often moved by a whole sweep increment while the upper power crossing moved continuously. Four conventional rows had no covered interval at the site. Five other conventional rows all had residual backward force at the estimated upper speed of **0.53–0.98% of weight** against the 0.50% limit, with effectively zero available extra thrust in the table at the returned trim. `379de915dc221cda` was only **0.03 percentage points** outside the force limit and flew after shortening the interval. [Polar envelope](../../runtime/envelope.py) · [Constrained trim](../../runtime/trim.py)

All five tandems failed the upper trim at every density. At the site, the returned upper trims had backward force deficits of **19.11–35.01% of weight** and **0.21–0.58 N** of tabulated thrust still available. For three designs, the scaled pitch-moment residual was **25.08–69.74%** in magnitude. Three of the five passed the shorter-interval run at all densities.

All five twin-fin designs failed upper trim at every density. At the site, each returned upper solution had at least one surface at its allowed limit, and scaled pitch-moment error ranged from **3.76% to 41.34%** in magnitude. The one twin-fin with passing low and middle site trims, `c87bef46fc6a7191`, failed the new 11.63 m/s intermediate probe in the shorter interval. Its force and moment residual maxima there were **1.83% and 0.96%**, respectively. A returned constrained solution shows the gate failure and any limit the solver reached. These measurements leave open whether a different initialization or a continuation solve would find additional equilibria.

### Step sub-checks where a flight ran

The table shows actual truth flight telemetry. The minimum acceptable signed roll and pitch peaks are 0.60° each. The three recovery limits are 5% of trim speed for body-velocity error, 6°/s for the largest body-rate error, and 1° for the largest roll/pitch error. Every truth case was finite, stayed in-grid, and passed every sub-check. [Step-test implementation](../../runtime/sim.py)

| Density | Design | Trim m/s | Signed peak roll / pitch ° | Final velocity error % | Final max rate °/s | Final max attitude error ° | RK4 lookup speed range m/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.1705 | `4ad3917b303ae153` | 10.000 | 1.432 / 2.921 | 2.351 | 0.051 | 0.180 | 9.361–10.000 |
| 1.1705 | `4ad3917b303ae153` | 10.121 | 1.459 / 2.880 | 2.284 | 0.056 | 0.193 | 9.486–10.121 |
| 1.1705 | `4ad3917b303ae153` | 10.242 | 1.483 / 2.844 | 2.321 | 0.058 | 0.191 | 9.606–10.242 |
| 1.2250 | `03c3ae706a88c863` | 10.000 | 1.403 / 2.926 | 2.022 | 0.064 | 0.186 | 9.383–10.000 |
| 1.2250 | `03c3ae706a88c863` | 10.233 | 1.446 / 2.892 | 2.093 | 0.055 | 0.169 | 9.610–10.233 |
| 1.2250 | `03c3ae706a88c863` | 10.467 | 1.476 / 2.852 | 2.145 | 0.062 | 0.199 | 9.833–10.467 |

The surrogate had exactly two flown failures, both conventional at 1.225 kg/m³. `72596793e8f0d6f4` had `step_test_outside=[true,false,false]` because the 8.189 m/s probe dipped to **7.449 m/s**, 0.551 m/s below the lower grid knot, and passed every other sub-check. SIM §6.5 allows and logs this low-speed excursion during game flight. `4ad3917b303ae153` had `step_test_outside=[false,false,false]` and failed only recovery at the 9.376 m/s probe, with **6.752%** body-velocity error against **5%**. This also illustrates why the previous surrogate cohort could have a genuinely step-test-driven loss even when the site truth loss occurs before the step. [Simulator envelope policy](../../../docs/plan-sim.md#65-the-models-validity-envelope)

## Tolerance provenance

All six values enter this repo in `ecaf151` as reference-test project choices. I found related published criteria and tuning guidance, with no direct published match for these six numbers or their combined test. MIL-F-8785C is a piloted-airplane specification that the repo uses for **Tier 2** handling qualities. The public MIL-STD-1797 record identifies the scope of the standard. NASA research applying MIL-STD-1797 describes bandwidth versus effective delay and low-order equivalent fits to pilot-input responses. These metrics require their own input and evaluation procedures. [MIL-F-8785C text](https://studylib.net/doc/27972906/mil-f-8785c-05nov1980--flying-qualities-of-piloted-airplanes) · [MIL-STD-1797 record](https://quicksearch.dla.mil/qaDocDetails.aspx?ident_number=70037) · [NASA bandwidth analysis](https://ntrs.nasa.gov/api/citations/19970001693/downloads/19970001693.pdf#page=29) · [NASA low-order response fits](https://ntrs.nasa.gov/citations/20000103558) · [Aerodeck label spec](../../../docs/plan-aerodeck.md#9-flyability-labels)

| Constant | Project value and measured quantity | Closest published guidance |
| --- | --- | --- |
| `STEP_ANGLE_TOL` | 1° maximum absolute roll/pitch error at 6 s | MIL-F-8785C §3.2.2.1.3 addresses sustained pitch oscillation for precise Category A tasks. PX4 tunes the integrator to remove persistent commanded-versus-actual offsets. [MIL-F-8785C §3.2.2.1.3](https://studylib.net/doc/27972906/mil-f-8785c-05nov1980--flying-qualities-of-piloted-airplanes) · [PX4 attitude tuning](https://docs.px4.io/main/en/config_fw/pid_tuning_guide_fixedwing#tune-pitch) |
| `STEP_SPEED_FRAC_TOL` | 5% for `‖[u,v,w]final − [u,v,w]trim‖ / Vtrim` | ArduPilot TECS tunes commanded airspeed and altitude by reviewing their trajectories and adjusting the energy-control response. Its airspeed tracking metric is scalar, while this variable includes body-velocity direction error. [ArduPilot TECS tuning](https://ardupilot.org/plane/docs/tecs-total-energy-control-system-for-speed-height-tuning-guide.html) |
| `STEP_RATE_TOL` | 6°/s maximum absolute final p, q or r error | MIL-F-8785C §§3.2.2 and 3.3.1 constrain modal damping and response dynamics. ArduPilot pitch-rate limits apply to the controller's demanded rate. Neither supplies a 6°/s recovery bound for all three axes. [MIL-F-8785C §§3.2–3.3](https://studylib.net/doc/27972906/mil-f-8785c-05nov1980--flying-qualities-of-piloted-airplanes) · [ArduPilot Plane pitch-rate parameters](https://ardupilot.org/plane/docs/parameters-Plane-stable-V4.2.3.html#ptch2srv-rmax-up-pitch-up-max-rate) |
| `STEP_DURATION` | 6 s total, with command from 0.5 to 2.0 s and 4 s of recovery | PX4 starts from a 0.5 s outer-loop time constant for pitch and roll and adjusts for the aircraft. MIL-F-8785C §3.3.4 and Table IXa use class- and phase-dependent time to achieve a bank-angle change. These give ways to define response time, with no 6 s pulse-and-recovery prescription. [PX4 outer-loop time constant](https://docs.px4.io/main/en/config_fw/pid_tuning_guide_fixedwing#adjusting-the-time-constant-of-the-outer-loop) · [MIL-F-8785C §3.3.4](https://studylib.net/doc/27972906/mil-f-8785c-05nov1980--flying-qualities-of-piloted-airplanes) |
| `STEP_TRACKING_FRACTION` | 20% of the command, signed peak ≥0.60° on each axis during the pulse at 10 Hz | PX4 tunes roll and pitch separately toward their setpoints. MIL-F-8785C Table IXa measures time to reach a specified bank change. Neither uses the largest signed 20% excursion as the acceptance criterion. [PX4 roll/pitch tuning](https://docs.px4.io/main/en/config_fw/pid_tuning_guide_fixedwing#tune-roll) · [MIL-F-8785C Table IXa](https://studylib.net/doc/27972906/mil-f-8785c-05nov1980--flying-qualities-of-piloted-airplanes) |
| `STEP_ANGLE` | +3° simultaneous roll and pitch reference change | MIL-F-8785C §3.3.4 exercises roll in both directions with pitch control fixed. PX4 establishes and tunes each axis separately. The simultaneous local perturbation is specific to this LQR regression screen. [MIL-F-8785C §3.3.4](https://studylib.net/doc/27972906/mil-f-8785c-05nov1980--flying-qualities-of-piloted-airplanes) · [PX4 baseline maneuvers and axis tuning](https://docs.px4.io/main/en/config_fw/pid_tuning_guide_fixedwing#establishing-the-airframe-baseline) |

## Density consistency

- Both `build` and `build_from_tables` enter `_assemble`. It constructs the powertrain at the requested density and passes that density to envelope estimation, trim, finite-difference linearization and linear labels. LQR uses the resulting density-specific `A/B` and trim speeds. The step test passes the same density through `fly`, every RK4 stage and rigid-body forces. Thrust and torque are interpolated from the already density-specific powertrain table. [Shared builder](../../runtime/builder.py) · [Powertrain](../../analytic/powertrain.py) · [LQR](../../runtime/control.py) · [RK4](../../runtime/sim.py) · [Force assembly](../../runtime/deck.py)
- At every density the two paths' thrust, torque, current and electrical-power tables agreed element-for-element. From 1.1117 to 1.1705 kg/m³ the maximum absolute table changes were **1.030 N, 0.01686 N⋅m, 1.118 A and 19.42 W** respectively. From 1.1117 to 1.225 they were **1.985 N, 0.03250 N⋅m, 2.162 A and 37.54 W**. Identical powertrain tables can produce different trimmed thrust when the decks choose different speeds and controls.
- The coefficient tables themselves are reused across density. The truth generator uses AeroSandbox’s default sea-level operating-point atmosphere for the speed-indexed Reynolds and Mach inputs. The surrogate predicts that same schema from the raw design. Both apply site density to dynamic pressure during deck derivation and flight. A density-dependent Reynolds correction would be a separate modeling change. The two aero sources also give different neutral points, which feed the shared battery balance and CG model. [Truth generator](../../truth/generator.py) · [Surrogate assembly](../../runtime/builder.py) · [Neutral points](../../runtime/envelope.py) · [Mass and balance](../../analytic/mass.py)

## Measured options

The counterfactuals use the same 20 designs per column. Each cell is the number that passed. The first count is the truth flight screen, and a parenthesized number gives the count with validity, battery fit, balance and RK4 margin when it differs. The final column requires a single design to pass at every density.

| Diagnostic option | 1.1117 kg/m³ | 1.1705 kg/m³ | 1.225 kg/m³ | All three densities |
| --- | ---: | ---: | ---: | ---: |
| Current gate | 0/20 | 1/20 | 1/20 | 0/20 |
| Apply REPORT #3 headroom to the default probe grid, retaining its coverage predicate | 0/20 | 1/20 | 1/20 | 0/20 |
| When the low and middle trims pass and the upper trim fails, use the passing midpoint as the new upper endpoint and rerun the three-probe gate | 4/20 | 5/20 | 8/20 (7/20) | 3/20 |
| Remove the step test from the gate and keep trim, linear Tier 1 and LQR | 0/20 | 1/20 | 1/20 | 0/20 |

At the site the midpoint option passed **2/10 conventional, 3/5 tandem and 0/5 twin-fin**, up from **1/10, 0/5 and 0/5**. It recovered `379de915dc221cda` and the three tandem designs with two passing baseline trims. All retained the other physical gates. The three tandems also passed at every density. The 1.225 kg/m³ twin-fin pass on the shortened interval failed battery balance. A production version of the shortened interval would need to bound operation by the rederived trim interval and evaluate a consistent way to find endpoints.

**OPEN** Whether a shorter verified trim interval is acceptable for admission and what interval coverage to require. The counterfactual reused an existing probe as its endpoint and introduced no new speed threshold or tolerance. The small fixed site-bank sample does not establish how the options would affect either complete bank. The lower-edge surrogate excursion also exposes an open policy choice about aligning step-test lookup exits with the simulator's allowed low-speed operation.

## Reproduce

From the repository root, assemble the deployed checkpoint if absent and install the existing extras. The output JSON holds both sources' trim speeds, trim residual vectors, angles, rates, recovery errors, grid-exit flags and exact per-speed verdicts, including the counterfactuals. [Checkpoint assembly](../../checkpoints/README.md) · [Diagnostic source](../step_diag.py)

```sh
uv sync --extra aero --extra data --extra dev
uv run python -m aerodeck.validate.step_diag --workers 8 --out runs/step-diag/density.json
```
