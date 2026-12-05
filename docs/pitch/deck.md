# Airleague pitch draft

## 1. Airleague explores runway-free fixed-wing recovery

- The concept is a quad that captures the fixed-wing in flight so the fixed-wing can recover without a runway. [System overview](../../train/results/2026-12-05/presentation/figures.md#L13)
- Game distances are ×50 room distances, with the same elapsed time. [Scale decision](../plan-tasks.md#L36)

**Figure**

[Conventional fixed-wing render](../../sim/replays/airframes/conventional/row-117-conventional-hero.png). Crop around the airframe for the cover.

**Speaker notes**

Ask what happens at the end of a fixed-wing flight when there is nowhere to land. Airleague explores whether a quad can recover it in the air, starting with simulation and a contact-free hardware demonstration.

## 2. Recovery shifts the problem into the air

- Airborne recovery requires coordinating two moving aircraft. The game gives the fixed-wing a destination with a 7.5 m reach radius. [System overview](../../train/results/2026-12-05/presentation/figures.md#L13) · [Simulator outcomes](../plan-sim.md#L444)
- Blue Mountains terrain uses a 30 m elevation grid. A flat map gives the league a second evaluation setting. [Terrain and benchmark setup](../plan-tasks.md#L60) · [Training records](../../train/results/2026-12-05/README.md)

**Figure**

[Blue Mountains simulation replay](../../sim/replays/sample_interesting.mp4). Open on the terrain view and identify the marker.

**Speaker notes**

The marker gives the fixed-wing a clear objective while we study the coordination problem. The missing measurement for the recovery concept is what happens after the aircraft meet. Secure capture and recovery reliability are TODO.

## 3. The brains choose goals and the flight controllers fly them

- Each brain requests position and velocity at 10 Hz. Low-level controllers fly those requests at 100 Hz. [Control structure](../plan-sim.md#L420)
- The fixed-wing reaches the marker. The quad tags the fixed-wing when the simulated bodies touch in 3D, using the simulator’s true positions. [Simulator outcomes](../plan-sim.md#L444) · [Tag decision](../plan-sim.md#L658)
- A timeout now pays 0 to each side, and a vehicle’s own crash or foul still costs 5 reward points. [Terminal payoff decision](../plan-sim.md#L662)

**Figure**

[System architecture](../../train/results/2026-12-05/presentation/system_architecture.png). Point to the brain and flight controller boxes before showing the training loop.

**Speaker notes**

The controllers turn a brain’s requested motion into flight, subject to the simulator’s envelope limits. The revised scoring removes the reward for waiting out the clock or for the other vehicle crashing.

## 4. Learned aerodynamics feed a batched GPU simulator

- Aerodeck turns a design vector into aerodynamic tables for flight in six degrees of freedom. Its training dataset contains 90,112 designs generated from a reference aerodynamic model. [Simulator decisions](../plan-tasks.md#L25) · [Aerodeck report](../../aerodeck/REPORT.md#what-exists-now)
- Antioch logged 11.9k transitions/s at 4,096 lanes per map and 51.6k at 16,384. Aether’s median was 6.4k transitions/s in the plotted league run. [Antioch smaller run](../../runs/league-antioch5/training.log#L63) · [Antioch larger run](../../runs/league-antioch6/training.log#L9) · [Aether metrics](../../train/results/2026-12-05/league_aether/metrics.jsonl#L64-L77)
- On an M4 Max CPU at 4,096 lanes, the rollout with both brains’ inference went from 741.7 to 620.5 ms per decision after optimizing aerodynamic lookups. [Simulator profiling](../../sim/perf.md#changes-and-cpu-timings)

**Figure**

[League throughput](../../train/results/2026-12-05/presentation/throughput.png). The bars are league training rates. The CPU result comes from a separate rollout benchmark.

**Speaker notes**

Changing the geometry changes the flight model that the simulator uses for that airframe. The surrogate makes it practical to screen designs in batches, and the higher-fidelity aerodynamic model is used to check promising candidates.

## 5. The league starts by copying teachers

- Both brains begin with behavior cloning and then learn against a pool of teachers, copies and past checkpoints. A fixed opponent panel measures progress. [League plan](../plan-tasks.md#5-self-play-how-it-stays-the-edge-and-does-not-collapse)
- The aether fixed-wing copy was 1.6–2.6 percentage points behind its teacher across the two maps. The quad copy trailed by 12 points on both, so the overall imitation gate remained unmet. [Aether imitation check](../../train/results/2026-12-05/league_aether/g3.json#L1-L13) · [Gate criteria](../../train/league/bars.md)
- The teacher balance check was report-only. In the 256-episode-per-map confirmation, the fixed-wing reached in 137 episodes on Blue Mountains and 111 on flat. The quad tagged in 72 and 101, respectively. [Balance decision](../plan-sim.md#L660) · [Teacher confirmation](../../train/results/2026-12-05/gates/g1_report.jsonl)

**Figure**

[Teachers versus imitation copies](../../train/results/2026-12-05/presentation/g3_win_rates.png). Start with the aether rows.

**Speaker notes**

The teachers give each brain a starting policy. Keeping those opponents fixed during evaluation lets us tell whether a new checkpoint improved even while its training opponents change.

## 6. One unchecked update broke fixed-wing guidance

- Against a frozen quad teacher, fixed-wing reaches fell from 63 of 128 episodes at imitation to 1 of 128 by league update 10 in the original run. [Aether full-episode evaluations](../../train/results/2026-12-05/league_aether/evals.jsonl#L2-L4)
- A checkpoint probe measured a policy shift of 14.85 nats per decision against a 0.045-nat stop threshold. The check ran before the update, so the first step escaped it and the log stayed near zero. [Checkpoint diagnosis](../../train/league/residual_collapse.md#L3)
- The committed fix checks each candidate step after applying it and rolls back steps that exceed the budget. The commit reports a short aether canary at 51%, 55% and 60% reach across three updates. [Optimizer fix](../../train/ppo.py#L170) · [Commit report](https://github.com/myk-ull/airleague/commit/42f83de0789a1c3a16729a6e948649199910e1f0)

**Figure**

[Held-out league outcomes](../../train/results/2026-12-05/presentation/league_evaluation.png). Show the fixed-wing panel as the pre-fix run.

**Speaker notes**

Swapping in only the updated brain reproduced the reach drop with the plain flight controller, which located the fault above the learned pilot correction. The canary reports early rollouts. Sustained post-fix performance against the fixed panel is TODO.

## 7. League outcomes can reshape the airframe

- The outer search held both brains fixed while it scored new airframes on 24 matched starts per map, using reach rate minus own-crash rate. [Co-design run setup](../../runs/codesign-mps-all/report.md#L3-L5)
- The selected tailless design shortened the span from 2.46 m to 2.21 m while increasing wing area from 0.603 to 0.696 m². [Airframe measurements](../../runs/codesign-mps-all/report.md#airframe-measurements)
- The selected design reached in 87.5% of games versus 81.2% for the best bank baseline on the same search panel. The selected design also passed the reference aerodynamic checks. [Head-to-head results](../../runs/codesign-mps-all/report.md#final-head-to-head) · [Reference checks](../../runs/codesign-mps-all/report.md#truth-checks)

**Figure**

Show the [baseline render](../../runs/codesign-mps-all/baseline.png) beside the [evolved render](../../runs/codesign-mps-all/evolved.png). Use the top views to compare span and wing area.

**Speaker notes**

The outer loop changes the shape, and the game supplies the score that ranks it. The same starts were used to choose and report the design, so the performance gain on fresh starts is TODO.

## 8. The flight envelope cut fixed-wing failures in simulation

- With noise on the fixed-wing’s goals, physical failures fell from 299 to 17 across two maps with 192 matched starts each. [Matched safety evaluation](../../train/sanity/safety.md#one-noisy-teacher-at-a-time)
- With clean teachers, fixed-wing crashes went from 14 to 0 on each map. Most of the reduction appeared as additional timeouts. [Clean teacher results](../../train/sanity/safety.md#clean-teachers)
- Clean quad crashes went from 3 to 1 on Blue Mountains and from 3 to 4 on flat. [Clean teacher results](../../train/sanity/safety.md#clean-teachers)

**Figure**

[Matched safety-layer results](../../train/results/2026-12-05/presentation/safety_layer.png). Show the fixed-wing bars first, then point out the mixed quad result.

**Speaker notes**

The comparison holds starting conditions and noise draws fixed, so it measures the effect of the simulator’s safety layer in that workload. It gives us evidence for fewer fixed-wing failures under noisy goals and leaves the quad’s foul rate open.

## 9. The room demo stages a contact-free approach

- The Tello follows a scripted version of the fixed-wing’s path and the Crazyflie represents the quad. The stage design calls for a 0.5 m separation guard in room units. [Tello plan](../plan-tello.md#L7) · [Stage guard decision](../plan-sim.md#L659)
- In a recorded Crazyflie flight, moving-path tracking error was 10.76 cm RMS over 1,929 samples, measured from the onboard position estimate to the commanded path. [Recorded tracking](../../quadcopter/reports/sim2real.md#recorded-tracking)
- **TODO** Record the guarded two-drone run and verify minimum separation with an independent position measurement. The checked-in launcher default differs from the stage spec. [Launcher default](../../real/live/stage.py#L183) · [Rehearsal plan](../../real/REHEARSAL.md#L3)

**Figure**

[Recorded Crazyflie tracking](../../quadcopter/reports/sim2real_recorded_flights.png). Use the left panel and identify it as a solo flight. A [separate Crazyflie flight video with simulation overlay](../../real/logs/2026-12-05/20261205-150908_ui_student/overlay/preview_real_plus_sim.mp4) is the backup clip.

**Speaker notes**

On stage the Tello stands in for the fixed-wing, and the separation guard represents the tag. The flight data on this slide verifies that the Crazyflie ran its low-level controller on hardware. The full guarded demo remains a rehearsal milestone.

## 10. The next milestone is repeatable recovery evidence

- **TODO** Evaluate both brains after the optimizer fix against the fixed opponent panel and report reach, tag and crash rates. [League evaluation plan](../plan-tasks.md#L109) · [Checkpoint diagnosis](../../train/league/residual_collapse.md#minimal-fix)
- **TODO** Rerun the selected airframe and baseline on fresh matched starts. The search result used the same 24 starts per map for selection and reporting. [Search panel](../../runs/codesign-mps-all/report.md#L3-L5) · [Verification log](../../train/codesign/verify/20261205-162628/run.log)
- **TODO** Meet the target of 3 clean stage rehearsals under the separation guard. Actual fixed-wing capture and safe recovery are subsequent validation milestones. [Rehearsal target](../plan-tasks.md#L124-L126) · [Stage guard decision](../plan-sim.md#L659)

**Figure**

[Airframe comparison viewer](../../sim/replays/airframes/truth-bank/compare.html). Close on the spread of airframe layouts available for further validation.

**Speaker notes**

The engineering question is whether the software gains hold on fresh starts and whether the room demonstration is repeatable. The product question follows from that evidence. Can the quad safely recover a real fixed-wing in flight?
