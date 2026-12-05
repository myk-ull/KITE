# MLP #3: attacker vs interceptor (spec, in progress)

Two MLPs in an adversarial game. The **attacker** tries to reach a marker; the **interceptor** tries to tag the
attacker before it gets there. MLP #1 (`models/fly/`) and MLP #2 (`models/track/`) stay unchanged.

## Decisions (with the user, 2026-12-04)
| topic | decision | status |
|---|---|---|
| approach | staged: **3a** imitation baselines from scripted experts, then **3b** self-play RL starting from 3a | user |
| arena | **5 × 5 m square room, 3 m tall** | user |
| flying space | safety fence 0.5 m from each wall → **4 × 4 m**; game heights **0.3–2.0 m** (fence allows 2.5 m; Flow deck tracking degrades above ~2 m) | derived |
| catch rule | interceptor wins within **0.5 m horizontal distance** of the attacker, at any height difference (a vertical cylinder, so hiding above/below is not possible; above the 0.4 m safety separation and the ±10–20 cm drift); round ends, both land. No physical contact. | default, not yet confirmed |
| attacker wins | within **0.15 m** of the marker | default, not yet confirmed |
| timeout | counts as a successful defence | default, not yet confirmed |
| speeds | both **0.5 m/s** top speed (matches MLP #2); > 0.7 m/s for 0.2 s is a foul (= crash) | default, not yet confirmed |
| attacker | **dodges** (sees the interceptor) | default, not yet confirmed |
| observations | own state, opponent position + velocity, marker, arena walls | default |

## Steps
**Stage 0: the game**
1. Game in cfsim: 2 drones + marker in the arena above, random starts; win/lose/timeout rules above.
2. Game view in mission control: both drones, marker, 0.5 m tag circle.

**Stage 3a: imitation baselines**
3. Interceptor expert: lead pursuit (aims where the attacker will be), built on TrackingExpert.
4. Attacker expert: heads for the marker, swerves when the interceptor closes in.
5. Balance the experts so each wins 30–70 % of rounds.
6. BC + DAgger: interceptor warm-started from MLP #2, attacker from MLP #1. Pass bar: each within a few % of its
   expert's win rate (pre-registered before training).

**Stage 3b: adversarial loop**
7. Self-play RL trainer on batched cfsim; rewards: catch / reach + small shaping; opponents sampled from a pool of
   past versions.
8. Alternate rounds (interceptor, attacker, ...); each round's checkpoint joins the pool.
9. Score against the frozen 3a versions (catch rate vs scripted attacker, reach rate vs scripted interceptor) plus
   safety (no crashes, smooth commands). Pass bars pre-registered.

### Rewards for the self-play loop (step 7) — user requirement: crashing is very bad, taking longer is a little bad
Round limit T_max = 20 s (4 × 4 m flying space at 0.5 m/s: the longest straight run is ~11 s). Time penalty
c = 0.01 per second for both sides, so the most time can ever cost is c · T_max = 0.2.

| outcome (ends the round) | attacker | interceptor |
|---|---|---|
| attacker reaches the marker (≤ 0.15 m) | **+1** | **−1** |
| interceptor tags the attacker (≤ 0.5 m) | **−1** | **+1** |
| timeout (20 s) = successful defence | **−0.5** | **+0.5** |
| this drone crashes | **−5** | **−5** |
| the *other* drone crashes | same as timeout (−0.5) | same as timeout (+0.5) |
| every second the round lasts | −0.01 | −0.01 |

"Crash" = cfsim crash status, tilt > 45°, hitting the floor/ceiling, leaving the geofence (on hardware the safety
layer lands it: the round is lost), leaving the game height band (0.2–2.2 m), or a NaN/inf action. Both crash → both
−5.

Small extras (help learning, cannot change who wins):
* **Progress shaping**, potential-based (F = γΦ(s') − Φ(s), so it cannot change the best strategy): attacker Φ =
  −distance to the marker; interceptor Φ = −distance to the attacker. Scaled so it adds at most ±0.1 per round,
  annealed to 0 over the first half of training.
* **Smooth flying**: a tiny penalty on command jerk and on tilt above 20° (≤ 0.05 per round in normal flight), so
  the policies keep flying like the expert and stay flyable on hardware.
* **Stay near 3a**: a decaying KL penalty to the frozen 3a policy early in 3b, so RL starts from sane flying.

Why these numbers are valid (each line becomes a unit test over every finishing time 0 ≤ T ≤ T_max, shaping and
smoothing at their maximum):
* Attacker: reach (0.8 … 1.0) > timeout (−0.7) > tagged (−1.2 … −1.0) > crash (≤ −5).
* Interceptor: tag (0.8 … 1.0) > timeout (+0.3) > attacker reaches (−1.2 … −1.0) > crash (≤ −5).
* No "give up early" exploit: being tagged or losing early is always worse than playing on to the timeout
  (needs c · T_max < 0.5; here 0.2).
* No "crash to end it" exploit: −5 is below every other outcome even with all extras added.
* Faster is better: for the same outcome, a shorter round always scores more (the time penalty is the only thing
  that differs).
* Extras are bounded: shaping is within ±0.1 and smoothing within [−0.05, 0], so between ANY two rounds they can
  shift the comparison by at most 0.1 + 0.1 + 0.05 = 0.25. That is below the smallest gap between outcomes
  (0.3: attacker timeout −0.7 vs tagged at once −1.0), so no extra can flip the order.

Known incentive, accepted: the attacker gains a little (−1 → −0.5) if the interceptor crashes, so it may learn to
dodge near walls. That is legitimate play; the interceptor's own −5 teaches it to avoid walls.

Monitoring during training (stop and inspect if any trips): crash rate above the 3a baseline; mean round length
collapsing toward 0 (suicide) or pinned at T_max (stalling); win rates against the frozen 3a opponents falling;
replays of the top-scoring rounds checked by eye for exploits.

### Guarding against sim exploits (step 7–9) — user requirement: the policies must win the intended game, not by
### exploiting gaps in the simulator; monitor it during training
RL finds simulator bugs readily, and a strategy that wins by exploiting one fails on the real drones.

**Gaps found in cfsim, and the rule that closes each one:**
| gap | risk | rule |
|---|---|---|
| no drone–drone collision model | drones pass through each other | the round ends at the 0.5 m tag long before contact; any true distance < 0.3 m is also a crash for both (should be unreachable; it is a tripwire) |
| downwash between drones is off by default and only an estimate ("ASSUMPTION", drafts.py) | attacker hides directly above/below the interceptor, where the real drone would be shaken by prop wash | the tag is a **vertical cylinder**: horizontal distance ≤ 0.5 m counts as a tag at any height difference, so stacking is a loss, not a hiding place. Downwash is turned on as well. |
| no speed limit (policies command attitude + thrust) | out-running the opponent at speeds never trained or tested, beyond what the Flow deck measures reliably | true speed > 0.7 m/s for 0.2 s = **foul**, scored as a crash (−5). Same for tilt > 30° held 0.2 s (the expert never needs it). |
| estimate ≠ truth (Flow-deck drift) | flying so that the drone's estimate *says* it reached the marker while it didn't (e.g. flying low or tilted where the Flow sensor misreads) | wins and tags are judged on the **true** positions in training; the policies still only observe estimates, as on hardware |
| one fixed physics model | learning a quirk of one parameter set | physics randomisation stays on (mass, motors, battery, sensor noise, latency, drafts, estimator drift), new draw every round |
| fence/safety differ from hardware | exploiting space the real safety layer would not allow | the training env applies the same `SafetyConfig` checks as `deploy/runner.py` (fence, tilt, separation, height band); a test asserts the two agree |
| memorising the opponent | beating one fixed opponent with a trick | opponents are sampled from the pool of past versions + the frozen 3a experts; random start positions, marker and arena |

**Monitoring (I run these during training and stop to inspect if one trips):**
1. **Cross-sim check (strongest exploit detector).** Every checkpoint plays a batch of rounds in a second simulator
   (`refs/crazyflow` via the existing `compare/xsim*` adapters, as in MLP #2's T5). Win rates must match cfsim's
   within a set tolerance; a strategy that wins in cfsim but not in the second sim is exploiting cfsim.
2. **Held-out physics.** Evaluate with physics randomisation widened beyond the training range; real strategies
   degrade gracefully, exploits collapse.
3. **Behaviour envelope.** Per checkpoint: speed, tilt, height, command jerk, motor saturation, time near walls,
   min drone distance. Flag anything outside the 3a experts' envelope.
4. **Truth vs estimate.** Rate of rounds where the estimate-based and truth-based outcomes disagree; a rise means a
   policy is playing the estimator.
5. **Replays by eye.** Every training round: watch the top-scoring, the shortest and the strangest rounds in the game
   viewer.
6. **Win-rate sanity.** Against the frozen 3a opponents the new versions must improve without the crash/foul rate
   rising; win rates swinging to ~100 % suddenly = inspect before continuing.

**Stage 4: real drones**
10. Prerequisites (any time, in parallel): drone 2 set up (firmware 2026.08, address E7E7E7E702), C4 thrust check,
    MLP #1 / #2 flown for real.
11. Real game in mission control with the 0.5 m tag: experts first, then 3a, then 3b.

## Hardware notes
- Real drone 1 (E7E7E7E701): firmware 2026.08, preflight passes; hover thrust ~37 800 at 0.3 m (expert assumes
  41 000; C4 at 1 m pending). Real hover drift ~16 cm in 5 s, inside cfsim's predicted range (median 8.6, p90 17 cm).
