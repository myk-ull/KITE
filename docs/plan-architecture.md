> **Superseded (Sat 5 Dec).** Kept for history; current plan: [plan-tasks.md](plan-tasks.md), simulator:
> [plan-sim.md](plan-sim.md). Replaced here: the 3-DOF fixed-wing (now full 6-DOF), the ±70 m arena and room-sized
> game (now full engagement at real scale over real terrain), the fixed-wing speed cap (dropped), self-play as a
> stretch (now the plan of record), radar corruption (dropped), the module layout and the framing.
> **Still in force** (referenced from other docs): truth for outcomes while each vehicle sees its own estimate;
> scale room ↔ game ×50 in length, ×1 in time (D2, now plan-tasks P1); height bands Tello ≥ 1.3 m, Crazyflie
> ≤ 1.0 m in the room (D3, now plan-tasks P2); every quad Goal passes `goal_guard()`.

# plan-architecture.md: how everything fits (hackathon, Sat 5 Dec)

One page that every module owner works from. If you change an interface, change it here first.
This supersedes the attacker side of `plan-intercept.md` (the attacker is now the fixed-wing, played on the real
day by a choreographed Tello). Its reward table and anti-exploit sections still apply (referenced below).
v2: folded in an independent review against the code (2026-12-04 night) and the airframe canary results.

## The pitch, in three edges
1. **Policy-native airframe**: the attacker's airframe is a parameterised model fitted *together with* its policy.
   Honest wording for what Saturday delivers: *performance-envelope co-design* (wing loading, aspect ratio,
   drag, thrust-to-weight, roll authority), with stability and control checked offline by a flyable gate.
2. **Adversarial RL with a verifiable outcome**: attacker vs interceptor, caught/reached judged from sim truth.
3. **Physical demo**: a real Crazyflie interceptor running the trained brain against a Tello that replays a chosen
   attack from the sim. The Tello is open loop (it does not react); say so in the pitch.

## The rules that stop chains falling apart
1. **One brain interface.** The brain sees only `Track` messages and outputs only `Goal` messages. Sim and real build
   them with the *same* functions (`radar.py`, `obs.py`, `goal_guard()`). Nothing else crosses.
2. **Sim-to-real lives in the low level only.** On the Crazyflie the low level is Ethan's MLP #2 (fixed). In the game
   sim it is `cf_model.py`, a model of "MLP #2 + Crazyflie + Flow deck" that outputs **both** the true position and
   the drone's own estimate (truth + scale/drift error). The brain always sees the estimate; the outcome always
   uses truth. That is exactly what happens on the real drone.
3. **One scale, one place.** The game runs at full scale. Room ↔ game ↔ each drone's takeoff frame happens only in
   `frames.py`.
4. **Every Goal passes `goal_guard()`.** One shared function, used by `cf_model` and by the real bridge: speed cap,
   fence clamp, position integrated from the commanded velocity. The runner does not fence-check callable targets
   (`deploy/runner.py:474`), so this is the only fence for brain Goals.

## Decisions to confirm tonight
| # | Decision | Proposal | Why |
|---|---|---|---|
| D1 | Fixed-wing fidelity in training | **3-DOF point mass: port skysim's `aircraft.py` only** | Pilot commands bank / load factor / throttle. Geometry enters through named point-mass numbers computed offline (canary below). RL on individual control surfaces needs 6-DOF: a non-goal for Saturday. |
| D2 | Scale | **λ = 50 (1 room m = 50 game m), τ = 1 (real time)** | No time warping: every rate and lag is the same number in sim and real. Game box = (room fence half-width − 0.3 m) × 50. With MLP #2's trained volume (3.4 × 3.4 m, `plan-track.md:198`) that is **±70 m**. Measure the room tonight and pass an explicit `RoomConfig` (default is ±3 m with a 1.5 m margin, `deploy/safety.py:51-54`). Room x = game East, room y = game North. |
| D3 | Height bands (safety + game) | **Interceptor 15–50 m game (0.3–1.0 m room); attacker ≥ 65 m game (≥ 1.3 m room)** | The Tello is invisible to the safety layer (`deploy/safety.py:94` only covers Crazyflies). Disjoint bands, enforced in `arena.py` and the bridge, mean no physical contact; catches are judged horizontally. The Crazyflie holds position on a catch. |
| D4 | Win rules | **Catch: 25 m horizontal (0.5 m room). Reached: attacker within 7.5 m horizontal of the marker (0.15 m room). Interceptor keep-out: 40 m around the marker (0.8 m room); entering it is a foul. Timeout = defended.** | Without the keep-out, parking on the marker wins every game (40 > 25 + 7.5, so camping is impossible). The marker is on the floor and the attacker flies ≥ 65 m, so "reached" must be horizontal. |
| D5 | Interceptor speed | **Goals carry a velocity ≤ 25 m/s game (0.5 m/s room)** | MLP #2's 0.5 m/s is a clamp on the target velocity only (`runtime/mlp.py:136-142`); the drone itself can reach 1.1 m/s per axis toward a far target (`runtime/expert.py:17,51`). MLP #2 was trained on smooth targets at 0.1–0.5 m/s (`plan-track.md:91`), so `goal_guard()` keeps Goals there. |
| D6 | Attacker speed | **Cap attacker airspeed at 20 m/s (0.8 × interceptor)**, or make "the attacker outruns PN" the story | Default skysim thrust gives ~25 m/s top speed (`aircraft.py:150-153`), equal to the interceptor cap, so co-design would just outrun it. |
| D7 | Planned path | **Teachers → BC brains → co-design scored against the BC interceptor. PPO self-play is the stretch.** | Two hours is not enough to make PPO self-play on two transformers the plan of record. |
| D8 | Sim on GPU | **New PyTorch game sim; skysim stays as the numpy reference** | Canary: skysim runs ~435k env-steps/s in one numpy process. Fine for sweeps, too slow for RL. |

## Diagram 1: runtime data flow (sim and real share the middle)

```mermaid
flowchart LR
  subgraph SIM["GAME SIM: intercept/game (PyTorch, GPU, game frame)"]
    direction TB
    FWG["fw_guidance.py (new, ~60 lines)<br/>Goal to bank, load, throttle<br/>per-env stall speed"]
    FWP["fixedwing.py<br/>port of skysim aircraft.py"]
    CFM["cf_model.py<br/>Crazyflie + MLP #2 response"]
    ATRUTH(["attacker truth"])
    CTRUTH(["interceptor truth"])
    CEST(["interceptor estimate<br/>truth + scale and drift error"])
    ARENA["arena.py<br/>outcome from truth only"]
    FWG --> FWP --> ATRUTH
    CFM --> CTRUTH
    CFM --> CEST
    ATRUTH --> ARENA
    CTRUTH --> ARENA
  end

  subgraph SHARED["IDENTICAL CODE IN SIM AND REAL"]
    direction TB
    RAD["radar.py<br/>noise, latency, dropout, jamming"]
    OBS["obs.py<br/>Track history to normalised tokens"]
    BRAIN["brain<br/>GRU or transformer, same arch both sides"]
    GUARD["goal_guard()<br/>speed cap, fence clamp"]
    RAD --> OBS --> BRAIN --> GUARD
  end

  subgraph REAL["REAL ROOM: intercept/bridge + deploy"]
    direction TB
    CF["Crazyflie<br/>MLP #2 at 100 Hz"]
    CFLOG(["stateEstimate<br/>runner logs 0:6"])
    PLAN(["choreography plan<br/>(Tello telemetry as a check)"])
    TELLO["Tello<br/>open loop"]
    CF --> CFLOG
  end

  ATRUTH --> RAD
  CEST -->|"self Track (sim)"| OBS
  CFLOG --> UP["frames.py<br/>takeoff to room to game, x50"] -->|"self Track (real)"| OBS
  PLAN --> UP2["frames.py<br/>room to game, x50"] --> RAD
  BRAIN -->|"sim: attacker Goal"| FWG
  GUARD -->|"sim: interceptor"| CFM
  GUARD -->|"real: interceptor"| DOWN["frames.py<br/>game to takeoff frame, /50"] --> CF
  REPLAY["chosen sim episode"] --> CHOREO["choreo.py<br/>/50, lead-in from hover"] --> TELLO
  CHOREO --> PLAN
```

Real-side details:
- **Crazyflie self Track**: the runner already logs `stateEstimate` x/y/z and vx/vy/vz in `logs[:, 0:6]`
  (`cfsim/state.py:102-103`); use it, do not open a second log block.
- **Tello Track**: its velocity telemetry is too coarse to integrate at 0.36 m/s, so the choreography plan is the
  Tello Track by default (telemetry only as a sanity check). It goes through `radar.py` like the sim attacker, so
  jamming and dropouts on stage are the same code as in training.
- **Real outcome**: there is no truth source in the room. Judge by the Crazyflie estimate vs the plan, plus video,
  and say so.
- **Runner integration**: targets are in each drone's takeoff frame (`deploy/runner.py:25`); the target callable runs
  inside the 100 Hz loop (`deploy/runner.py:931`), so brain inference runs in its own thread and the callable returns
  the last Goal, extrapolated `pos += vel·dt`. Set `flight_time_s` from the episode length (default 12 s,
  `deploy/runner.py:340`).

## Contracts (`intercept/contracts/`, frozen v0 tonight, owner: architect)
Every module imports these; `CONTRACT_VERSION` is checked at load, like cfsim checks the firmware tag.

| Message | Fields (game frame: ENU metres, origin = room centre on the floor × 50) | Tensor |
|---|---|---|
| `Track` | `pos[3]`, `vel[3]`, `valid` (0/1), `age_s` | `(N, 8)` per body per tick |
| `Goal` | `pos[3]`, `vel[3]`. The brain outputs a bounded velocity; `goal_guard()` integrates `pos` from it, starting at the self estimate, and clamps to the fence. After `frames.py` it is the `(N, 6)` target MLP #2's runner accepts. | `(N, 6)` |
| `Static` | `role`, `marker[3]`, `design[D]`: the named, ordered list `DESIGN_FIELDS` below, normalised; zeros for the interceptor | `(N, 4 + D)` |
| `Token` (built only by `obs.py`) | self Track, opponent Track, marker relative position, time left, last Goal; normalisation constants live in `obs.py` | `(N, T=32, 26)` |
| `Outcome` | `winner`, `reason` (caught / reached / timeout / crash / foul), `t_end`, `min_sep` | per episode |
| `Frames` | room ↔ game (λ = 50, τ = 1); Crazyflie takeoff ↔ room (measured offset); Tello takeoff ↔ room (offset + yaw) | functions |

`DESIGN_FIELDS` (D = 10, frozen tonight): `mass_kg, wing_area_m2, span_m, oswald_e, cd0, cl_max, cl_min,
roll_rate_max_rad_s, tau_bank_s, thrust_static_n`. Every other `AircraftParams` field stays at skysim's nominal.

Rates (game time = real time): physics 100 Hz; fixed-wing guidance 50 Hz; Crazyflie low level 100 Hz; tracks
10 Hz; brain 10 Hz. Episode length: 40 s (set the runner's `flight_time_s` to match).

## Repo layout (one package, one owner per folder)
Existing folders stay as they are. All new work lives in `intercept/`, so nobody edits anyone else's files and
everything meets in `intercept/contracts`.

```
cfsim/ deploy/ runtime/ ui/ calib/ ...   existing Crazyflie stack (Ethan); MLP #2 unchanged
skysim/                                  existing fixed-wing sim: numpy REFERENCE (and canary flyer), not in training
intercept/
  contracts/   messages.py frames.py obs.py guard.py version.py          architect (frozen v0 tonight)
  game/        fixedwing.py fw_guidance.py cf_model.py                   sim person
               radar.py arena.py (rules, keep-out, bands, outcome) env.py (batched, device-agnostic)
  airframe/    canary.py (exists) geometry.py aero.py gate.py bank.py -> designs.parquet     aero person
  brain/       gru.py transformer.py teachers.py (lead pursuit; guidance + evasion)          architect
  league/      bc.py codesign.py ppo.py eval_worker.py ckpt_sync.py      architect + sim person
  bridge/      cf_track.py choreo.py tello_link.py live.py               Ethan
  datalog/     schema.py export_parquet.py (sim and real, same columns) -> Alloy     Ethan
  tests/       one test per module against the contracts, with stubs
```

Rule: a module imports `contracts` and its own folder only. `league/` and `bridge/live.py` are where everything
folds together. Code takes a `device` argument (Mac CPU tonight, 3090 or Antioch GPU tomorrow).

## Diagram 2: who does what, in what order

```mermaid
flowchart TD
  C0{{"TONIGHT: contracts v0 + stubs that run<br/>(architect)"}}:::gate

  subgraph SIMP["Sim person: intercept/game on GPU"]
    S1["port skysim aircraft.py to torch<br/>no wind, ice or wing-drop RNG<br/>equivalence test vs skysim"]
    S1b["fw_guidance.py: new truth-based guidance<br/>per-env stall speed"]
    S2["radar.py + arena.py<br/>keep-out, bands, horizontal reach"]
    S3["env.py batched API<br/>stub cf_model, throughput"]
    S4["eval_worker + checkpoint sync"]
    S1 --> S1b --> S2 --> S3 --> S4
  end

  subgraph ETH["Ethan: Crazyflie + hardware"]
    E0["Flow-deck scale fix +<br/>first real MLP #2 flight"]
    E1["fit cf_model from cfsim<br/>estimate + truth outputs"]
    E3["bridge: self Track, goal_guard,<br/>takeoff offsets, brain thread"]
    E3b["Tello flies a scripted line"]
    E4["real loop: CF chases Tello<br/>with the lead-pursuit teacher"]
    E2["datalog + Alloy:<br/>real vs cf_model error terms"]
    E0 --> E4
    E3 --> E4
    E3b --> E4
    E0 --> E2
    E3 --> E2
    E2 --> E1
  end

  subgraph AERO["Aero person: intercept/airframe"]
    A1["geometry to point-mass numbers<br/>structural mass + roll authority<br/>(canary exists)"]
    A2["flyable gate incl.<br/>guidance flies it"]
    A3["design bank parquet"]
    A4["codesign.py outer loop<br/>CMA-ES or MAP-Elites"]
    A1 --> A2 --> A3 --> A4
  end

  subgraph ARCH["Architect: brain + training"]
    B1["GRU + transformer, obs tokens<br/>on stub data"]
    B2["teachers: lead pursuit +<br/>guidance with evasion<br/>(see Tracks, not truth)"]
    B3["BC + DAgger, both brains<br/>design-conditioned attacker"]
    B4["small ablations"]
    B5["STRETCH: PPO self-play<br/>GRU first"]
    B1 --> B3 --> B4
  end

  C0 --> S1 & E0 & E3 & E3b & A1 & B1 & B2
  S1b --> A2
  S3 --> G1{{"G1 ~12:30: teachers play full games on GPU<br/>each side wins 30-70 %"}}:::gate
  B2 --> G1
  G1 --> B3
  E4 --> G2{{"G2 ~13:30: real CF chases scripted Tello<br/>with the teacher brain"}}:::gate
  B2 --> E4
  B3 --> G3{{"G3 ~14:30: BC brains match teachers<br/>real cf_model swapped in, bank ready"}}:::gate
  E1 --> G3
  A3 --> G3
  G3 --> A4
  S4 --> A4
  S4 --> B5
  G3 --> B5
  A4 --> G4{{"G4 ~16:00: co-designed attacker vs BC interceptor<br/>nines chart, scenario picked"}}:::gate
  B5 -.->|"if green"| G4
  G2 --> DEMO["scale down + choreograph<br/>the chosen attack on the Tello"]
  G4 --> DEMO
  DEMO --> G5{{"G5 ~17:00: live run works<br/>freeze 17:30, backup video"}}:::gate
  G5 --> PITCH["pitch: rehearse + record"]

  classDef gate fill:#fde68a,stroke:#b45309,color:#000
```

Nothing waits on another person before its gate:
- Until `cf_model` is fitted, the sim uses a stub (first-order lag to the guarded Goal, plus a constant estimate
  scale error). Same interface, swapped at G3.
- Until the design bank exists, the attacker trains on random `DESIGN_FIELDS` around skysim's nominal airframe.

## Training pipeline (`intercept/league/`)
1. **Teachers**: interceptor = lead pursuit on the Goal level; attacker = `fw_guidance` to the marker plus a swerve
   rule. Both read Tracks through `radar.py` with the same settings the brains will see. Balance knobs: start
   geometry (random side), attacker speed cap (D6), interceptor Goal speed cap, radar quality.
2. **Imitation**: BC + DAgger of both brains. Pass bar written before training: within a few % of the teacher's win
   rate, measured with identical radar settings.
3. **Co-design (plan of record)**: each env draws a design; the attacker brain gets its `design` vector; the outer
   loop moves the design distribution toward designs that beat the BC interceptor. Winning designs are re-run
   through the gate and re-flown in numpy skysim.
4. **Stretch, PPO self-play**: reward table from `plan-intercept.md:42-49` (timeout ±0.5, crash −5, potential-based
   shaping bounded at ±0.1), alternating sides, opponent pool. GRU first; the transformer only if the GRU learns.
5. **Evals run async**: trainer saves a checkpoint every K updates; `eval_worker` (separate process) runs a frozen
   suite (fixed seeds, held-out designs, jamming on/off, latency sweep) into `evals.jsonl`; best checkpoint by a
   pre-registered metric is promoted; `ckpt_sync` pulls them to the laptop.

Anti-exploit checks (plus `plan-intercept.md:104-107`): outcome from truth only; keep-out and height bands; random
start side; jamming drawn by the env, never by an agent; cap on Goal jumps; fixed-wing foul = stall below 30 m
or leaving the box; design bounds and gate re-checked on co-design output; truth-vs-estimate disagreement rate in
every eval; spot-check replays.

## Ablations (small, while BC trains)
| Question | Arms | Metric |
|---|---|---|
| Does memory matter? | MLP (no history) / GRU / transformer | win rate with jamming on |
| How much context? | 8 / 32 / 64 ticks | same |
| How fast must the brain think? | 2 / 5 / 10 Hz | same |
| Does training with jamming help? | on / off | win rate, jamming on and off |

## Airframe canary (run 2026-12-04 night, `intercept/airframe/canary.py`)
One parameterisation (front + rear lifting surface sharing a total area) covers conventional, tandem and
canard-like layouts; the battery is moved to give a 12 % static margin.

| Measure | Result |
|---|---|
| One design, AeroSandbox AeroBuildup (alpha sweep + stability derivatives) | 0.11 s warm |
| Sweep, 256 random designs, 12 cores on the M4 Max | 7.3 s → ~126k designs/hour |
| Passed the flyable gate | 156 / 256 (61 %); failures: battery can't reach the CG (94), static margin (70), roll stability (6) |
| Flown in skysim with its autopilot, 64 flights each | 9,984 flights in 103 s = ~435k env-steps/s (numpy, 1 process) |
| Fitness spread (reached the marker) | 53–92 %, median 77 %; sampling noise ±5 % at 64 flights |

**What the canary says:** aero cost is negligible, so the sweep is not a compute problem; flying the designs is.
There is a fitness signal, but it currently follows the canary's own rough rules (smaller span → faster roll,
no structural mass → lighter wins; correlation of reach % with mass −0.47, with span −0.41). Before co-design
results mean anything, `aero.py` needs a structural mass model (mass grows with span and load factor) and roll
authority from aileron sizing, and fitness must come from the game, not skysim's 1 km marker task.

## Biggest risks
- **Crazyflie Flow-deck scale error.** Commit `64a6fd7`: the drone travelled ~2.2× what it measured; forward
  flights are on hold. That is ~47 m game against a 25 m catch radius, and cfsim's own error is 0.13 m, so a
  `cf_model` fitted from cfsim alone will not show it. Ethan's first task (E0); G2 depends on it.
- **MLP #2 has never flown on hardware** (all flights so far are PositionExpert, calibration or MLP #1).
- **Fixed-wing guidance across designs.** skysim's autopilot is sized for a 1 km arena (loiter ≥ 90 m, geofence,
  25 m floor) and has one airframe hard-coded (`autopilot.py:87-89`), so it cannot be the low level: S1b is new code.
- **Antioch file transfer.** Unknown until GPUs unlock; fall back to the 3090 with the same code.

## Fallbacks, in order
1. No transformer: the GRU or MLP brain from the ablations flies the demo.
2. No BC brains: the teachers fly the demo; co-design scores designs with the teacher, so "airframe fitted toward
   the goal" still holds.
3. No live Tello: show the attacker on screen against the real Crazyflie.
