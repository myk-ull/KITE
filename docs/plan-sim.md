# plan-sim.md: the game simulator (design spec, v0)

Spec only. Claude writes it; Codex writes every line of code from it. Owners: `sim/` Teammate B, `fixedwing/`
Michael, `quadcopter/` Ethan (README, OWNERS.md). Tasks S1 and S4, with S3b and E2 at the edges
([plan-tasks.md](plan-tasks.md)).

Rules for this document, as in [plan-aerodeck.md](plan-aerodeck.md): **every bound names its source** (physics, a
real part's datasheet, a published standard, the aircraft class, a real hardware limit, or an earlier agreed
decision). A number with no source is listed as an open decision (section 15), never invented. Estimates are
marked *estimate*. Names are neutral: the two vehicles are **the fixed-wing** and **the quad**; the fixed-wing
**reaches** the marker, the quad **tags** the fixed-wing (P2).

Read with: [plan-tasks.md](plan-tasks.md) (A1–A11, P1–P6, section 4a), [plan-aerodeck.md](plan-aerodeck.md) (§6, §8,
§8.4, Appendix A), [aerodeck/REPORT.md](../aerodeck/REPORT.md), [plan-tello.md](plan-tello.md), and in
`external/cfsim`: `cfsim/env.py`, `runtime/mlp.py`, `deploy/runner.py`, `plan-track.md`, `plan-mlp.md`,
`plan-intercept.md`. Ethan's two-Crazyflie game (cfsim repo, branch `origin/intercept/stage0`:
`docs/intercept.md`, `cfsim/intercept_game.py`) is called **Stage 0** below.

## 0. Build scope for v0 (user, 2026-12-05 11:30)

This build is **just the simulator**: the world, the two vehicles, the API, logs and replays. Not in this build:
rewards and shaping (section 10.4), game rules that restrict play (height bands, no-go zone, fouls: section 10.2
rows `fw_band`, `quad_band`, `quad_nogo`, `quad_*_foul`), the freeze tests and goldens (section 13.2–13.3). The
events module computes and reports the physical events (ground contact, structural, model exit, non-finite,
battery) and the geometric ones (`reached`, `tagged`, `timeout`) and ends an episode on physical crashes and on
`timeout`; whether `reached` / `tagged` end the episode is a config flag. Everything else in section 10 is written
later as config, without changing the sim core. **No tests are written or run in this build** (user).

Decided at the same time: S2 Blue Mountains, S6 end at once, S7 crash at limit load, S12 data in git (section 15).

## 1. What the sim is

A batched, GPU-resident PyTorch environment. Each of N environments holds **one fixed-wing, one quad and one
marker** over a terrain. Both sides are two-tier (P6): a **brain** at 10 Hz outputs `Goal`s (position + velocity);
a frozen **low level** turns Goals into motion: the fixed-wing **pilot** (Goal → surfaces + throttle) flying a
6-DOF aerodeck airframe, and the **QuadModel** (the real Crazyflie + its unchanged MLP #2, scaled ×50 in length).
`step` takes both sides' Goals; the sim judges the outcome on truth only and returns rewards, done flags and
raw per-side views. `train/` uses it for imitation, the self-play league and airframe co-design.

Once it passes the freeze criteria (section 13) it is **frozen as `SIM_VERSION` 1.0.0**: the league and the anchor
panel only mean something if the game under them does not move. Changes after the freeze are version bumps.

**Non-goals (v0).** The observation builder and brains (`policy/`), the training loops (`train/`), the stage
process (`real/`), wind and turbulence (open decision S13), observation corruption (dropped Sat morning), takeoff
and landing (both vehicles start airborne), contact physics after a crash (a crash ends the episode).

## 2. Hard platform requirements

| # | Requirement | How |
|---|---|---|
| H1 | Runs on **Antioch's RTX Pro 6000**, aether's **RTX 3090**, and a **Mac CPU** (tests) | Every class takes `device`; no CUDA-only code path without a torch fallback; CI runs on CPU |
| H2 | Antioch runs our script in a session, no Isaac Sim | Entry points are plain modules: `uv run antioch service exec -- python -m sim.bench --device cuda`, same for `train/` |
| H3 | **All state on the GPU; no numpy, numba or per-environment Python loops in `reset` or `step`** | State is a struct of `(N, ...)` tensors. The only Python loop inside `step` is over the 10 physics ticks of one brain step (time, not environments). Tested by `torch.cuda.set_sync_debug_mode("error")` around `step` (any host sync fails the test) and an import guard (below) |
| H4 | **Nothing from cfsim at run time** | Antioch's Isaac Lab guide notes numba does not import in one of its images, and cfsim's physics kernel is numba (`cfsim/core.py run_ticks`). So `sim/`, `fixedwing/` and `quadcopter/` runtime code must not import `numba`, `cfsim`, `runtime.*` from cfsim, `scipy` or `aerosandbox`. Test: import `sim.api` in a subprocess with those modules blocked in `sys.modules`; it must succeed. cfsim is used **offline only**, to fit the QuadModel (section 7.4) |
| H5 | Device-agnostic, dtype fixed | `float32` for physics (aerodeck's tables and its Triton lookup kernel are float32); `int64` tick counters for time (never accumulate float time); TF32 off (`torch.backends.cuda.matmul.allow_tf32 = False`) so the 3×3 inertia products are exact float32 |
| H6 | Blackwell support on Antioch | The RTX Pro 6000 is a Blackwell part: needs a torch build with sm_120 kernels and a Triton that supports it. aerodeck's lookup kernel (`aerodeck/runtime/interpolate_cuda.py`) falls back to pure torch only on `ImportError`; milestone SIM1 runs the aerodeck runtime tests on Antioch and, if Triton fails at JIT time, sets the fallback by config (`AERODECK_NO_TRITON=1`, a small aerodeck addition) |

Float32 is enough for positions: the game origin is on the ground under the marker (section 8.1) and the map
extent is a few km (section 8.2); the float32 spacing at 4,096 m is 0.49 mm, against a 7.5 m reach radius.

## 3. Module and data-flow diagram

```mermaid
flowchart LR
  subgraph TRAIN["train/ (league, codesign, evals)"]
    CODESIGN["codesign: design vectors"]
    BRAINS["brains (policy/)<br/>10 Hz, Goals"]
  end
  subgraph FW["fixedwing/ (Michael)"]
    POOL["DeckPool<br/>DeckBuilder.build once per design<br/>trusted + tier 1 + LQR"]
    PILOT["Pilot<br/>Goal -> surfaces + throttle<br/>(LQR baseline, MLP after S3b)"]
    BODY["FixedWing body<br/>world pose, servo + motor lag,<br/>battery, RK4 (aerodeck), limits"]
  end
  subgraph QM["quadcopter/ (Ethan)"]
    QUAD["QuadModel<br/>stub, then fitted from cfsim<br/>truth + own estimate (room units)"]
  end
  subgraph C["contracts/ (frozen at G0)"]
    GUARD["goal_guard() + extrapolate()"]
    FRAMES["frames: room <-> game, x50 length, x1 time"]
    SCHEMA["log schema, Track/Goal/Outcome"]
  end
  subgraph SIM["sim/ (Teammate B)"]
    ENV["GameEnv.step(fw_goal, quad_goal)<br/>10 ticks at 100 Hz"]
    TERR["terrain heightmap (GPU)<br/>+ ISA atmosphere"]
    RULES["rules on truth<br/>(+ outcome_est on quad estimate)"]
    REW["rewards: terminal + fading shaping"]
    MON["monitors"]
    VIEWS["raw views per side"]
    LOG["device log buffer -> host at episode end"]
  end
  CODESIGN -->|"designs at reset"| POOL --> BODY
  BRAINS -->|"fw Goal"| ENV
  BRAINS -->|"quad Goal"| ENV
  ENV --> PILOT --> BODY
  ENV --> GUARD --> FRAMES --> QUAD
  BODY --> TERR
  BODY --> RULES
  QUAD --> RULES
  TERR --> RULES
  RULES --> REW --> TRAIN
  RULES --> MON
  BODY --> VIEWS
  QUAD --> VIEWS
  VIEWS -->|"policy.observe()"| BRAINS
  ENV --> LOG --> SCHEMA --> OUT["runs/: replays for viz/,<br/>Parquet for Alloy,<br/>scenario file for real/tello"]
```

## 4. Package layout

Folders talk only through `contracts/` and each other's `api.py` (README rule 2).

```
sim/                                  owner Teammate B; imports contracts, fixedwing, quadcopter
  api.py              GameEnv, SimConfig, SIM_VERSION, load_config(path)
  version.py          SIM_VERSION, manifest() -> dict of every input hash (section 13.1)
  config.py           frozen dataclasses: SimConfig = Clock + World + Start + Rules + Rewards + Logging
  env.py              GameEnv: reset / step / auto-reset, the 10-tick inner loop (CUDA-graph capturable)
  state.py            GameState: struct of (N, ...) tensors and their index constants
  rng.py              counter-based per-environment random numbers (section 11.5)
  start.py            start-geometry sampler (section 8.4)
  world/terrain.py    Heightmap: GPU bilinear height and slope lookup; FlatGround fallback
  world/atmosphere.py ISA density vs altitude (ISO 2533 / 1976 US Standard Atmosphere, troposphere)
  rules.py            events per tick, outcome precedence on truth; outcome_est on the quad's estimate
  rewards.py          terminal table, potential shaping with a fade schedule, smoothness term
  monitors.py         anti-exploit statistics per finished episode (section 10.6)
  views.py            raw per-side views as contracts Tracks + extras (section 11.4)
  logging.py          device ring buffer for logged environments -> contracts log schema
  replay.py           re-run an episode from (seed, design, Goal streams); re-fly on truth decks
  scenario.py         export the fixed-wing's room-window trajectory for real/tello (S8)
  bench.py            throughput CLI (section 13.4)
  tools/build_terrain.py  OFFLINE: DEM tile -> local heightmap + manifest (rasterio/pyproj/numpy allowed here only)
  terrain/            heightmap manifests (and tiles, open decision S12)
  tests/
fixedwing/                            owner Michael; imports contracts, aerodeck
  api.py              DeckPool, FixedWing, Pilot, LQRPilot
  pool.py             DeckPool: build, gate (trusted, tier 1, LQR ok), slot assignment by gather
  body.py             world state, heading-aware start, ISA density, servo lag (deck), motor lag, battery, RK4
  limits.py           load factor, model-envelope reasons, contact points from the design vector
  pilot.py            Pilot protocol; LQRPilot = guidance outer loop + deck.K scheduled on airspeed
  tests/
quadcopter/                           owner Ethan; imports contracts
  api.py              QuadModel protocol, StubQuad, FittedQuad, load(path)
  stub.py, fitted.py  torch only
  fit/                OFFLINE (Mac or aether): cfsim rollouts of MLP #2, fitting, validation report
  tests/
```

## 5. Clock (requirement 4)

**Proposal: one simulation tick of 100 Hz (`dt = 0.01 s`) for both vehicles; brains at 10 Hz (decimation 10);
one `step` call = one brain tick = 10 physics ticks.**

| Rate | What runs | Source |
|---|---|---|
| 100 Hz | QuadModel step; quad Goal extrapolation `pos += vel·dt`; fixed-wing pilot, servo and motor lag update, one RK4 step; terrain and rule checks | The real Crazyflie runner and MLP #2 run at 100 Hz (`deploy/runner.py`, `rate_hz=100`; `plan-mlp.md` "Policy runs at `cmd_hz=100`"); the runner calls the target function inside that loop and extrapolates between brain updates (`deploy/runner.py:931`, `plan-tello.md` §2) |
| 10 Hz | brains read views and write Goals; rewards are paid; views are produced | P3 (brain 10 Hz, context 32 ticks) |
| 1 kHz | nothing in this sim | cfsim's firmware/physics tick (`cfsim/core.py DT = 0.001`) lives inside the fitted QuadModel, never here (H4) |

Why 100 Hz for the fixed-wing too, rather than aerodeck's 50 Hz (`aerodeck/runtime/sim.py DEFAULT_DT = 0.02`,
itself a project choice):
1. **One clock.** The quad must be stepped at its real controller rate, because the fitted QuadModel is a map from
   the 100 Hz target stream MLP #2 sees on the drone to its response. Stepping the fixed-wing at the same instants
   removes sub-tick bookkeeping: both bodies, the terrain and every rule are evaluated at the same time stamps.
2. **The deck's LQR is continuous-time** (`aerodeck/runtime/control.py`, "continuous LQR"). Sampling it at 100 Hz is
   closer to its design than 50 Hz.
3. **Numerical margin, checked per airframe.** RK4's stability boundary on the negative real axis is
   |λ|·dt ≈ 2.785 (standard RK4 stability region). At dt = 0.01 s any mode with |λ| ≤ 278 s⁻¹ is integrated
   stably; at 0.02 s, 139 s⁻¹. `DeckPool` reads each design's linearised eigenvalues (`deck.eigenvalues`, already
   computed in `build`) and rejects a design whose fastest mode has |λ|·dt above the boundary, so no airframe is
   flown by an integrator that cannot resolve it (a per-design source, not a cap).
4. **Rule resolution.** Per tick the fixed-wing moves at most 0.32 m (32 m/s, the top of the deck's speed grid,
   section 6.5) and the quad at most 0.35 m game (its true-speed foul, 0.7 m/s room, section 10.2): relative motion
   ≤ 0.67 m per tick against a 7.5 m reach radius and a 25 m tag radius (P2), and against 5–30 m terrain cells.
   Point checks per tick cannot step over an event.

**Cost (estimate).** One aerodeck RK4 step for 4,096 airframes takes 7.46 ms on the 3090
(`aerodeck/validate/reports/production_v2/perf.md`), whatever dt is. At 100 Hz that is at most
4,096 × 0.01 / 0.00746 ≈ 5,500 simulated seconds per wall second for the fixed-wing dynamics alone, about 90
sixty-second episodes per second, before the pilot, quad, rules and brains. 50 Hz would double that ceiling. If
throughput limits the league, the fallback is config `fw_substeps_per_tick = 0.5` (the fixed-wing integrated every
second tick, its state held between): kept as an option, only adopted if section 13.4 measurements demand it and
the convergence test passes.

**Convergence test (part of the freeze).** For the golden airframes, fly the same Goal stream with RK4 at
dt = 0.01 and dt = 0.005 s; final positions after 30 s must agree to a tolerance that is small against the reach
radius (proposal: 1 % of it, 7.5 cm, open decision S15). This shows the integrator is not deciding outcomes.

## 6. The fixed-wing (requirement 2)

### 6.1 Airframes in
- Designs arrive as **raw design vectors** (`(N, D_raw)`, aerodeck `RAW_FIELDS` order) from `train/codesign` or from
  a fixed bank; the fixed-wing brain is also given the design (normalised with aerodeck's encoding, §3.4).
- **Gate (amended 2026-12-05: plan-aerodeck §8.5 is the gate).** Truth confirmation of every design, layout allow-list, tier 1 at every sim density, and the env flies the truth deck. The original surrogate-only gate below is the pre-filter. A design is flown only if **all** hold: `deck.trusted` (plan-aerodeck §8.4; `aerodeck/runtime/trust.py`
  with calibrated thresholds `trust_region.json`); **tier 1** (`deck.labels["tier1"]`, §9: trims across its speed
  range, controllable, step test passes with its own LQR); `lqr_ok`; `deck.valid`; battery fits and balance
  (`validity["battery_fits"]`, `balance_ok`, REPORT recommendation); and the RK4 margin of section 5. Failing rows are
  never flown silently (section 11.2).
- **Build once, never per step.** `DeckBuilder.build(raw, with_controller=True, with_step_test=True)` costs
  138 ms per 4,096 designs on the 3090 (perf.md, without the step test; measure with it). `DeckPool` builds each
  submitted design once, keyed by `design_hash`, keeps the gated decks on the GPU (≈ 37k floats ≈ 150 KB each, Appendix
  A.4; 10,000 designs ≈ 1.5 GB) and assigns environments to pool rows at reset by index gather into
  per-environment slots (`DeckSlots`: a Deck whose rows can be overwritten in place; a small fixedwing addition,
  `Deck.subset` creates a new object and cannot be used for partial resets).

**Dependency.** The trust region and reset sampler are committed in the cfsim repo (`aerodeck/v0`, commit
`bea177e`: `runtime/trust.py`, calibration report "exploratory: 19 % coverage") but **not yet in airleague**
(`aerodeck/MODULE.md`). Syncing it is the first item of section 16.

### 6.2 Per tick
Exactly the reference integrator, extended:
1. `controls = Pilot.act(slots, state, goal)` (surfaces in rad, throttle in [0, 1]).
2. Servo model as in `aerodeck/runtime/sim.py fly()`: deflection clamped to each channel's range and mask, then
   first-order lag (catalogue `response_lag_s`, exact discretisation `1 − exp(−dt/τ)`) and rate limit (catalogue
   `seconds_per_60deg`). Most catalogue servos publish only transit speed (`lag_basis` in `parts.json`), so the rate
   limit is usually the only dynamics: as in aerodeck.
3. Motor lag (6.3) and battery (6.4) on the throttle.
4. One RK4 step of `aerodeck.runtime.sim.rk4` with ρ from the ISA at the current altitude (6.6).
5. Limits, envelope and terrain checks (6.5, 8.3); events to `rules.py`.

### 6.3 What a game world needs that aerodeck lacks
| Addition | Model | Source |
|---|---|---|
| **World position and heading** | aerodeck's RK4 state already carries NED position (`sim.py _derivative`, `position_dot = q·v`) but starts it at zero and with yaw 0 (`_from_local`). fixedwing starts it at the sampled position and builds the quaternion from roll, pitch **and heading**; positions convert NED ↔ game ENU in one function in `fixedwing/body.py` | Beard & McLain ch. 2 (frames), contracts game frame (ENU) |
| **Servo lag** | as aerodeck (6.2) | catalogue datasheets |
| **Motor lag** | first-order lag on rotor speed, time constant τ_m = J / (k_t k_e / R + ∂Q/∂ω) at the trim operating point, with k_t = k_e = 1/Kv (SI), R = motor + ESC resistance, ∂Q/∂ω = 2Q/ω for a prop at constant power coefficient, J = prop inertia (uniform-rod approximation m_p D² / 12, *estimate*) plus rotor inertia if the catalogue gives it. Applied as a lag on the throttle the powertrain table sees | DC-motor model as in aerodeck §4.2; Kv, R, prop mass and diameter from the catalogue (APC data file). The rod approximation is an estimate (open decision S9) |
| **Battery** | charge counting: `used_Ah += I_pack(V, throttle)·dt/3600` from the deck's powertrain `current` table; at `used_Ah ≥ capacity_ah` the throttle is forced to 0 and event `fw_battery_empty` fires (the aircraft glides on). Terminal voltage stays at the pack's nominal voltage, the assumption aerodeck's tables already make (`powertrain.py`, `voltage = nominal_v`) | Cell capacity and nominal voltage from the datasheet rows in `parts.json`; voltage vs state of charge is not in the catalogue (open decision S8). Every episode logs the charge used, so the size of this assumption is visible |
| **Structural limit** | load factor n = −F_z / (m g) from the body-z specific force of aero + thrust (the force `rigid_body` already computes). **Crash (`fw_structural`) when n > +3.8 or n < −1.52**, checked at every tick on the state after the step | +3.8 limit load: 14 CFR 23.337(a), the value aerodeck's spar sizing uses (O2). −1.52 = 0.4 × 3.8: 14 CFR 23.337(b) (negative limit ≥ 0.4 × positive, normal category); the mass model did not size for it, so it is open decision S7 |
| **Ground contact** | section 8.3 | terrain + design geometry |
| **Atmosphere** | section 6.6 | ISO 2533 |

### 6.4 Battery start
Full charge (catalogue `charge_v` state, `used_Ah = 0`) at every reset. The episode lengths of section 8.4 are short
against typical endurance (median endurance in the profiles is many minutes, REPORT), so the battery is expected not to
bind; the log proves it either way.

### 6.5 The model's validity envelope
aerodeck clamps out-of-grid queries and raises one combined flag (`Deck.evaluate`, `outside`); it never
extrapolates (§8.1). The sim computes the reason itself from (V, α, β) so it can treat them differently:

| Condition | Grid edge (Appendix A.2) | Sim behaviour | Why |
|---|---|---|---|
| V > 32 m/s | top of V grid and of the powertrain V axis (0, 8, 16, 32 m/s) | **foul `fw_model_exit`**, episode ends | Beyond it the coefficients and the thrust are clamped: a dive past 32 m/s would fly a model that does not exist. Ending it removes the exploit |
| \|β\| > 20° | edge of the β grid | **foul `fw_model_exit`** | same |
| \|α\| > 90° | edge of the α grid | **foul `fw_model_exit`** | same |
| V < 8 m/s | bottom of the V grid | **allowed, logged** (time fraction per episode) | Only the Reynolds dependence of the coefficients is clamped; dynamic pressure uses the true V and stall lives in the α tables. Median stall speed is 7.6 m/s (REPORT), so a foul here would forbid slow flight that the model does cover |

Whether a model exit ends the episode at once or after a hold time is open decision S6 (proposal: at once; any hold
time would be an invented number). A consequence used in section 8.2: **airspeed never exceeds 32 m/s in a live
episode**, which bounds how far the fixed-wing can go.

### 6.6 Atmosphere
ρ(h) from the ISA troposphere (ISO 2533, sea-level 1.225 kg/m³, lapse 6.5 K/km), using the fixed-wing's altitude
above mean sea level, every tick, passed to `rk4(..., rho=)`. The powertrain tables are built at sea-level density
(`powertrain.py SEA_LEVEL_RHO`); at a site 1,000 m up the ISA density is 1.112 kg/m³, 9 % lower, so prop thrust
would be optimistic by about that much. Either the site is low (section 8.5 proposal: near sea level, error ≈ 1 %)
or aerodeck builds the powertrain at the site density (`DeckBuilder.build(..., rho=)`, section 16). Open decision S16.

### 6.7 The pilot (frozen low level, P6)
Interface (`fixedwing/api.py`):
```
Pilot.reset(mask)                                   # internal state, e.g. integrators
Pilot.act(slots, state, goal) -> controls           # (N, 6) rad surfaces + (N, 1) throttle; 100 Hz
```
- `LQRPilot` (baseline and the fallback of plan-tasks §6 item 3): guidance outer loop from the Goal (position +
  velocity, game frame) to a reference (airspeed, flight-path angle, heading → roll and pitch), then `deck.K`
  scheduled on airspeed between the deck's trim speeds (`deck.trim`), acting on the deviation of the 8-state local
  model (u, v, w, p, q, r, φ, θ) around the scheduled trim. Owner Michael; new code (not skysim's autopilot,
  plan-tasks S3).
- **Residual pilot (decided 2026-12-05, user; replaces the frozen MLP pilot of P6):** surfaces + throttle =
  `LQRPilot(goal)` + δ, with δ from a small MLP at 100 Hz (inputs: state, Goal, design). δ starts at exactly zero, so
  it flies as the LQR on day one. It is trained by the adversarial reward inside self-play once the brains are
  competent (after G3), with a fading penalty on |δ|, and δ = 0 is the kill switch back to a known-good pilot. Its
  authority (how far δ may move the surfaces) is widened in stages 5 % → 20 % → 50 % → **100 %** of each channel's
  travel (user, 13:20), each stage checked against the LQR baseline, so it ends with full surface control (A4). Sources: residual policy learning (Silver et al. 2018; Johannink et al. 2019).
- **S23 envelope limiter (10 Hz, upstream of every pilot):** limit the course and vertical-speed changes from
  the preceding guarded Goal, initialized from the launch trim. At measured airspeed \(V\), the available load
  is the smaller of the structural limit and the load that preserves the deck's operational stall margin.
  With reserved load \(n_r\), the course rate is at most \(g\sqrt{n_r^2-1}/V\) and the vertical acceleration
  is at most \(g(n_r-1)\). The fixed-wing teacher and load-proximity cost use the same reserve fraction.
  Restrict the speed request to the deck's \(V_{omin}\ldots V_{omax}\) and slew toward it using the
  propulsive authority around trim. Budget sideslip for course tracking and descent recovery against speed
  headroom following [the waypoint diagnosis](../train/sanity/fwteacher.md). A position error beyond the
  one-interval lead contributes to the request before the envelope limits. The bandwidth-tuned LQR filters
  its course-rate feedforward at the deck's outer course bandwidth and constrains the combined turn request
  to the remaining sideslip and load budget. Non-finite Goals hold the preceding guarded Goal and increment
  the monitor.

## 7. The quad (requirement 3)

### 7.1 What it models
The real Crazyflie 2.1+ with its Flow deck, flown by **MLP #2, unchanged** (A5), at 100 Hz, given a target stream.
Outputs **truth** (where the drone is) and **its own estimate** (what its Flow-deck state estimate says). The quad
brain sees the estimate; rules use the truth (plan-architecture rule 2). On the real drone the target stream is
`goal_guard()` output extrapolated at 100 Hz in the runner's target callable; in the sim it is the same contracts
functions at the same rate.

### 7.2 Interface (`quadcopter/api.py`)
All quantities in **room units** (metres and seconds of the real drone, room frame: x forward, y left, z up,
`deploy/safety.py RoomConfig`); the sim converts to and from the game frame only through `contracts.frames`
(×50 in length, ×1 in time, P1; README rule "one scale, one place").
```
QuadModel(params, n, device)
  reset(mask, start_pos (N,3), start_vel (N,3), rng)      # hovering start by default
  step(target (N,6)) -> QuadOut                            # [x y z vx vy vz] room frame, one 100 Hz tick
QuadOut: truth_pos, truth_vel (N,3); est_pos, est_vel (N,3); status (N,) int (0 ok, else a crash code);
         optional truth_rpy (N,3) when the model has attitude (enables the tilt rules of section 10.2)
QuadModel.version -> str, QuadModel.hash -> str            # logged in every episode header
```
Scaling consequence worth stating: ×50 in length at ×1 in time multiplies velocities **and accelerations** by 50. The
Crazyflie's teacher tilts at most 20° (`runtime/expert.py`, firmware limit), i.e. about g·tan 20° ≈ 3.6 m/s² in the
room and **≈ 180 m/s² in the game**. The quad is therefore far more agile in the game frame than the fixed-wing;
that is what the real drone does in the room, so it is not a bug. Balance comes from start geometry only (S3, rule 2).

### 7.3 Day-one stub (`StubQuad`)
So `sim/` is never blocked (quadcopter README, step 1):
- The TrackingExpert law that MLP #2 imitates (`plan-track.md`: velocity command = 2.0·(target − estimate) +
  target velocity), clamped per axis at the teacher's 1.1 m/s (`runtime/expert.py`, firmware limit × 1.1), then a
  first-order velocity lag; time constant **τ_v from one cfsim run of the TrackingExpert** (Ethan, minutes; until
  then a placeholder flagged in the log, open decision S18).
- Estimate = truth + error with a per-episode velocity scale error and a constant offset at start: scale
  U(−8 %, +8 %) per axis (cfsim's estimator model, Stage 0 "Known limits"), start offset N(0, 0.033 m) per horizontal
  axis (Stage 0 `start_est_sigma`, measured with `measure_takeoff_offset`).
- Status always 0 (the stub cannot crash itself; the sim's rules still apply).

### 7.4 Fitted version (`FittedQuad`, task E2)
Built **offline** with cfsim (numpy and numba are fine there: Mac or aether, never Antioch), run as torch in the sim.
1. **Data.** `CFEnv(n, drones_per_world=1, drones_on_dongle=2, firmware="2026.08", randomize=True,
   extras="default")` exactly as MLP #2 was trained (`plan-mlp.md` fixed decisions), MLP #2 loaded with
   `MLPPolicy.load("models/track/student.npz")`, air spawn. Target streams are what the sim will feed: Goals at
   10 Hz from (a) the lead-pursuit teacher against recorded fixed-wing paths scaled into the room, (b) the D1 path
   mix of `plan-track.md`, (c) random Goal walks at 0.1–0.5 m/s, all through `goal_guard()` and the 100 Hz
   extrapolation. Record per tick: target, `info["truth"]` (pos, vel, rpy), the logged estimate (`obs[:, 0:6]`),
   status. Separate seeds for fit, validation and test, as `plan-track.md` does.
2. **Model (proposal, open decision S18).** v1 structured: per-axis discrete-time linear response from target
   stream to truth (ARX at 100 Hz, order chosen on validation), the teacher's 1.1 m/s per-axis saturation, and an
   estimate-error process (per-episode velocity scale + bias random walk) whose parameter distribution is fitted from
   the truth − estimate residuals. v2 only if v1 fails its bar: a small GRU residual on top of v1, still torch.
3. **Validation (pass conditions, pre-registered at E2 start):** on held-out streams, the fitted model's tracking
   error distribution (per path type, `plan-track.md` metric) and its truth − estimate divergence at 2/5/10/12 s
   (Stage 0's relative-error table) within a tolerance Ethan writes down before fitting; then the same comparison
   against real flight logs (E1, E4), reported in Alloy.
4. **Known gap.** Real flights showed a Flow-deck scale error (~2.2×, commit `64a6fd7`) that cfsim does not have.
   A model fitted from cfsim alone will understate estimate drift. After E0/E1 the estimate-error parameters are
   refit from real logs; the version string says which.

## 8. World, scale and terrain (requirement 5)

### 8.1 Frames
Game frame per contracts: ENU metres, z up. **Origin on the ground at the room centre ×50** (plan-architecture,
`Static`), i.e. the room floor maps to the **datum** = the terrain elevation at the room footprint (8.5). The room
↔ game map is `contracts.frames` (λ = 50, τ = 1, P1). Altitudes above mean sea level are datum + z (for ISA).

### 8.2 Arena: sized from the vehicles, not capped
| Region | Size | Source |
|---|---|---|
| **Quad box** | the room fence ×50. Default until the room is measured (task 0.3): MLP #2's trained target volume, x, y ≥ 0.8 m from the walls of the 5 × 5 m room → ±1.7 m → **±85 m**; this is also the "last ~170 m" the stage shows. The quad's Goals are clamped to it by `goal_guard()` | `plan-track.md` (volume, line 198), `RoomConfig`, P1 |
| **Quad height band** | 0.3–1.0 m room → **15–50 m** game above the datum | P2 / plan-architecture D3 (Crazyflie ≤ 1.0 m, disjoint from the Tello) |
| **Fixed-wing band** | **≥ 65 m** above the datum while inside the room footprint (+ the tag radius), none elsewhere | P2 (Tello ≥ 1.3 m room). It exists so the two real drones never meet on stage, so it only applies where the stage replays the flight (open decision S11) |
| **Terrain extent** | a square of half-width R_map = R0_max + 32 m/s × t_max around the origin | 6.5: airspeed ≤ 32 m/s in a live episode and there is no wind, so the fixed-wing cannot leave this square before t_max. R0_max and t_max from 8.4 |

### 8.3 Terrain contact and height above terrain
- **Heightmap** on the GPU: float32 grid in the local ENU frame, bilinear lookup of height (and slope for the views).
  Off-map queries are impossible by construction (8.2); a test asserts it and the lookup flags them anyway.
- **Fixed-wing contact (`fw_ground`, crash)**: when any of its contact points is at or below the terrain: wingtips
  (±b/2 on the main wing, dihedral applied), nose and tail (fuselage length), the lowest vertical-surface tip;
  positions from the design vector, rotated by the current attitude. Proposal (S10 alternative: a sphere of
  radius b/2 around the CG, cheaper and more conservative).
- **Quad**: its height rules are the band (10.2); the room floor is flat, so the terrain under the quad box must be
  flat to the stage's resolution (8.5).
- **Height above terrain** for the fixed-wing (AGL at the CG) is in its view.
- **Surface model vs bare earth.** A surface model (GLO-30, SRTM) includes trees and buildings, which is the
  conservative choice for contact; a LiDAR bare-earth model is not. Record which in the manifest.

### 8.4 Start geometry and episode length
- **Quad**: hovering (zero velocity) at a uniform point in its box and band; estimate offset per 7.3.
- **Fixed-wing**: at horizontal range R0 from the marker, bearing uniform over 360° (random start side, S4),
  altitude h0 above terrain, heading toward the marker plus a spread, at one of its trusted trim points
  (`deck.trim`, only points with `trim.ok`), state = that trim (u, v, w, p, q, r, φ, θ) with the heading applied.
- **Marker** (user decision, 2026-12-05): the ENU horizontal origin stays fixed. Its height is uniform per
  episode. The lower bound is the greater of the quad Goal floor and the terrain under the marker footprint
  plus the reach radius, the bank's largest fixed-wing contact radius and the vertical pull-up radius at the
  model speed limit (the launch-AGL floor was removed: the launch AGL is itself OPEN). The upper bound is the quad fence top
  minus the estimated position margin (0.13 m room, plan-quad §2).
- **R0, h0, heading spread are the balance knob** (S3: "balance from start geometry only"): calibrated at G1 so each
  teacher wins 30–70 %, not hand-set. Lower bound with a source: R0 > half-diagonal of the quad box + tag radius
  (≈ 85·√2 + 25 ≈ 145 m), so no episode starts tagged. Upper ends are open decision S4.
- **t_max** (timeout) is derived, not picked: long enough that the slowest gated airframe can reach the marker from
  the furthest start at its own lowest trim speed after one full turn at its limit-load turn radius:
  t_max = (R0_max + 2π r_turn) / V_trim,min, r_turn = V² / (g √(n_lim² − 1)), computed over the pool at freeze and
  written into the config. Timeouts then come from play, never from geometry (open decision S5 for the margin).

### 8.5 Real terrain: data and location (open decision S2, S3)
**Data candidates.**
| DEM | Resolution | Surface | Note |
|---|---|---|---|
| Geoscience Australia 5 m LiDAR DEMs (ELVIS; e.g. "Wollongong Coast Elevation Model", "Georges River (Sydney Region)", national 5 m DEM) | 5 m | bare earth | best for NSW sites where a tile exists |
| Copernicus DEM GLO-30 | 1 arc-second (~30 m) | surface (incl. buildings, vegetation) | global, uniform |
| SRTM 1 arc-second (USGS) | ~30 m | surface (InSAR) | global fallback |

Proposal: GA 5 m where the chosen site has a tile, else GLO-30; flat ground as the fallback everywhere.

**Pipeline.** `sim/tools/build_terrain.py` (offline): read the tile, reproject to UTM (zone 56S for Sydney),
crop to R_map around the chosen origin, resample to a regular grid at the source resolution, set the datum = median
height inside the quad box footprint, save `{heights float32, origin_utm, cell_m, datum_m, source, crs, sha256}`.
Size is small: a 4.4 km square at 30 m is 147² floats (≈ 90 KB); at 5 m, 880² (≈ 3 MB). Credit line for the
screen recorded in the manifest.

**Location requirement with a source.** The room floor stands for the terrain under the quad box, so the relief
inside the footprint (±85 m) must be under the quad's lowest band height, 15 m (0.3 m room): otherwise the room
cannot show the ground the quad flew over. The build tool checks it and refuses sites that fail.

**Candidates** (all within reach of the venue for a story; elevation matters for 6.6):
| Site | Character | Elevation of datum | Fit |
|---|---|---|---|
| **Illawarra coastal plain under the escarpment** (marker on the flat strip near Thirroul/Austinmer) | flat footprint, sea on one side, a ~300–400 m escarpment within 2–3 km | ~10–30 m | **proposal**: flat footprint, real relief within reach, ISA error ≈ 1 %, GA 5 m tile exists (Wollongong Coast) |
| Jamison Valley edge, Blue Mountains | cliffs and a deep valley | ~900–1,000 m | most dramatic; ρ 8–9 % low (needs S16); flat footprint must be found on the plateau |
| Sydney Harbour headland (e.g. Bradleys Head) | water is flat, headlands 30–80 m | ~0–50 m | iconic on screen; little relief for the fixed-wing to use |
| Flat ground | none | 0 | fallback, and the day-one default |

## 9. Control structure (requirement 6, P6)

| Side | Brain (10 Hz) | Contract applied by the sim | Low level (100 Hz, frozen) |
|---|---|---|---|
| fixed-wing | `Goal` (pos, vel; game frame) | Envelope limiter (§6.7) applied to each finite request | `Pilot.act` → surfaces + throttle → 6-DOF |
| quad | `Goal` (pos, vel; game frame) | `contracts.goal_guard()`: limit speed to 25 m/s game (MLP #2's 0.5 m/s trained maximum ×50, A5), then apply the S23 reserves below. Integrate from the quad's **estimate**, clamp to the room box and band, and use `contracts.extrapolate()` each tick before converting to room units | `QuadModel.step` |

`step(fw_goal, quad_goal)` holds the fixed-wing reference for its 10 ticks and advances the guarded quad target.
The quad guard reserves the no-go radius, the estimated position error, the Flow scale-error term, and travel at
the Goal speed during the response interval. It accounts for inward motion and gives radial recovery priority.
For vertical motion it budgets the remaining height above the physical floor or below the fence top, allowing for
estimated position error and measured approach speed. The response interval is the fitted quad's pitch rise time
plus one brain and one physics tick. The stage bridge supplies the same estimate inputs to `goal_guard()` and
runs its independent S21 proximity interlock.

Step diagnostics expose both sides' raw and guarded Goals. The quad's clamp fraction is a monitor.
See [the S23 evaluation](../train/sanity/safety.md) for matched CPU runs and the Parquet logging handoff.

## 10. Rules, outcomes, rewards (requirement 7)

### 10.1 Configurable rules module
`RulesConfig` (frozen dataclass, part of `SimConfig` and of the version manifest). Every field carries its source
in a comment. Values below are the P2 proposals in game units; a P2 change is a config change plus a version bump.

### 10.2 Events (neutral names), checked every tick, judged on truth
| Event | Condition | Source |
|---|---|---|
| `reached` | **User decision, 2026-12-05:** the live fixed-wing's truth centre is within 7.5 m in 3D of the episode's marker (§8.4) | P2 radius (0.15 m room), user decision for sphere and varied height |
| `tagged` | **3D collision (user decision, 13:30): each vehicle is a sphere (fixed-wing: half its span; quad: Crazyflie 2.1+ radius with props × 50); hit when the spheres touch, judged on truth.** Replaces the 25 m horizontal cylinder; the height bands are removed so the quad can climb to the fixed-wing; the no-go ring stays | user; Crazyflie datasheet; design span |
| `timeout` | t ≥ t_max | 8.4 |
| `fw_ground` | contact (8.3) | terrain |
| `fw_structural` | n outside [−1.52, +3.8] | 6.3 |
| `fw_model_exit` | V > 32 m/s, \|β\| > 20°, \|α\| > 90° | 6.5 |
| `fw_band` | below 65 m above datum inside the footprint | P2, S11 |
| `quad_fence` | quad truth outside the quad box | room fence (Stage 0 judges the fence on truth: stricter than hardware, which judges the estimate; kept, S17) |
| `quad_band` | quad truth below 10 m (0.2 m room) or above 50 m (1.0 m room) | Stage 0 `crash_z` floor 0.2 m; P2 ceiling |
| `quad_speed_foul` | quad true 3-D speed > 35 m/s game (0.7 m/s room) held ≥ 0.2 s | Stage 0 / `plan-intercept.md` foul, timed like `deploy/safety.py` |
| `quad_tilt_foul`, `quad_tilt` | tilt > 30° held 0.2 s; tilt > 45° | Stage 0 (deploy `SafetyConfig`); only when the QuadModel reports attitude |
| `quad_nogo` | quad within 40 m horizontal of the marker | P2 / D4 (40 > 25 + 7.5, so parking on the marker cannot win) |
| `quad_status` | QuadModel status ≠ 0 | fitted model |
| `nonfinite` | any non-finite state | always a crash of the body it belongs to |
| `tripwire` | 3-D distance < r_fw + r_quad (half-span + Crazyflie radius ×50) | both crash; should be unreachable because tags fire first (Stage 0 practice) |
| `fw_battery_empty` | charge used = capacity | not terminal; logged |

### 10.3 Outcome precedence (same tick)
Following Stage 0, translated: a body that crashes or fouls on the tick it would have won loses that win; if one
side wins on the tick the other crashes, the outcome is the win and the crasher's penalty is recorded; `tagged` beats
`reached` on the same tick; both crash → `crash_both`. Outcomes: `ongoing, reached, tagged, timeout, crash_fw,
crash_quad, crash_both` with a `reason` (the event) and `winner ∈ {fixed-wing, quad, none}` (contracts `Outcome`:
`winner, reason, t_end, min_sep`). **Timeout is a terminal outcome, not a truncation** (it has a game value), so
`done = terminated` and bootstrapping never crosses it.

`outcome_est`: the same rules with the quad's **estimate** in place of its truth (the fixed-wing is replayed from
its plan on stage, so its truth is what the stage uses). Monitoring only.

### 10.4 Rewards (adapted from `plan-intercept.md` "Rewards for the self-play loop" and Stage 0 `round_rewards`)
| Outcome | fixed-wing | quad |
|---|---|---|
| `reached` | +1 | −1 |
| `tagged` | −1 | +1 |
| `timeout` | −0.5 | +0.5 |
| own crash or foul | −5 | −5 |
| other side crashes | timeout value (or the win value if it won on that tick) | same |
| time | −c per second, both | same |

**Time cost scales with t_max.** `plan-intercept.md` uses c = 0.01/s with T_max = 20 s, a total of at most 0.2, and its
"no give-up-early exploit" proof needs c·t_max < 0.5. With t_max derived in 8.4 (likely tens of seconds) a fixed
0.01/s can break that, so the sim fixes the **total**: c = 0.2 / t_max (open decision S14). Rewards are paid per
brain step; the terminal value on the last step; the sum equals the table (tested, as in Stage 0).

**Shaping**: potential-based, F = γΦ(s′) − Φ(s), Φ(terminal) = 0 (Ng et al. 1999). Fixed-wing Φ = −d_3D(fw,
marker)/d_max; quad Φ = −d_h(quad, fw)/d_max; scaled so the per-episode sum lies in [0, 0.1] for every episode length
(Stage 0's construction). γ is defined **per second** and applied as γ^0.1 per brain step (Stage 0 found the per-step
γ at 100 Hz made shaping ~13× weaker than intended). `shaping_scale ∈ [0, 1]` is a per-call argument set by `train/`,
which fades it to 0 (plan-tasks §4a item 7). **Smoothness**: Goal-jerk penalty capped at 0.05 per episode.

**Ordering tests** (brute force over every end tick, extras at their caps): fixed-wing reached > timeout > tagged >
crash; quad tagged > timeout > reached > crash; losing early never beats playing to the timeout; a crash is below
everything; extras (≤ 0.1 + 0.1 + 0.05) never exceed the smallest outcome gap (0.3).

### 10.5 What each side may see (raw views; tokens are built in `policy/`)
| | fixed-wing view | quad view |
|---|---|---|
| self | truth: pos, vel, quaternion, airspeed, α, β, rates, AGL, battery used, normalised design vector | **estimate** pos, vel (what the real drone knows) |
| other | quad **truth** pos, vel (open decision S10) | fixed-wing **truth** pos, vel: on stage this is the Tello's plan (`TelloTrack` source `plan`, plan-tello §4), i.e. the same sim trajectory |
| shared | marker, time left, last own Goal, quad box and band, no-go radius | same |
Views are exact samples at 10 Hz with age 0 (no observation corruption). If T7 measures a latency for the Tello
track, it becomes a config delay (open decision S10).

### 10.6 Anti-exploit monitors (per finished episode, aggregated in `info["episode_stats"]`)
From plan-tasks §4a item 6 and `plan-intercept.md` "Guarding against sim exploits":
- outcome on truth vs `outcome_est` disagreement rate (a rise = the quad brain is playing its estimator);
- fixed-wing envelope: max/min n, max |β|, time below the V-grid floor, time at surface or throttle saturation,
  min AGL, charge used, model-exit and structural-event rates;
- quad: guard clamp fraction, speed and band fouls, time near the fence, no-go entries;
- episode length distribution (collapse toward 0 = suicide; pinned at t_max = stalling);
- designs: pool gate pass rates, resample counts, layout mix flown;
- **re-fly on truth decks** (`sim/replay.py`): any episode's Goal streams re-flown with ground-truth decks for the
  same designs (aerodeck truth generator, async on aether); a win that disappears is an exploit of the surrogate;
- **cross-model check for the quad**: the same quad Goal streams replayed through cfsim offline (numba, aether or
  Mac) and the outcome compared; the analogue of the cross-sim check in `plan-intercept.md`.
Trips (stop and inspect): crash or foul rate above the teacher baseline; any monitor outside the teachers' envelope;
truth-deck win rate below the surrogate's by more than the evaluation's own noise.

## 11. API (requirement 8)

### 11.1 Construction
```
env = GameEnv(cfg: SimConfig, n: int, device, seed: int, pool: DeckPool, quad: QuadModel, pilot: Pilot,
              terrain: Heightmap | FlatGround, auto_reset: bool = True, log_mask: BoolTensor | None = None)
```

### 11.2 `reset(designs=None, mask=None) -> views`
- `mask` (N,) bool: environments to reset (all if None; the first call must reset all, as cfsim).
- `designs` (M, D_raw) for the M masked rows, or pool row indices, or None (draw from the pool's bank).
- Rows that fail the gate (6.1) are **not** silently replaced: they are reported in `info["design_rejected"]`
  with the failing flag, and replaced by a bank design only if `cfg.fallback="bank"` (marked per row, like
  aerodeck's `sample_trusted` fallback); otherwise `reset` raises.

### 11.3 `step(fw_goal (N,6), quad_goal (N,6), shaping_scale=1.0) -> views, reward (N,2), done (N,), info`
Runs 10 ticks. An environment that ends mid-step freezes for the remaining ticks. With `auto_reset`, finished
environments are reset at the end of `step` (designs from the pool's current assignment policy, set by `train/`);
the returned views belong to the new episode and `info["final"]` holds the finished one's views, outcome and stats
(cfsim `final_obs` pattern). Reward columns: `[fixed-wing, quad]`.

### 11.4 `info` contents (tensors on device unless stated)
`t` (N,) and `tick` (N,) int64; `episode_id` (N, 2) = (env, episode counter); `events` (N, n_events) bool this step;
`outcome`, `winner`, `reason` codes (N,) on done rows; `outcome_est`; `truth` {fw: pos, vel, quat, airspeed, alpha,
beta, n, agl, battery_used, controls_actual; quad: pos, vel}; `quad_est` {pos, vel}; `goals` {fw, quad_raw,
quad_guarded}; `design` {pool_row, hash index}; `design_rejected`; `final` (on auto-reset); `episode_stats` (on done
rows); `names` (host-side constant tuples for every code, given once).

### 11.5 Seeds and determinism
- Every random draw is a counter-based hash of `(seed, env index, episode counter, draw index)` (Philox or
  SplitMix64 in int64 torch ops, `sim/rng.py`), never a shared stream. So an episode is reproducible from its
  `episode_id` alone, independent of batch size and of what other environments do (Stage 0 could not do this: its
  draft field shared one stream).
- Same device, same torch build, same config, same Goal streams → **bitwise identical** episodes. Determinism mode in
  tests: `torch.use_deterministic_algorithms(True)`; `step` uses no atomics (`index_add_`, `scatter_add_`); the
  Triton lookup is a gather (deterministic) and is covered by the golden tests.
- Across devices (CPU vs CUDA, 3090 vs Blackwell): same outcome and trajectories within a tolerance (S15), not bits.

### 11.6 Dtype and device
float32 state, int64 counters, bool flags; everything on `device`; host copies only at episode end for logged
environments (12) and for stats.

## 12. Logs and replays (requirement 9)

One schema for sim and real, owned by `contracts/` (`contracts/log_schema.py`, `CONTRACT_VERSION`), so `viz/`, Alloy
and `real/logs` read the same columns (plan-tasks rule 5, E4).
- **Episode header**: `SIM_VERSION`, `CONTRACT_VERSION`, version manifest hash (13.1), seed and `episode_id`,
  design vector + hash + pool gate flags, QuadModel version/hash, pilot version/hash, terrain id/hash/datum,
  config hash, outcome, winner, reason, t_end, min_sep, `outcome_est`, episode stats.
- **Streams** (long format, one row per sample per body): `run_id, source (sim|real), episode, t, body
  (fixedwing|quad|marker), kind (truth|estimate|goal_raw|goal_guarded|plan), frame (game|room), x, y, z, vx, vy, vz`
  plus body-specific columns (quaternion, airspeed, α, β, n, controls, battery; quad estimate). 10 Hz by default,
  100 Hz on request. Room-frame columns are derived with `contracts.frames`, never re-scaled elsewhere.
- **Events**: `(t, body, event, values)`.
- **Mechanics**: a device ring buffer for the environments in `log_mask`, copied to host asynchronously when they
  finish; written as Parquet under `runs/<run>/episodes/` (not in git, README rule 6). Logging off costs nothing.
- **Replays**: exact replay from header + Goal streams (`sim/replay.py`, bitwise on the same device); visual replay
  from the streams (`viz/`).
- **Scenario export (S8)**: `sim/scenario.py` cuts the fixed-wing's trajectory to the window inside the room
  footprint (the last ~170 m) and writes `t, x, y, z, vx, vy, vz` in the game frame for `real/tello/choreo.py`
  (plan-tello §6), with the episode header.

## 13. Freeze criteria (requirement 10)

### 13.1 `SIM_VERSION`
`sim/version.py`: semantic version; `manifest()` lists the hash of every input that can change behaviour:
`SimConfig` (incl. rules and rewards), aerodeck checkpoint and trust-region JSON, DeckPool bank, pilot weights,
QuadModel weights/version, terrain file, contracts version, sim source hash. Any change to a behaviour input bumps
the version; the league refuses to mix checkpoints trained on different versions unless told to.

### 13.2 Golden episodes
At least 16, stored as (config, seed, designs, Goal streams, expected event sequence, final-state hash):
one per layout family present in the pool, one ending in each terminal event of 10.2 that is reachable, both
teachers against each other, one long timeout. Pass: bitwise identical replay on the device they were recorded on;
same outcome and trajectories within tolerance S15 on the other devices.

### 13.3 Tests (each in `sim/tests`, `fixedwing/tests`, `quadcopter/tests`)
- **One test per rule** in 10.2 (a scripted state that triggers exactly that event, and one just short of it) and
  for the precedence cases of 10.3.
- Reward sum = table; ordering brute force (10.4).
- RK4 convergence (section 5) and per-design RK4 margin rejection.
- Structural, model-exit, contact and battery-empty triggers on scripted flights; heading-aware start reproduces
  aerodeck's `fly()` exactly when heading = 0.
- `goal_guard`/`extrapolate` parity: the sim's quad target stream equals what the runner's target callable would
  produce for the same Goals (a test against `contracts` alone, no cfsim import).
- Frames: a round trip room → game → room is identity; scale only in `contracts.frames` (grep test).
- No host sync in `step` (`set_sync_debug_mode("error")`), import guard (H4), CPU run of the whole suite.
- Determinism: same seed twice → identical; episode reproducible from `episode_id` under a different batch size.
- Terrain: off-map impossible by 8.2; relief check refuses a bad site; flat fallback.
- Pool: untrusted, non-tier-1 and failed-LQR designs are never flown.

### 13.4 Throughput (proposed targets, measured at SIM1 and at the freeze)
`python -m sim.bench --device cuda --n 1024 4096 16384 65536`, LQR pilot, stub and fitted quad, brains replaced
by constant Goals; reported as simulated seconds per wall second and environment-steps per second, plus peak memory.
| GPU | Proposed target (estimate) | Basis |
|---|---|---|
| aether RTX 3090 (24 GB) | ≥ 2,000 simulated s per wall s at N = 4,096 | the fixed-wing RK4 alone allows ~5,500 (section 5); pilot, quad, rules and terrain assumed to cost at most as much again |
| Antioch RTX Pro 6000 (96 GB, Blackwell) | ≥ 2 × the 3090 figure at the best N | more memory allows larger N; *estimate*, to be measured |
If the 3090 target is missed, the levers in order: CUDA-graph capture of the 10-tick loop; the 50 Hz fixed-wing option
(section 5); smaller pools per batch.

## 14. Milestones (with pass conditions)

| # | When (plan-tasks gates) | Delivers | Pass |
|---|---|---|---|
| SIM0 | by G0 (11:30) + 1 h | contracts stubs consumed; `GameEnv` with flat ground, `StubQuad`, `LQRPilot` on a fixed bank of gated designs; rules, rewards, auto-reset, views, info | full test suite green on Mac CPU; one episode end to end on CPU and CUDA; import guard and no-sync test pass |
| SIM1 | G1 (~12:30) | teachers (S3) play full games on the 3090; start geometry calibrated; throughput on the 3090 (and Antioch if unlocked) | each side wins 30–70 % from start geometry only; bench report committed with numbers |
| SIM2 | before G3 | terrain (chosen site or flat), contact; logging and scenario export; replays readable by `viz/`; golden episodes recorded; trust region synced from cfsim | goldens replay bitwise on the 3090; a replay renders in `viz/`; one sim episode loads in Alloy next to a real log |
| SIM3 = freeze | G3 (~13:15) | fitted QuadModel swapped in (or stub kept and versioned if E2 is late); `SIM_VERSION` 1.0.0 with manifest | all of section 13: per-rule tests, goldens on both GPUs (bitwise on the recording device, tolerance on the other), throughput measured on both GPUs, convergence test |
| SIM4 | during the league | only bumps: fitted QuadModel refit on real logs (E2), MLP pilot (S3b) | goldens re-recorded for the new version; the anchor panel reruns on the new version before comparing |

## 15. Open decisions (each with a proposal)

| # | Decision | Proposal | Source / reason |
|---|---|---|---|
| S1 | Tick rate | 100 Hz for both vehicles, brains at 10 Hz; 50 Hz fixed-wing only as a measured throughput fallback | Section 5 |
| S2 | Location | **Decided (user, 11:30): Blue Mountains** (Katoomba / Jamison Valley area); the marker site inside it is chosen by the build tool (flattest footprint with the most relief within reach); flat ground stays as fallback | 8.5 |
| S3 | Elevation data | Copernicus GLO-30 tile S34 E150 (public AWS open-data bucket) for v0; a GA 5 m tile later if one covers the site | 8.5 |
| S4 | Start geometry (R0 range, h0, heading spread) | calibrated at G1 for 30–70 %; R0 > 145 m | S3 in plan-tasks (balance from start geometry only); quad box geometry |
| S5 | t_max | the formula of 8.4 over the gated pool, no extra margin | physics of the slowest airframe |
| S6 | Model-exit hold time | **Decided (user): none**, the episode ends on the first tick outside the grid | any hold time would be invented |
| S7 | Structural rule | **Decided (user): crash at limit load +3.8 and at −1.52** | O2, 14 CFR 23.337(a)(b) |
| S8 | Battery voltage vs charge | nominal voltage throughout; log charge used | no discharge curve in the catalogue; aerodeck's assumption |
| S9 | Motor lag | first-order with τ from the DC-motor model (rod inertia, estimate) | catalogue data + physics; the alternative is no lag |
| S10 | What the fixed-wing sees of the quad; Tello-track delay | quad truth; no delay until T7 measures one | the fixed-wing brain never runs on stage; no corruption (agreed) |
| S11 | Fixed-wing height band scope | only inside the room footprint + tag radius | it exists for stage separation (P2) |
| S12 | Data in git | **Decided (user): everything needed to reproduce across dev machines goes in git**: heightmaps, terrain manifests, the deployed surrogate checkpoint (`aerodeck/checkpoints/`, done), the design bank the sim flies | overrides README rule 6 for these files |
| S13 | Wind | off in v1.0 | aerodeck has none; adding it later is a version bump (Dryden, MIL-F-8785C, is the sourced model then) |
| S14 | Time cost | total 0.2 per episode: c = 0.2 / t_max | `plan-intercept.md` ordering proof needs c·t_max < 0.5 |
| S15 | Cross-device and convergence tolerance | 7.5 cm (1 % of the reach radius) on golden positions; same outcome | reach radius, P2 |
| S16 | Powertrain density | **Needed (S2 = Blue Mountains, ~1,000 m, ISA ρ ≈ 9 % low)**: aerodeck adds `DeckBuilder.build(..., rho=)` so the powertrain tables are built at the site density | 6.6 |
| S17 | Quad fence judged on truth or estimate | truth (stricter than hardware), estimate in `outcome_est` | Stage 0 choice, keeps the exploit closed |
| S18 | Quad model form and stub τ_v | stub τ_v from one cfsim TrackingExpert run; fitted v1 = per-axis ARX + saturation + estimate-error process | 7.3, 7.4 |
| S19 | Gate failures at reset | raise by default; `fallback="bank"` marked per row for training | aerodeck `sample_trusted` semantics |
| S20 | How the quad wins | **Decided (user, 2026-12-05): only a truth 3D sphere-sphere collision. The quad must track and physically hit the fixed-wing; no proximity, cylinder, tripwire or shaping term may give it a win. Fixed-wing crashes/fouls stay fixed-wing losses but are reported apart from hits.** | user; §10.2 |
| S21 | Contact on stage | **Decided (user, 2026-12-05, amended): no contact on stage.** In the sim the quad wins only by a truth sphere-sphere collision (S20). On stage a mandatory proximity guard (`contracts/guard.py`, run by the stage bridge, not the policy) stops the quad (brake to hover, then land) when the predicted separation to the Tello falls under **0.5 m (user, real units; = 25 m in the ×50 game frame)**, to be checked against the stopping distance at its speed plus both vehicles' real radii plus the quad's measured position-estimate error (Crazyflie and Tello datasheets, runner telemetry p95); the guard firing scores the hit on stage. Plus prop guards, a person on the kill switch, geofence, people clear of the flight volume (owner Ethan) | user; plan-tello; plan-tasks E3 |
| S22 | G1 start-balance gate | **Decided (user, 2026-12-05): report-only. Train on the current start geometry (§8.4 defaults); the quad stays the slight underdog (teacher vs teacher: quad hits 30–34 %, fixed-wing reaches 49–60 %).** | user; train/league/bars.md |
| S23 | Safety layer under the brains | **Decided (user, 2026-12-05): the low level that every brain's Goal passes through enforces the safety limits.** The fixed-wing envelope limiter shares its load reserve with the teacher and soft guards. The quad guard accounts for response distance and Flow estimate error around the no-go ring, fence top and floor as described in §9. Cloned brains at roughly 5% bounded-action RMS had 150/192 fixed-wing envelope or structural failures and 50–58/192 quad no-go fouls. | user, league warm start G3, [safety evaluation](../train/sanity/safety.md) |
| S24 | Terminal payoffs | **Decided (user, 2026-12-05): only a hit (quad) or a reach (fixed-wing) pays.** Timeout 0 / 0 (was −0.5 / +0.5); the other side's crash pays 0 (was +0.5); own crash or foul stays −5. Reason: a +0.5 timeout paid the quad to park and run out the clock instead of committing to the capture, and paid the fixed-wing to loiter. Outcome ordering still holds (`verify_ordering`: gap 0.55 per side). | user, `sim/rewards.py` |
| S25 | Airframe inside the league | **Decided (user, 2026-12-05): the fixed-wing's geometry is a policy trained inside RL.** A diagonal Gaussian over the continuous geometry fields of one layout (normalised trust-box units) samples a population each league update; designs failing only `balance_ok` are rebalanced by moving the wing fore/aft (smallest move that passes all seven gates on every map; no gate relaxed); passing designs are the bank both sides fly that update; the distribution follows the NES policy gradient of the fixed-wing's own terminal payoff (S24) per airframe. Surrogate designs only until truth-confirmed. `train/league/airframe.py`, `--airframe-rl`. | user, plan-train §5 |

## 16. Requests to other owners

| To | Request | Needed by |
|---|---|---|
| aerodeck (Michael) | sync `runtime/trust.py`, `trust_region.json`, the reset sampler and the all-layout checkpoint reference from cfsim `bea177e` into airleague | SIM0 (bank) / SIM2 (codesign) |
| aerodeck | `DeckBuilder.build(..., rho=)` passing density to the powertrain tables (only if S16 picks a high site); a config switch to force the torch lookup (H6) | SIM1 |
| fixedwing (Michael) | `DeckSlots` row assignment, heading-aware start, motor lag, battery, limits, `LQRPilot` | SIM0 |
| contracts (Michael) | `Goal`, `Track`, `Outcome` with neutral names and the event list of 10.2; `frames` with `RoomConfig`; `goal_guard()` and `extrapolate()` used by both the sim and the real bridge; log schema of section 12 | G0 |
| quadcopter (Ethan) | `StubQuad` at SIM0; the stub's τ_v from one cfsim run; `FittedQuad` per 7.4 | SIM0 / G3 |
| policy (Michael) | `observe()` consumes the views of 10.5 | SIM1 |
| train/ops (Teammate B) | Antioch: torch with sm_120 and a Triton that supports Blackwell, or the torch-lookup switch | SIM1 |

## Appendix: numbers used and where they come from
| Number | Value | Source |
|---|---|---|
| Crazyflie control rate | 100 Hz | `deploy/runner.py`, `plan-mlp.md` |
| MLP #2 target speed | 0.5 m/s room → 25 m/s game | `runtime/mlp.py` `max_target_speed`, A5 |
| Teacher per-axis velocity cap | 1.1 m/s | `runtime/expert.py` (firmware limit × 1.1) |
| Scale | ×50 length, ×1 time | P1 |
| Quad box | ±1.7 m room → ±85 m | `plan-track.md` trained volume |
| Bands | quad 0.3–1.0 m room; Tello ≥ 1.3 m | P2, plan-architecture D3 |
| Tag, reach, no-go | 0.5, 0.15, 0.8 m room → 25, 7.5, 40 m | P2, D4 |
| Quad fouls | 0.7 m/s for 0.2 s; tilt 30°/45° | Stage 0, `deploy/safety.py SafetyConfig` |
| Estimate errors | ±8 % velocity scale; start offset sd 0.033 m | Stage 0 (cfsim estimator; `measure_takeoff_offset`) |
| Fixed-wing limit load | +3.8, −1.52 | 14 CFR 23.337(a)(b), aerodeck O2 |
| Deck grids | V 8/16/32 m/s, β ±20°, α ±90° | plan-aerodeck A.2 |
| Build cost | 138 ms / 4,096 (3090) | perf.md |
| RK4 step | 7.46 ms / 4,096 (3090) | perf.md |
| RK4 stability | \|λ\|·dt ≤ 2.785 | standard RK4 stability region |
| ISA density | 1.225 kg/m³ at sea level; 1.112 at 1,000 m | ISO 2533 |
| Stage 0 rewards | ±1, ±0.5, −5, 0.2 total time cost, shaping ≤ 0.1, smoothing ≤ 0.05 | `plan-intercept.md`, Stage 0 `round_rewards` |
