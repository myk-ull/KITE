# plan-policy.md: observations, brains, residual pilot, training interface (PL1, v0)

Spec only; Codex writes the code in `policy/` (owner Michael). Rules as in every spec here: every bound names its
source or is an OPEN decision; neutral names (the fixed-wing reaches the marker, the quad tags the fixed-wing).
Read with `docs/plan-sim.md` (views §10.5, residual pilot §6.7, Goals §9), `docs/plan-tasks.md` (P3, P6, §4a),
`contracts/` (Goal, Track, goal_guard), `quadcopter/api.py`, `fixedwing/pilot.py`.

## 1. Decisions (user, 2026-12-05)
| # | Decision |
|---|---|
| D1 | Two-tier per side (P6). The fixed-wing low level is LQR + a learned residual δ (plan-sim §6.7), trained jointly with the fixed-wing brain from G3 on. The quad low level is MLP #2, never trained here. |
| D2 | **Same architecture both sides, separate weights**: same trunk type and size; per-side input projections and output heads (P3). |
| D3 | **GRU first, transformer behind the same interface** (P3); the ablation decides. |
| D4 | **Rich telemetry.** The quad brain sees everything the real Crazyflie reports (§2.1), not only position and velocity. The fixed-wing brain sees its full sim state, terrain ahead and its airframe's capabilities (§2.2). |
| D5 | **Asymmetric actor-critic**: actors see their own views; each side's critic sees both sides' truth (MAPPO-style centralised critic). |

## 2. Observations (built by `policy.observe`, the same function in sim and on stage)
Every feature is in the side's own frame where that removes a symmetry (heading frame for horizontal vectors),
normalised by a constant with a named source (scales of the game: tag 25 m, reach 7.5 m, quad box, speeds from the
aircraft's own envelope), never by batch statistics (so stage and sim normalise identically).

### 2.1 Quad (runs live on stage: every feature must exist on the real drone at 10 Hz)
| Group | Features | Real source (runner) | Sim source |
|---|---|---|---|
| Self estimate | position, velocity (game frame via `contracts.frames`) | `stateEstimate.x/y/z/vx/vy/vz` | QuadModel estimate |
| Self attitude and rates | roll, pitch, yaw; gyro x/y/z | `stateEstimate.roll/pitch/yaw`, `gyro.x/y/z` | QuadModel (needs §5 extension) |
| Self power | battery voltage | `pm.vbat` | QuadModel (needs §5) |
| Low-level command | MLP #2's last roll, pitch, yaw-rate, thrust | runner's `action` record | QuadModel (needs §5) |
| Telemetry health | sample age | runner `sample_age` | QuadModel (needs §5) |
| Within-tick history | the 10 telemetry samples since the last brain tick (100 Hz → 10 Hz), not just the last | runner telemetry stream | QuadModel per tick |
| Other (fixed-wing) | position, velocity, acceleration, heading, bank | the Tello plan (`TelloTrack` source `plan` = the sim trajectory) | sim truth |
| Game | marker, time left, own last guarded Goal, quad box and band, no-go radius | config | config |
**Interface (agreed with the quad session):** `policy.observe` takes the runner's own records, identical in sim and
on stage: `telemetry (N,13)` = the runner `log` row (est x/y/z m takeoff frame, vx/vy/vz, roll/pitch/yaw deg with the
firmware's legacy pitch sign, gyro deg/s, vbat V), `last_action (N,4)` = the runner `action` record, `sample_age (N,)` s.
In the sim these come from `QuadOut` (`telemetry_source` = "fitted" | "stub"; FittedQuad's age is its real 10 ms
telemetry delay, runner measured p50 8.3 / p95 10.3 ms). Conversion to the game frame happens inside `observe` via
`contracts.frames`, once.
Excluded until the fitted QuadModel reproduces them faithfully: raw Flow-deck flow and quality, ToF range. A feature the
sim cannot fake well is one the brain will lean on and lose on stage.

### 2.2 Fixed-wing (sim only: the stage replays its flight, so it may see the full sim state)
| Group | Features |
|---|---|
| Self | position, velocity, attitude (quaternion → heading-frame gravity vector + bank, pitch), airspeed, α, β, body rates, load factor, height above terrain, specific energy, battery used, actual surfaces and throttle |
| Terrain | height above terrain sampled on a fan ahead (bearings and ranges in OPEN config; ranges scaled by the aircraft's own turn radius at its trim speed), plus the terrain normal under the aircraft |
| Airframe (static token) | capability features from its own deck, not the raw design vector: V_S, V_omin, V_omax (plan-aerodeck §9.1), max sustained load factor, turn radius and climb rate at trim, mass, span, layout one-hot |
| Other (quad) | truth position, velocity (plan-sim S10) |
| Game | marker, time left, own last Goal, quad box and band |

## 3. Brains (`policy/brains.py`)
- **Tokens**: one token per brain tick (the §2 features of that tick → per-side linear projection → d_model), plus one
  static token (airframe for the fixed-wing; role for the quad). Context: 32 ticks = 3.2 s (P3).
- **Trunk** (shared design, separate weights per side): `GRUBrain` (default) and `TransformerBrain` (causal, KV cache
  for 10 Hz stepping) behind one interface `act(tokens, memory) -> (dist, value_input, memory)`.
- **Size**: small, ~0.5–2M parameters (d_model and depth in OPEN config). Size is not the bottleneck: at 65,536
  environments × 10 Hz a 1M-parameter model is ~1.3 TFLOP/s (estimate), small for the RTX Pro 6000.
- **Heads**:
  - fixed-wing Goal = relative waypoint in its heading frame (distance-bounded by its own envelope: tanh × the distance
    it can fly in one Goal horizon at V_omax) + desired speed in [V_omin, V_omax] → converted to the contracts Goal;
  - quad Goal = velocity direction + speed, tanh-bounded at 25 m/s game (MLP #2's 0.5 m/s ×50, A5);
    `goal_guard()` integrates the position from the quad's estimate and clamps (as on stage).
  - Diagonal Gaussian over the pre-tanh outputs (log-prob corrected for tanh).
- **Critics**: per side, input = both sides' truth + the game state + the airframe token (D5); never used on stage.

## 4. Residual pilot in training (fixed-wing, from G3)
The fixed-wing's action per brain tick = Goal (10 Hz) + 10 residual δ sub-actions (100 Hz, `fixedwing/residual.py`).
Joint PPO: the log-prob of a brain step = Goal log-prob + Σ residual log-probs; one fixed-wing critic; residual on its
own (lower) learning rate; |δ| penalty with a fade schedule set by `train/`; δ authority widened in stages if time
allows. Before G3 the residual is off (δ = 0), so the brains learn on a fixed, known-good pilot.

## 5. Requests to other owners
- **quadcopter (Ethan)**: extend `QuadOut` with attitude (roll, pitch, yaw), gyro, battery voltage, MLP #2's last
  command and sample age, per 100 Hz tick, in room units. `StubQuad`: plausible values (attitude from the
  commanded acceleration, constant vbat, zero age) flagged as stub. `FittedQuad`: fitted from cfsim, which simulates all
  of them (`cfsim/state.py OBS_FIELDS`).
- **sim (Teammate B)**: views pass these through (`sim/views.py`), plus the fixed-wing's terrain fan and load factor,
  and both sides' truth for the critics.
- **real (Ethan, E3)**: the bridge builds the quad's observation with `policy.observe` from the runner's 13 log fields,
  the action record and sample age; the Tello plan supplies the other side's features.

## 6. Training interface (for `train/`)
`policy.api`: `observe(views, side) -> tokens`, `Brain.act`, `Brain.evaluate(tokens, actions, memory) -> (log_prob,
entropy, value)`, teachers with the same `act` (quad lead pursuit through `goal_guard`; fixed-wing guidance to the
marker with terrain avoidance), `save` / `load` (weights + config + feature-spec hash + SIM_VERSION + CONTRACT_VERSION;
load refuses a feature-spec mismatch). Stage inference: quad brain only, 10 Hz, its own thread (E3).

## 7. Ablations (TR6)
Memory (MLP without history / GRU / transformer), context (8 / 32 / 64 ticks), rate (2 / 5 / 10 Hz), telemetry (quad
with position+velocity only vs full §2.1), airframe features (capabilities vs raw design vector), residual on/off.

## 8. OPEN
d_model, depth, heads; terrain-fan bearings and ranges; residual authority schedule; normalisation constants not yet
tied to a game or airframe scale; which within-tick telemetry summary (all 10 samples vs last + mean/std).
