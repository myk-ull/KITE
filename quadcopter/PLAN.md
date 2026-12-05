# quadcopter/ plan: the ×50 Crazyflie for the game sim (task E2, owner Ethan)

Branch `ethan/quad-model`. Spec sources: `docs/plan-architecture.md` (rules 1–4, contracts), `docs/plan-tasks.md`
(A5, P1, E2), `quadcopter/README.md`. MLP #2 = `external/cfsim/models/track/student.npz` (unchanged, A5).

## Goal
A batched PyTorch model of "real Crazyflie + MLP #2 + Flow deck" responding to brain `Goal`s, for `sim/` to train the
quad brain against. It outputs the drone's **truth** (for the outcome) and its own **estimate** (what the brain sees).
It must not be optimistic: the brain learns tactics against it, and a model that turns, brakes or accelerates better
than MLP #2 really does would teach moves the real drone cannot make.

## Scale rule (P1): the model runs at ROOM scale, real time
Goal (game frame) → ÷ λ → model steps in room metres at real time → × λ → truth / estimate (game frame).
λ = 50 for positions and velocities, time × 1. No physics is scaled: inside, it is the 3 cm drone in the room.
λ comes from `contracts` once frozen (0.2); until then `quadcopter/_scale.py` holds `LAMBDA = 50.0` with a TODO.

## Public API (`quadcopter/api.py`), README's API extended only where the sim needs it
```
QuadModel(params=None | QuadParams | path_to_json, n=..., device="cpu", seed=0)
  reset(mask=None, start_pos_game=None)       # hover at start (game frame); new per-env param draw + estimate error
  step(goal_game (n, 6) [pos3, vel3]) -> (truth (n, 6), estimate (n, 6))   # game frame, pos + vel, dt = 0.01 s
  dt = 0.01; params; state_dict()/load_state_dict() for checkpoints
```
Goals arrive at 10 Hz from the brain via `goal_guard()` (speed ≤ 0.5 m/s room, pos integrated from vel, fence
clamp); `step` is called at 100 Hz with the latest Goal (zero-order hold). Device-agnostic, no Python loops over envs.

## Model form (grey box, fitted; every parameter has a per-env random spread)
1. **MLP #2 closes the loop on its ESTIMATE**, not on truth: the controller acts on `est = truth + e`. So a Flow-deck
   scale error makes the drone fly further in truth, as on the real drone.
2. Per horizontal axis and for z separately: `a_cmd = kp (g_pos(t − delay) − est_pos) + kd (g_vel − est_vel)`,
   first-order lag `tau` on acceleration, |a_xy| ≤ `a_max` (tilt limit), |v_xy| ≤ `v_max`, z with its own gains/limits.
3. Estimate error `e`: start offset N(0, 0.033 m) per horizontal axis; scale error `e += s · v_truth · dt` with
   per-env `s ~ N(s0, σ_s)` (`s0` = 0 from cfsim; the E0 real-drone knob, set from real flights); random walk σ_rw.
   z estimate from the ToF ranger: small noise only.
4. Process noise sized so the model's spread over its random draws matches cfsim's spread over its physics draws.
If the fit shows this form cannot meet Q1–Q3, extend it (e.g. second-order lag, coupled axes) and write down why.

## Steps
1. **Stub** (unblocks `sim/` today): the form above with hand-set parameters (kp 2, kd 1.5, tau 0.1 s, delay 0.03 s,
   a_max 3.5 m/s², v_max 1.0 m/s; e: start offset only). Tests: API, shapes, devices, determinism, scale round trip,
   hover holds, a step Goal is reached.
2. **Record MLP #2 in cfsim** (offline, cfsim's own venv `/Users/ezo/cfsim/.venv`, code from `external/cfsim`):
   brain-style Goals: 10 Hz, passed through a local copy of the `goal_guard()` rules (speed ≤ 0.5 m/s, pos integrated
   from vel starting at the estimate), mixes of smooth curves, sharp velocity reversals, holds, and random 10 Hz
   changes; physics randomisation and the estimator ON; 12–20 s episodes. Seeds: fit 7100–7199, validation
   7200–7249, test 7300–7349 (test used once). Data to `runs/quad/` (ignored). Also record cfsim's own spread: each
   test Goal sequence flown with 8 physics draws.
3. **Fit** the parameters and spreads (least squares on multi-step rollouts, not one-step), on fit seeds; pick on
   validation seeds; parameters saved as JSON in `quadcopter/params/mlp2_cfsim_v1.json` (+ provenance: cfsim commit,
   MLP #2 sha256, seeds).
4. **Check** on test seeds once → `quadcopter/REPORT.md`.

## Pass bars (pre-registered 2026-12-05, before any fit; test seeds; room units)
- **Q1 accuracy**: model truth vs cfsim truth on the same Goal sequence, position error at 1 / 5 / 10 s:
  p50 and p90 each ≤ 1.5 × cfsim's own run-to-run spread on the same Goals (8 physics draws), and p90 ≤ 0.15 m at 5 s.
- **Q2 not optimistic** (anti-exploit): on standard manoeuvres (step 1 m, full reversal at 0.5 m/s, 0.5 m/s circle
  r = 0.5 m, stop from 0.5 m/s) the model's time to reach / reverse / stop is ≥ cfsim's p25, and its peak speed and
  acceleration ≤ cfsim's p75.
- **Q3 estimate**: |est − truth| distribution at 5 / 10 s: model p50 and p90 within ±30 % of cfsim's.
- **Q4 speed**: ≥ 1 M env-steps/s on a GPU (report CPU and MPS numbers on the laptop).
- **Q5 safety**: no NaN/inf for any Goal input (incl. huge or non-finite Goals, which are rejected with an error).
A FAIL is reported with numbers; bars are not moved after the fact.

## Known gap
cfsim does not show the real drone's Flow-deck overshoot (up to 2.2×, `external/cfsim` commit 64a6fd7). `s0` is the
knob for it: set from E0/E1 real flights, then the brain is re-checked. Until then the model is cfsim-faithful only.
