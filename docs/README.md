# docs

**Owner:** Michael. Plans and specs; no code. Agent rules: [../AGENTS.md](../AGENTS.md).

## What to read

| Doc | What it is | Status |
|---|---|---|
| [plan-tasks.md](plan-tasks.md) | **Start here.** Decisions, what exists, every remaining task in order, gates, fallbacks | current |
| [plan-sim.md](plan-sim.md) | The GPU game simulator: clock, fixed-wing, quad, terrain, rules, API, logs, freeze | current (v0 built) |
| [plan-aerodeck.md](plan-aerodeck.md) | The airframe surrogate: design vector → full flight model, trust region, flyability labels | current (built) |
| [plan-quad.md](plan-quad.md) | The real Crazyflie + MLP #2 as a PyTorch quad model (hybrid), jobs, validation, calls Q1–Q10 | current (in progress) |
| [flight-card-mlp2.md](flight-card-mlp2.md) | What Ethan flies today to measure the Flow-deck scale and validate the quad model | current |
| [plan-tello.md](plan-tello.md) | The Tello: setup, what it reports (`TelloTrack`), choreography, hardware tests | current |
| [plan-architecture.md](plan-architecture.md) | First architecture draft (3-DOF, old framing) | **superseded**; history only |

## Designing the policy and model architecture: inputs

The next spec is `plan-policy.md` (task PL1 in plan-tasks). What it builds on:

| Question | Where it is answered or constrained |
|---|---|
| What the two brains are and what is frozen below them | plan-tasks §2 P3, P6, P7; plan-sim §9 |
| The clock: physics 100 Hz, brains 10 Hz | plan-sim §5 |
| What each side may see each tick | plan-sim §10.5 (views); no sensor corruption (A12) |
| What a brain outputs (`Goal`: position + velocity) and how it is clamped | `contracts/messages.py`, `contracts/guard.py`; plan-quad §2 (what MLP #2 can follow) |
| The env API the brains are trained through | plan-sim §11; `sim/api.py` |
| Rules, outcomes, rewards | plan-sim §10 (rewards are task SM1) |
| What the fixed-wing brain can condition on (its airframe) | plan-aerodeck §3 (design vector), §6 (deck contents); `fixedwing/pilot.py` |
| Self-play, league, anchor panel | plan-tasks §5 |
| Compute | plan-tasks §5; `sim/README.md` (measured throughput) |
| Running on the real drone (10 Hz in its own thread, takeoff frames) | plan-tello §2; plan-tasks E3 |
