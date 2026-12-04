# sim

**Owner:** Teammate B · **Tasks:** S1, S4 ([plan-tasks.md](../docs/plan-tasks.md))

The game: a batched GPU world with one fixed-wing and one quad per environment. Arena and start geometry, rules (tag, reach the marker, no-go zone round the marker, height bands), outcome judged from truth only, rewards, anti-exploit monitors.

**Public API** (`sim/api.py`): `GameEnv(config, device)`: `reset(designs)` (airframe design vectors are passed in by `train/`), `step(fixedwing_goals, quad_goals) -> (state, reward, done, outcome)`.

**May import:** `contracts`, `fixedwing`, `quadcopter`.

Ethan's Crazyflie-vs-Crazyflie game (`docs/intercept.md` on cfsim branch `intercept/stage0`) has rules and a replay viewer worth reusing.
