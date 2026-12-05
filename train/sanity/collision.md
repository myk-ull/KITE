# 3D collision sanity

## Method

The fixed-wing flies the marker course with the bandwidth-tuned LQR and
the fixed-wing teacher. The parked quad holds its legal reset pose and its
Track is masked for the fixed-wing. Collision termination is enabled. Each
map uses seed 2 and 192 lanes, with gated bank rows assigned in order and
reused if the local bank has fewer than 192 rows. Closest approach includes
reset and every live physics tick through termination. Each lane contributes
one minimum centre-to-centre distance.

The evaluation supplies the half-span from the deck references and the
100 m fence top directly to the collision judge. The room ceiling also
sets the upper end of the quad's reset altitude distribution, which now
spans 15–100 game m. The quad radius is 3.475 game m.

## Results

| Map | Episodes | Distinct designs | Reached | Tagged | Fixed-wing model exit | Hit rate | Reach rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blue Mountains | 192 | 192 | 191 | 1 | 0 | 0.52% | 99.48% |
| Flat | 192 | 173 | 191 | 0 | 1 | 0.00% | 99.48% |

There were zero timeouts, quad crashes and dual crashes. Blue Mountains had
one truth/estimate outcome disagreement. Flat had zero. The Blue Mountains
contact occurred with a stationary quad and ended the episode under the
collision rule. Flat's sole miss terminated on a fixed-wing model exit.

| Closest 3D approach (game m) | Min | P05 | P25 | Median | P75 | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blue Mountains | 4.55 | 33.35 | 62.63 | 79.72 | 95.11 | 119.11 | 149.30 |
| Flat | 5.15 | 32.20 | 62.19 | 81.35 | 94.39 | 115.26 | 129.59 |

The fixed-wing radii spanned 0.850–1.259 game m on Blue Mountains and
0.728–2.306 game m on Flat. The episode deadlines were 29.43 s and 30.19 s,
respectively. The runs took 35.75 s and 33.15 s on the Mac CPU, including
bank loading and re-gating.

## Scope and handoff

The default `GameEnv` step still calls the legacy judge because its call
site is outside Job W's file list. The evaluation injects the deck radius
and the room fence into that call for the duration of the process. The
per-tick `truth_sep_3d` field supplies closest approach. The existing
horizontal `min_sep` stat retains its meaning.

The fixed-wing teacher uses 3D separation and a projected close pass to
decide when to turn away. It adds climb when that increases vertical
clearance, up to the deck's excess-power climb rate. The parked-quad run
masks the Track, so it exercises the marker course.

The requested teacher-versus-teacher collision sweep depends on new quad
collision guidance and was not run. No new tuning parameters or OPEN
items were introduced.

## Reproduce the parked-quad run

Run from the repo root after syncing dependencies and assembling the
[surrogate checkpoint](../../aerodeck/checkpoints/README.md).

```bash
uv run --no-sync python - <<'PY'
import torch

from contracts.api import messages as msg, room_to_game
from policy.api import FixedWingTeacher, observe
import sim.env as env_module
from sim.rules import fixedwing_collision_radius_m, judge
from train.league.common import map_config
from train.pilot.site import MAPS
from train.sanity.common import ParkedQuad, UnopposedEnv, load_pool, max_steps, parked_goal

torch.set_num_threads(2)
n = 192
with torch.no_grad():
    for name in MAPS:
        pool = load_pool(name, "cpu")
        cfg = map_config(name)
        quad = ParkedQuad(cfg.quad, n, pool.device)
        env = UnopposedEnv(cfg, n, pool.device, 2, pool=pool, quad=quad, auto_reset=False)
        try:
            views = env.reset(pool.bank[torch.arange(n) % len(pool.bank)])
            radius = fixedwing_collision_radius_m(env.slots.deck.refs[:, 1])
            ceiling = room_to_game(cfg.world.room.max_z_m)
            closest = (env.fw.state.pos - env._quad_out.truth_pos).norm(dim=-1)

            def measured_judge(rules, timeout, state, fw, quad_state, active, battery):
                result = judge(
                    rules, timeout, state, fw, quad_state, active, battery,
                    fixedwing_radius_m=radius, quad_ceiling_m=ceiling,
                )
                closest.copy_(torch.where(active, torch.fmin(closest, result.truth_sep_3d), closest))
                return result

            env_module.judge = measured_judge
            teacher = FixedWingTeacher()
            memory = None
            for _ in range(max_steps(env)):
                dist, _, memory = teacher.act(observe(views, "fixedwing"), memory)
                goals = dist.goal(dist.mode()), parked_goal(views)
                views, _, done, info = env.step(*goals, shaping_scale=0)
                if bool(done.all()):
                    break
            totals = info["outcome"].bincount(minlength=len(msg.OUTCOME_NAMES)).tolist()
            print(name, dict(zip(msg.OUTCOME_NAMES, totals, strict=True)))
            print("contacts", int(env.events[:, msg.EV_TAGGED].sum()))
            print("min/p05/p25/p50/p75/p95/max", torch.quantile(
                closest, torch.tensor([0, .05, .25, .5, .75, .95, 1]),
            ).tolist())
        finally:
            env_module.judge = judge
            env.close()
PY
```
