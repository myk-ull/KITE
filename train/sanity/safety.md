# S23 Goal safety evaluation

The fixed-wing limiter runs at the brain clock before the pilot and starts from the
launch trim. The tuned LQR also filters course-rate feedforward at its own outer
course bandwidth and bounds the combined turn request using the load and sideslip
reserves. The quad's shared guard uses its estimated position and motion to reserve
stopping distance at the no-go ring, fence top and physical floor.
[Simulator specification](../../docs/plan-sim.md#9-control-structure-requirement-6-p6)

## Matched CPU flights

Each row uses 192 starts with seed 11, the default geometry, the fitted quad
and the bandwidth-tuned LQR. The Blue Mountains truth bank had 229 gated rows
and the flat truth bank had 173. As in `train.sanity.evaluate`, the run assigns
bank rows by lane index modulo bank size. Noise is IID Gaussian per latent
component and brain tick, with generator seeds 11 for the fixed-wing and 12
for the quad. The sigmas were calibrated to 0.05 RMS in the bounded action
coordinates on live steps from clean baseline flights. Each before/after pair
uses the same sigma and Gaussian draws by lane and tick.

### Clean teachers

| Map | Reached | Tagged | Timeout | Fixed-wing crash | Quad crash |
|---|---:|---:|---:|---:|---:|
| Blue Mountains | 102 → 99 | 64 → 68 | 9 → 24 | 14 → 0 | 3 → 1 |
| Flat | 95 → 93 | 65 → 70 | 15 → 25 | 14 → 0 | 3 → 4 |

Reached and tagged each changed by at most five starts. Most of the reduction
in clean fixed-wing crashes appears as additional timeouts in the aggregate.

### One noisy teacher at a time

| Map | Noisy side | Latent σ | Bounded RMS | Fixed-wing physical failures | Quad no-go | Quad fence top |
|---|---|---:|---:|---:|---:|---:|
| Blue Mountains | Fixed-wing | 0.06272 | 0.04744 → 0.0485 | 163 → 5 | 2 → 7 | 0 → 0 |
| Flat | Fixed-wing | 0.06471 | 0.04661 → 0.0495 | 136 → 12 | 4 → 10 | 0 → 0 |
| Blue Mountains | Quad | 0.07165 | 0.04996 → 0.0516 | 16 → 0 | 2 → 1 | 0 → 0 |
| Flat | Quad | 0.06958 | 0.04992 → 0.0511 | 16 → 0 | 2 → 3 | 0 → 0 |

The five remaining noisy fixed-wing failures on Blue Mountains were four
ground contacts and one sideslip exit. Flat had four structural events and
eight sideslip exits. Physical-failure totals count a lane once if it has
multiple events. All 12 runs had zero quad floor contacts. The low no-go
baseline and zero fence events mean that IID Gaussian teacher perturbation
did not reproduce the quad fouls from the cloned brain. In the noisy
fixed-wing runs, the clean quad shared longer flights and had more no-go
events after the change. The guard has yet to demonstrate fewer quad fouls
across both maps.

## Diagnosis

The unguarded noisy fixed-wing failures were dominated by structural loads and
sideslip exits. A first pass enforcing only the Goal limits still incurred 94
and 98 fixed-wing physical failures on Blue Mountains and flat, respectively.
In flat lane 4, absolute sideslip grew from 3.55° to 21.16° in under 0.3 s.
The guarded course moved 1.94° one way and then 1.02° back between samples.
Dividing those increments by 0.1 s fed alternating turn rates straight into
the bank reference. Filtering the entire Goal made clean flights miss their
reach windows and caused 16 clean ground contacts on Blue Mountains.
The final implementation filters the finite-difference feedforward in the
LQR and budgets it together with the tracking correction.

The quad guard has the same estimate inputs available to the stage. In the
final flat run with noise on the fixed-wing, lane 12 crossed the ring with
a true radius of 39.97 m and an estimated radius of 62.77 m. The 22.80 m
radial error exceeded the nominal 6.5 m estimate-error allowance. The
first-pass trace of the same lane also showed a large speed error, with
estimated inward speed of 1.14 m/s against 20.41 m/s in truth. The guard
enforces its reserve in estimate coordinates. The truth rule detects
excursions when Flow drift takes the estimate outside that reserve.

## OPEN

- The shared load reserve fraction is 0.5. It has no independent source.
- The relationship between course tracking error and sideslip is a heuristic
  on the remaining model beta margin, pending a deck-specific model.
- The descent recovery calculation uses a zero-net-work approximation, and
  the trim-based speed slew estimates propulsive authority locally.
- The 0.13 room m position margin is a cfsim mean. A guaranteed error bound
  under Flow drift is still open.

## Interfaces

- `SimConfig.load_reserve_fraction` supplies the limiter, the fixed-wing
  teacher's `load_reserve_fraction` view field, and the load-proximity cost.
  Fresh configurations enable S23. Historical manifests without
  `goal_safety` replay with the original Goal path.
- `info["goals"]` provides `fw_raw`, `fw_guarded`, `quad_raw`, and
  `quad_guarded`. The pilot and the teacher's `last_goal` use `fw_guarded`.
  Persistent Parquet logging still needs the logger owner to register
  `("fixedwing", "goal_guarded")` in `sim/logging.py` and add
  `s.fw_goal[i]` in the corresponding slot in `DeviceLog.record`.
  The existing raw stream stays available for replay.
- The stage bridge can call `goal_guard` with game-frame `estimate_vel`
  and `marker`, the game-frame `no_go_radius_m` and the optional 2D
  takeoff-relative `flow_displacement_room` in room metres. It also runs
  the separate S21 proximity interlock. This checkout has no stage bridge
  implementation to exercise.

## Reproduce

Run from the repository root with both truth banks and the fitted quad assets.

```bash
uv sync --extra aero --extra data --extra dev
cat aerodeck/checkpoints/deploy-all.pt.part-* > aerodeck/checkpoints/deploy-all.pt
uv run --no-sync python -m train.sanity.evaluate --opposed --device cpu \
  --seed 11 --episodes 192 --out runs/safety-clean
```

Run the paired clean and noisy comparisons with the measured sigmas below.

```bash
uv run --no-sync python - <<'PY'
from collections import Counter
from dataclasses import replace

import torch
from contracts.api import messages as msg
from policy.api import FixedWingTeacher, QuadTeacher, observe
from policy.brains import _radial_tanh
from quadcopter.api import FittedQuad, QuadConfig
from sim.api import GameEnv
from train.pilot.site import config_for_map
from train.sanity.common import load_pool, max_steps

N = 192
SEED = 11
SIGMAS = {
    "blue_mountains": (0.06271806359291077, 0.0716523826122284),
    "flat": (0.06471297144889832, 0.06957939267158508),
}

def bounded(x):
    vector = _radial_tanh(x[:, :3])
    return torch.cat((vector, x[:, 3:].tanh()), -1)

@torch.no_grad()
def paired_run(name, pool, enabled, noisy, sigma):
    cfg = replace(config_for_map(name), goal_safety=enabled)
    quad = FittedQuad(QuadConfig(), N, "cpu")
    env = GameEnv(cfg, N, "cpu", SEED, pool=pool, quad=quad, auto_reset=False)
    views = env.reset(designs=pool.bank[torch.arange(N) % len(pool.bank)])
    noise = torch.Generator().manual_seed(SEED + (1 if noisy == "quad" else 0))
    done = torch.zeros(N, dtype=torch.bool)
    events = torch.zeros(N, len(msg.EVENT_NAMES), dtype=torch.bool)
    squared_error = components = 0
    players = (FixedWingTeacher(), QuadTeacher())
    for _ in range(max_steps(env)):
        goals = []
        for side, player in zip(("fixedwing", "quad"), players, strict=True):
            action, _, _ = player.act(observe(views, side))
            latent = action.mode()
            if side == noisy:
                perturbed = latent + sigma * torch.randn(latent.shape, generator=noise)
                error = (bounded(perturbed) - bounded(latent))[~done]
                squared_error += float(error.square().sum())
                components += error.numel()
                latent = perturbed
            goals.append(action.goal(latent))
        views, _, done, info = env.step(*goals, shaping_scale=0.0)
        events |= info["events"]
        if bool(done.all()):
            break
    env.close()
    failures = [msg.EV_FW_GROUND, msg.EV_FW_STRUCTURAL, msg.EV_FW_MODEL_EXIT]
    outcomes = Counter(msg.OUTCOME_NAMES[i] for i in info["outcome"].tolist())
    rms = (squared_error / components) ** 0.5 if components else 0.0
    print(name, enabled, noisy, sigma, rms, dict(outcomes),
          int(events[:, failures].any(-1).sum()),
          dict(zip(msg.EVENT_NAMES, events.sum(0).tolist(), strict=True)), flush=True)

torch.set_num_threads(2)
for name, (fw_sigma, quad_sigma) in SIGMAS.items():
    pool = load_pool(name, "cpu")
    for enabled in (False, True):
        for noisy, sigma in ((None, 0.0), ("fixedwing", fw_sigma), ("quad", quad_sigma)):
            paired_run(name, pool, enabled, noisy, sigma)
PY
```
