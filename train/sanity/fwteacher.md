# Fixed-wing waypoint teacher

Seed 11, 128 paired starts per map, on a Mac CPU with the truth-confirmed
banks and bandwidth-tuned LQR. The parked-quad evaluator marks the other
Track invalid and disables termination on tags. The measurements cover
unopposed waypoint flight.

## Matched results

| Map | Reached before → after | Structural before → after | Model exit before → after | Timeout before → after |
| --- | ---: | ---: | ---: | ---: |
| Blue Mountains | 110 → 109 | 7 → 0 | 8 → 0 | 3 → 19 |
| Flat | 125 → 125 | 2 → 0 | 1 → 0 | 0 → 3 |

Blue Mountains peak sideslip fell from 20.25° to 4.65°. Measured
loads spanned [−3.02, +3.03] g before and [+0.37, +2.01] g after. On the
first pass 18 of the 19 timeouts were 8.86–39.33 m above the marker,
and lane 31 passed 10.95 m below. The reserved turn rate made the
return slower. For example, lane 109 first passed the marker at 7.60 s,
13.93 m high and at 28.41 m/s. At that speed its 0.5 g lateral reserve
requires about 18.2 s for a half turn, with 21.83 s left in the
episode. Its best 3D distance was 13.57 m.
On flat, peak sideslip fell from 21.46° to 2.69° and measured loads
spanned [−1.81, +2.46] g before and [+0.23, +2.03] g after. The two
baseline launch failures timed out. Lane 121 reached, and lane 45
timed out.
[Before](../../runs/fwteacher/before/episodes.jsonl) ·
[After](../../runs/fwteacher/after/episodes.jsonl)

## Baseline diagnosis

The baseline reproduced the supplied counts at commit `096f4e7`. The
fixed-wing structural failures in these runs crossed the **negative** limit
of −1.52 g during the initial push-over. Seven Blue Mountains lanes and
two flat lanes ended at 0.03–0.05 s. The Blue Mountains failures began at
28.43–29.19 m/s near the top trim, with first Goals of −6.07 to −8.36 m/s
vertical speed from level flight. Lane 59 reached −1.66 g while its speed
fell from 28.95 to 28.91 m/s. Lane 101 reached −3.02 g at 28.99 m/s.
The initial pitch-reference step caused the load transient. Holding
only the first Goal's vertical speed at zero, with the same airspeed and
course requests, raised the minimum first-interval load to +0.77–+0.99 g
on those Blue Mountains lanes. Reinstating the baseline descent command
on the second interval reproduced six of the seven terminations.

All eight Blue Mountains model exits followed an overflight vertically
outside the reach sphere. At closest XY passage the fixed-wing was
12.67–36.83 m above its marker. The vertical line-of-sight guidance
saturated at the middle trim's positive excess-power estimate, which
provided too little height change for the available horizontal distance.
The return bearing then moved rapidly as the course correction grew with
distance from the marker. The pilot also feeds the change between adjacent
course Goals forward. In lane 14 the course Goal advanced by roughly
25–28°/s as sideslip built, and the fixed-wing exited at −20.18° beta,
−6.04° alpha, 19.19 m/s and +0.58 g. Its closest 3D approach was 16.87 m.
[Lane 14 replay](../../runs/fwteacher/lane-14.html)

With the waypoint guidance, lane 14 reached at 8.46 s on its first pass.
[Lane 14 replay with the waypoint guidance](../../runs/fwteacher/lane-14-after.html)

Flat lane 121 exited during the initial pitch and course change. Its
rudder reached the 0.516 rad travel limit at 0.2 s. By 0.69 s sideslip
reached 21.46° with airspeed 27.64 m/s, alpha +0.80° and load +1.44 g.
The initial Goals requested −5.55 m/s vertical speed and a 7.73°
course correction. The flat and Blue Mountains model exits all hit
the sideslip axis.

## Guidance

The waypoint branch starts vertical speed changes from the preceding
Goal, including the reset trim. It uses a reserve within the upright
load range to plan how much altitude it needs to stop descending.
Its descent envelope budgets that possible altitude loss against
the remaining kinetic-energy headroom at the upper operational speed.
Positive vertical requests use the deck's climb-power estimate. Speed
Goals use the lane's `V_omin..V_omax` interval.

The lateral guidance budgets acceleration from the reserved load
increment above level flight, using the structural and operational stall
limits at measured speed. Both the requested course error and the change
between successive Goals decline as sideslip uses up the model margin.
The guidance estimates the earliest rejoin time after an overflight from
the reserved turn rate. The terrain fan supplies its course and climb
guidance.
The branch consumes the existing fixed-wing side view and publishes the
same four deterministic action latents through `TeacherAction`. It is
selected by the other Track's validity field, which
`train.sanity.common.UnopposedEnv` clears.

**OPEN.** The existing `TeacherConfig.turn_load_fraction` of 0.5
sets the reference reserve. The relation between course tracking error
and sideslip is a heuristic. The view supplies a climb-power estimate
and no per-deck idle sink polar, so descent planning uses a
zero-net-work estimate over the recovery distance. The existing terrain fan
bearings and ranges are also open decisions.

## Reproduce

```bash
uv sync --extra aero --extra data --extra dev
cat aerodeck/checkpoints/deploy-all.pt.part-* > aerodeck/checkpoints/deploy-all.pt
uv run --no-sync python -m train.sanity.evaluate --device cpu --seed 11 \
  --episodes 128 --record 128 --out runs/fwteacher/repro
uv run --no-sync python -m sim.tools.replay_viewer \
  runs/fwteacher/repro/recorded/blue_mountains/episodes/14-0 \
  --out runs/fwteacher/lane-14-repro.html
```
