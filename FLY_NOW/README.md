# FLY NOW: sim game seed 5 / episode 235 (an 8.1 s chase ending in a hit)

Everything to fly this game is in `hit-seed5-ep235/`. Full run sheet: [`hit-seed5-ep235/README.md`](hit-seed5-ep235/README.md).
Sim replay: `sim/replays/hit_recreations.html` (pick "Flat · hit-seed5-ep235"). Source and its siblings:
`real/tello/alloy_hackathon_drone/trajectories/games/`.

## Crazyflie (Ethan): `hit-seed5-ep235/crazyflie_targets.json`
Takeoff mark (+1.308, +0.654) m from the floor centre; starts at **0.32 m** (the bottom of
MLP #2's trained range: watch the takeoff), climbs to 1.69 m, target speed up to 0.50 m/s.
Dry run first, then drop `--dry-run`:

```bash
python -m deploy.fly --uris <URI> --policy models/track/student.npz --targets crazyflie_targets.json --room -3 3 -3 3 3 --margin 0.5 --takeoff-xy 1.308 0.654 --takeoff-height 0.322 --flight-time 13 --name hit-seed5-ep235 --dry-run
```

Timeline after takeoff: hold the start point 3 s, then the 8.07 s game, then hold and land. Checked in your runner's
sim mode with the round-1 network: tracks the sim quad within 9.5 cm on average and reaches the
fixed-wing's position within 6.4 cm at the hit.

## Tello: `hit-seed5-ep235/tello.json`
Takeoff mark (-0.721, -0.477) m; flies 1.64-1.65 m at about 0.34 m/s. From
`real/tello/alloy_hackathon_drone/` after `room.json` has the measured values:
`python player.py --trajectory ../../../FLY_NOW/hit-seed5-ep235/tello.json --method B --dry-run`

## Safety
No stage guard: the drones are expected to touch at about 8.1 s. Prop guards, a person on each kill switch,
everyone outside the flight volume.
