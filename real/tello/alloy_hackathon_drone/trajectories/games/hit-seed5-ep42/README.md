# Recreate sim game seed 5 / episode 42: a 9.3 s chase that ends in a hit

One recorded airleague sim game (stage scenario, flat map, teacher vs teacher), uncut, at room scale:
**length / 50, time x1**. The Tello flies the fixed-wing's path; the Crazyflie flies the quad's path. In the sim the
quad hits the fixed-wing at **t = 9.29 s** (sphere centres 0.109 m apart in room units).

| File | For | What |
|---|---|---|
| `crazyflie_targets.json` | Ethan's runner (`deploy.fly --targets`) | `[[t, [x, y, z]], ...]`, 100 Hz, Crazyflie takeoff frame (x, y from its takeoff mark, z above the floor) |
| `tello.json` | Tello player (`player.py --trajectory`) | fixed-wing path, 10 Hz, game frame (the player divides by 50) |
| `../../../../../../sim/replays/hit_recreations.html` | everyone | the sim replay of this game (pick it in the episode list) |
| `game.json` | everyone | marks, heights, speeds, timing, provenance |

## Safety (user decision, 2026-12-05)
No stage guard on this run: the drones are expected to touch at about 9.3 s into the game. Prop guards on both drones,
one person on each kill switch (Crazyflie: runner keyboard kill / Ctrl-C; Tello: `e` in the player, which cuts the
motors and drops it), everyone outside the flight volume and away from where either drone could fall.

## Floor layout (room frame: origin at the floor centre, the same x and y axes for both drones)
| Mark | x (m) | y (m) | Height in flight |
|---|---:|---:|---|
| Tello takeoff (under the fixed-wing start) | -1.009 | +0.472 | climbs to 1.65, flies 1.65-1.75 m at 0.29-0.34 m/s |
| Crazyflie takeoff (under the quad start) | +1.007 | -0.663 | starts at 0.78 m, climbs to 1.77 m, target speed up to 0.50 m/s |

Tape both marks and the +x / +y directions on the floor. Ethan's runner and the Tello's `room.json` must use this same
origin and axes.

## Crazyflie (Ethan's machine, cfsim checkout)
Copy `crazyflie_targets.json` over. Same network and room settings as Ethan's 2026-12-05 flights (round-1 network,
`models/track/student.npz`; 6 x 6 x 3 m room, 0.5 m margins). Dry run first (no motors), then fly:

```bash
python -m deploy.fly --uris <URI> --policy models/track/student.npz --targets crazyflie_targets.json --room -3 3 -3 3 3 --margin 0.5 --takeoff-xy 1.007 -0.663 --takeoff-height 0.78 --flight-time 14 --name hit-seed5-ep42 --dry-run
```

Drop `--dry-run` to fly. Timeline after the high-level takeoff to 0.78 m: the policy phase holds the start point for
**3 s**, then the game runs for 9.29 s, then it holds the final point until 14 s and lands.

The targets run **0.45 s ahead** of the game clock. Flying this file through the runner's own sim mode
(`deploy.fly --sim`, same network and settings) showed the Crazyflie trails the sim's quad by about 0.45 s; with the
lead, the twin follows the sim quad within 6.7 cm on average (8.6 cm at the hit) and arrives 7.6 cm from the
fixed-wing's position at 9.29 s. Without the lead it was 14 cm on average and 24 cm short at the hit.

## Tello (teammate's player, `real/tello/alloy_hackathon_drone/`)
Fill `room.json` from checks C1-C5 first (the player will not fly with OPEN values), with
`"takeoff_mark_m": [-1.009, 0.472]` and `"crazyflie_mark_m": [1.007, -0.663]`. Then:

```bash
python player.py --trajectory trajectories/games/hit-seed5-ep42/tello.json --method B --dry-run
```

and add `--fly` (no `--dry-run`) to fly. The path passes the player's own checks with methods A and B.

## Starting together
The game clock starts 3 s after the Crazyflie's policy phase begins. The Tello must start its path at that same moment.
Neither program waits for a shared start time yet, so: fly each drone alone once and time it (Crazyflie: command to
game start; Tello: command to the moment it starts moving along the path), then start the slower one earlier by the
difference on a spoken countdown. To change the Crazyflie's hold, re-export from the committed recording (repo root, airleague venv):

```bash
.venv/bin/python -m sim.tools.export_recreation real/tello/alloy_hackathon_drone/trajectories/games/hit-seed5-ep42/recording --out real/tello/alloy_hackathon_drone/trajectories/games/hit-seed5-ep42 --hold 3 --crazyflie-lead 0.45
```
