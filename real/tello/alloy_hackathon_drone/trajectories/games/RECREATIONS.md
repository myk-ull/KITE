# Full hit recreations (uncut, room scale: length / 50, time x1)

Each folder recreates one recorded sim game that ends with the quad hitting the fixed-wing: the Tello flies the
fixed-wing's path (`tello.json`), the Crazyflie flies the quad's target stream (`crazyflie_targets.json`, Ethan's runner).
No stage guard (user decision): contact is expected at the hit time. Each folder's README is its run sheet.
Sim replay of all six games: [`sim/replays/hit_recreations.html`](../../../../../sim/replays/hit_recreations.html) (open it in a browser).

Twin check: `crazyflie_targets.json` flown through Ethan's runner in sim mode (`deploy.fly --sim`, round-1 network),
compared with the sim's quad (mean / at the hit) and with the fixed-wing's position at the hit.

| Game | Length (s) | Tello takeoff (m) | Crazyflie takeoff | Crazyflie height | Twin vs sim quad | Twin to fixed-wing at hit |
|---|---:|---|---|---|---|---|
| [hit-seed5-ep42](hit-seed5-ep42/README.md) | 9.29 | (-1.009, +0.472) | (+1.007, -0.663) at 0.78 m | 0.78-1.77 m | 6.7 / 8.6 cm | 7.6 cm |
| [hit-seed5-ep235](hit-seed5-ep235/README.md) | 8.07 | (-0.721, -0.477) | (+1.308, +0.654) at 0.32 m | 0.32-1.69 m | 9.5 / 14.2 cm | 6.4 cm |
| [hit-seed4-ep113](hit-seed4-ep113/README.md) | 3.74 | (+1.055, +0.394) | (-0.841, -0.458) at 0.93 m | 0.93-1.66 m | 7.0 / 8.5 cm | 17.9 cm |
| [hit-seed2-ep82](hit-seed2-ep82/README.md) | 1.95 | (-1.560, -0.327) | (-1.330, -0.985) at 0.86 m | 0.86-1.54 m | 4.0 / 7.8 cm | 14.5 cm |
| [hit-seed3-ep110](hit-seed3-ep110/README.md) | 1.87 | (-0.856, -1.387) | (-0.736, -0.908) at 0.63 m | 0.63-1.52 m | 4.8 / 6.7 cm | 14.2 cm |
| [hit-seed1-ep47](hit-seed1-ep47/README.md) | 1.83 | (+1.410, -0.641) | (+0.983, -0.871) at 0.80 m | 0.80-1.58 m | 3.8 / 8.8 cm | 11.8 cm |
