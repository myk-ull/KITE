# contracts

**Owner** Michael

`contracts.api` exposes the `0.1-draft` peer interfaces for owner review. Contracts depend on PyTorch and the
standard library.

| Tensor | Last dimension |
| --- | --- |
| `Track` | `[x, y, z, vx, vy, vz, valid, age_s]` |
| `Goal` | `[x, y, z, vx, vy, vz]` |
| `Outcome` | `[winner, reason, t_end, min_sep]` |

`messages` defines the index constants and code names. Positions and velocities use game ENU. The room frame has
the same orientation relative to its floor centre, with a length scale of 50 game metres per room metre and
unchanged time. `frames` handles positions, velocities, and packed Goals.

`goal_guard(goal, estimate_pos, dt, room)` takes game units, speed-limits the requested velocity, and integrates
it from the quad estimate for one brain interval. `extrapolate(goal, dt, room)` advances that target between
brain updates and reapplies the room bounds when passed a `RoomConfig`. `log_schema` defines the Parquet columns.
