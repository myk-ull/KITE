# Flight card: MLP #2 on the real Crazyflie (today, Sat 5 Dec)

For Ethan, flying now. Purpose: logs that (1) measure the Flow-deck scale error (E0), (2) give the QuadModel fit its
real-drone validation set (E1 → E2, `docs/plan-quad.md`), and (3) go to Alloy (E4) unchanged. MLP #2 =
`models/track/student.npz` (`git_free_hash d20cedfa…`), unchanged. One drone. Neutral names only.

**Priority order.** Fly the P1 rows first, in order. If packs or time run out, stop after any whole block: every
block is useful on its own. P2 repeats P1 at the second height. P3 needs a small runner addition (request R1 below).

## 0. Setup (once, ~10 min)
- **Floor.** Takeoff cross at the room centre, drone facing +x. Tape crosses every 0.5 m along ±x and ±y out to the
  fence, and one 1.00 m tape bar on the floor inside the camera view (scale check for the video).
- **Truth camera (required).** A phone looking straight down from as high as possible (ceiling hook, ladder or boom),
  centred over the takeoff cross, 60 fps, the whole flying area in frame. Write down the lens height above the floor
  (cm). Start recording before takeoff, stop after the props stop. One video per flight. The props spinning up is
  the sync point (the log has the `hl_takeoff` event time).
- **Start the UI with Flow logging and a block name** (restart the server per block, so the folder names say what
  was flown):
  ```bash
  .venv/bin/python ui/server.py --uris radio://0/80/2M/E7E7E7E701 --room XMIN XMAX YMIN YMAX H --margin 0.5 --takeoff-xy 0 0 --policy models/track/student.npz --log-flow --name mlp2_A_h0.5
  ```
  `--log-flow` is required: it adds `motion.squal/shutter/deltaX/deltaY` and `range.zrange` to every `flight.npz`.
- **Fence safety while the scale error is unfixed.** The fence acts on the drone's *estimate*. Yesterday's three
  forward flights landed 1.24×, 1.57× (both at 1.1 m) and 2.25× (at 0.5 m) as far as the estimate said (landing
  spot ÷ final estimate, `flights/20261204-2234…2252`), so call the scale **k** and expect it to depend on height.
  The true excursion is k × the commanded one. Until block A shows k within ±10 % of 1, keep `--room` = the real
  room and raise `--margin` so the fence, scaled by k, stays 0.3 m off the real walls:
  margin ≥ W/2 − (W/2 − 0.3)/k (W = room width). Example, 3 m room: k = 1.6 → margin 0.75; k = 2.2 → margin 0.95.
  The UI then refuses targets outside the smaller box (fence − 0.3 m), so shrink the sizes below to fit.
- Full pack per block; write the pack id on the sheet.

## 1. What to fly
Sizes are **commanded** (estimate frame). True travel ≈ k × commanded. Heights: the game uses 0.3–1.0 m (P2), so
**h = 0.5 m** (P1) and **h = 0.9 m** (P2). Speeds up to MLP #2's trained 0.5 m/s; every preset below is inside the
UI's 1.5 m/s² marker-acceleration check. Each flight: takeoff, ≥ 4 s hover at (0, 0, h), the row, ≥ 4 s hover at the
end point, land. Keep each policy phase ≤ ~60 s (estimate drift grows with time; the UI warns at 60 s).

| Block | Pri | Flight (one takeoff → land) | UI actions | Repeats |
|---|---|---|---|---|
| **A scale** (E0) | P1 | point holds at h | Go (0.5, 0, h) hold 6 s → Go (0, 0, h) hold 6 s → Go (0, 0.5, h) hold 6 s → Go (0, 0, h) hold 4 s → land | 2 at 0.5 m, 2 at 0.9 m |
| **B steps** | P1 | x, y and z steps | Go (0.4, 0, h) hold 4 → Go (−0.4, 0, h) hold 4 → Go (0, 0.4, h) hold 4 → Go (0, −0.4, h) hold 4 → Go (0, 0, h) → Go (0, 0, h+0.3) hold 4 → Go (0, 0, h) hold 4 | 3 |
| **C1 ramps x** | P1 | line along x through (0, 0, h), size 0.8 | line speed 0.2 ×1 → hold 4 → line 0.35 ×2 → hold 4 → line 0.5 ×2 → hold 4 | 3 |
| **C2 ramps y** | P1 | same along y | as C1 with axis y | 2 |
| **C3 ramps z** | P1 | line along z, centre (0, 0, 0.65), size 0.5 (0.4–0.9 m) | line 0.15 ×1 → hold 4 → line 0.3 ×2 → hold 4 | 2 |
| **D1 turns** | P1 | circle, centre (0, 0, h), size 0.8 | circle 0.25 ×2 → hold 4 → circle 0.4 ×2 → hold 4 → circle 0.5 ×2 → hold 4 | 3 |
| **D2 figure-8** | P1 | figure8, centre (0, 0, h), size 1.2 | figure8 0.35 ×2 → hold 4 | 2 |
| **E stops** | P1 | braking from speed | circle 0.5 ×3 and press **Stop path** mid-lap, hold 4 s; start it again, Stop on the other side, hold 4 s; then 4 drag-live flicks (drag ~0.6 m fast and release) in +x, −x, +y, −y, hold 4 s after each | 2 |
| **G drift** | P2 | long hover | hold (0, 0, h) 60 s, land | 1 at 0.5 m, 1 at 0.9 m |
| **B–E at 0.9 m** | P2 | rows B, C1, D1, E at h = 0.9 m | as above | 2 each |
| **F game Goals** | P3 | 10 Hz Goal files from the game sim | needs R1 | 2 per file |

Line = there-and-back along the axis with a cosine speed profile (peak = the speed), so it covers accelerating,
cruising and turning round. Room check: with yesterday's settings (`--room -1.5 1.5 -1.5 1.5 2.0 --margin 0.5`)
the UI's target box is ±0.7 m and z ≤ 1.2 m; at k = 1 every row fits it (the widest, the figure-8, spans ±0.6 m). With
a larger margin (above) the box shrinks: scale the sizes down to fit and write the sizes flown on the sheet.

**If block A shows k ≠ 1:** keep flying B–E anyway, with sizes divided by k. Logs with the scale error are valid
model data (the QuadModel carries k as a parameter). After any E0 fix (floor texture, lighting, deck setting), give
it a new config id and fly A again first.

## 2. What must be recorded, per flight
- `flight.npz` + `meta.json` from the runner (already: estimate, gyro, vbat, target, target_vel, sent commands,
  phases, ages, events) with the Flow columns from `--log-flow`.
- The overhead video (truth), named after the flight folder.
- **Landing spot** by tape from the takeoff cross, x forward and y left, in cm (as in the drift tests).
- A sheet line: flight folder, card row (e.g. `C1`), repeat number, height, pack id, E0 config id, camera height,
  anything odd (wobble, flow loss, near wall).

After landing, store the sheet line in the flight's `meta.json` with the runner's own helper (no code change):
```bash
.venv/bin/python -c "from deploy.runner import update_metadata as u; u('flights/<folder>', card={'row': 'C1', 'repeat': 2, 'h': 0.5, 'pack': 'P3', 'e0_config': 'cfg0', 'camera': {'file': '<folder>.mp4', 'height_m': 2.6}, 'landing': {'x_m': 0.0, 'y_m': 0.0}, 'notes': ''})"
```

## 3. Naming and export (the same files validate the model and go to Alloy)
- Folder: `flights/<YYYYmmdd-HHMMSS>_mlp2_<block>_h<h>` (from `--name mlp2_<block>_h<h>`), with `card` in
  `meta.json`. Repeats 1–2 of a row are the fit side, the last repeat is held out for the sim-vs-real report.
- Commit `flight.npz` + `meta.json` to cfsim `main` as you did yesterday (small files) and push; airleague picks them
  up with `git subtree pull --prefix=external/cfsim https://github.com/ethzo/cfsim main --squash`.
- Videos are too large for git: copy them to aether `~/airleague-data/flight-video/<folder>.mp4`. The true track
  extracted from each video (`truth.csv`: t, x, y in the takeoff frame) is small and goes into the flight folder.
- Alloy (E4): each flight folder → one Parquet run in the shared log schema; the cfsim twin of the same row is
  uploaded as `<folder>_simtwin`, so Alloy shows real and sim side by side.

## 4. Requests to Ethan (small additions, your call; nothing here edits your code)
| # | Request | Why |
|---|---|---|
| R1 | `deploy.fly --targets goals.json` also accepts rows `[t, x, y, z, vx, vy, vz]` (velocity target, the (N, 6) path MLP #2 already takes), held between rows with `pos += vel·dt` like the game's 100 Hz extrapolation | the **same Goal file** then flies on hardware and in `--sim`: an exact matched pair for validation, and block F (game-like Goal streams, ramps with constant velocity) becomes possible |
| R2 | `--log-flow` on by default for hardware | every flight then carries the Flow-deck readings the scale fix needs |
| R3 | a "label" text field in the UI saved into `meta.json` (or the calib-style prompt after landing) | replaces the `update_metadata` one-liner |
| R4 | a beep at handover and at each path start (the calib `cue_fn` exists) | a second sync point for the video |
