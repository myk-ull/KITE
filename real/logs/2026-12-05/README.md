# Real Crazyflie flights, 2026-12-05 (task E1: MLP #2 follows a moving marker)

Raw logs from `external/cfsim` mission control (`ui.server`, one Crazyflie 2.1 + Flow deck v2, radio
`radio://0/80/2M/E7E7E7E701`). Each folder is one takeoff request: `meta.json` (settings, preflight, events,
stats) and `flight.npz` (100 Hz telemetry: `log` columns 0–12 = x y z vx vy vz roll pitch yaw …, estimate in the
takeoff frame; `target`; `action`; with `--log-flow`, `tel0_extra` = motion.squal, motion.shutter,
motion.deltaX, motion.deltaY, range.zrange, pm.state, supervisor.info). Read with `numpy.load`.

All tracking numbers below are **by the drone's own estimate**; there is no ground truth (no mocap). The
landing offsets were measured by hand from the takeoff mark.

| Folder | Policy | Height | What happened |
|---|---|---|---|
| `20261205-113430_ui_student` | MLP #2 | 0.4 m | line 1 m @ 0.3 m/s; estimate froze while the drone moved, ran away, tipped over |
| `20261205-114307_ui_expert-track`, `-114431_` | expert | – | refused: supervisor locked after the crash |
| `20261205-114658_ui_expert-track` | expert | 0.5 m | same runaway within 2 s; e-stopped |
| `20261205-115809_ui_expert-track` | expert | – | refused: supervisor locked (rebooted after) |
| `20261205-120100_ui_expert-track` | expert | 0.5 m | line 0.6 m @ 0.2 m/s ×2: median 5.3 cm, max 16 cm |
| `20261205-120456_ui_student` | MLP #2 | 0.5 m | same path: median 9.7 cm, max 59 cm (swings after estimate jumps); landed ~95 cm right of where it believed |
| `20261205-123013_ui_expert-track` | expert | – | refused: battery too low |
| `20261205-125827_ui_expert-track` | expert | 1.0 m | same path: median 5.6 cm, max 12.7 cm; drifted ~90 cm (62 fwd, 56 right) unseen during the slow landing |
| `20261205-130804_ui_student` | MLP #2 | 1.0 m | same path: **median 5.4 cm, max 15 cm** (level with the expert); ~1.5 m unseen drift (120 fwd, 87 right), ~90 % during takeoff |

`handtests/`: no-motor Flow-deck checks (`tools.flow_handtest`, drone carried by hand: hold, 30 cm forward,
30 cm left). `flow_handtest.json` at ~0.35 m; `_1m_a`, `_1m_b` (turned 45°) and `_1m_tape` (moved along a tape
measure) at ~0.7–1.0 m. In `_1m_tape` the moves were done one prompt early: read the estimate, not the labels.

## Findings

1. **Floor**: herringbone tiles (plain tile + long straight grout lines). Below ~0.6 m the Flow deck intermittently
   reports no motion along one direction, so the estimate stops following the drone (all runaways above).
   Surface quality stays high (~120), so it does not warn. Nothing may be laid on this floor.
2. **At ~1 m** both directions register, but distances read **~1.9× long** (tape hand test; not yet confirmed in
   flight). The drone therefore flies shorter than commanded.
3. **MLP #2 is fine** at 1 m (median 5.4 cm on a 0.2 m/s moving marker, as good as the expert). The 0.5 m
   swings were the estimate, not the network; no retraining planned.
4. **Takeoff and landing** are the weak spots: the default HL takeoff spends ~2.5 s below 0.6 m (0.4 m in 2 s,
   then hover) and the landing descends at 0.25 m/s; that is where the unseen 0.9–1.5 m drifts happened.
   Next: `--takeoff-height 0.9 --takeoff-duration 1.8` and a faster landing.
5. Calibrate's propeller test flags M1–M4 "vibrates too much" on every run; it never blocked a flight.
