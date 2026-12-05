# Real Crazyflie flights, 2026-12-05 (task E1: MLP #2 follows a moving marker)

Raw logs from `external/cfsim` mission control (`ui.server`, one Crazyflie 2.1 + Flow deck v2, radio
`radio://0/80/2M/E7E7E7E701`). Each folder is one takeoff request: `meta.json` (settings, preflight, events,
stats) and `flight.npz` (100 Hz telemetry: `log` columns 0–12 = x y z vx vy vz roll pitch yaw …, estimate in the
takeoff frame; `target`; `action`; with `--log-flow`, `tel0_extra` = motion.squal, motion.shutter,
motion.deltaX, motion.deltaY, range.zrange, pm.state, supervisor.info). Read with `numpy.load`, or use the CSVs
(column list: `../README.md`).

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
| `20261205-132925_updown_1m_mlp2` | MLP #2 | – | refused: still on USB power (pm.state 2) and supervisor locked |
| `20261205-133013_updown_1m_mlp2` | MLP #2 | 1.0 m | `deploy/fly.py` hover at (0, 0, 1) for 5 s, new takeoff (0.9 m in 1.8 s) and 2.5 s landing: hold median 5.6 cm; landed 40 cm back, 14 cm right (ground effect pushed it sideways in the last ~10 cm) |
| `20261205-133940_updown_1m_cutoff` | MLP #2 | 1.0 m | same + motors cut at 8 cm (`--land-cutoff 0.08`): hold median 4.6 cm; landed 40 cm right, 0 cm fwd |
| `20261205-140232_ui_student` | MLP #2 | 1.0 m | circle 0.6 m diameter @ 0.2 m/s: median 4.8 cm, max 11 cm (estimate); by eye the circle was only ~30 cm across |
| `20261205-141023_ui_student` | MLP #2 | 1.0 m | circle 2 m @ 0.3 m/s ×2, fence 6×6 m: median 4.0 cm, max 13 cm; by eye ~1 m radius |
| `20261205-141947_ui_student` | MLP #2 | 1.0 m | circle 2 m @ 0.5 m/s ×2: median 10.6 cm, max 20 cm, lag 0.16 s; **landed early by the safety layer** (radio dropout: telemetry 106 ms old > 100 ms, 7 link_slow warnings) mid-lap. Estimate says landed 109 cm right / 32 back, tape says 70 right / 40 back |
| `20261205-142859_ui_student` | MLP #2 | 1.0 m | figure-8 3 × 1.5 m @ 0.5 m/s ×1: **median 9.8 cm, p90 15 cm, max 20 cm**; worst at the two tight ends (12.5 cm median), 6.3 cm on the straighter parts; tilt ≤ 8° |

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
   **Fixed (now the cfsim default)**: takeoff 0.9 m in 1.8 s, 2.5 s landing, motors cut at 8 cm. Landing offsets
   went from 0.9–1.5 m to ~0.4 m. Side effect: the cutoff locks the supervisor, so the drone must be power-cycled
   (and the server restarted) after every flight.
5. Calibrate's propeller test flags M1–M4 "vibrates too much" on every run; it never blocked a flight.
6. **Speed**: MLP #2 tracks 0.2–0.3 m/s paths at ~4–5 cm and 0.5 m/s paths (its trained maximum) at ~10 cm
   median, worst in tight turns. It chases the marker (current position + velocity); it never sees the path ahead.
7. **Flow-deck scale is still open**: the hand test says ~1.9× long, the one measured landing (0.5 m/s circle)
   ~1.4×, and the circles looked roughly right size by eye. Needs a measured flight before any correction.
8. **Radio**: link_slow warnings on most flights from 14:10; one safety landing from a 106 ms telemetry gap.

## Video

`20261205-150908_ui_student/overlay/preview_real_plus_sim.mp4`: the 15:09 figure-8 (3 × 1.5 m at 0.5 m/s, MLP #2,
radio channel 50) filmed on a phone, with the sim twin drawn over it (`external/cfsim/viz/sim_replay.py`: the sim flies
the same marker with the same timing). Only the video is here so far; that flight's log is not yet in this folder.
