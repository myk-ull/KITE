# quadcopter

**Owner** Ethan

`QuadModel.reset(mask, start_pos, start_vel, rng)` and `QuadModel.step(target)` return a batched `QuadOut`.
Each step advances one 100 Hz tick. The target is `[x, y, z, vx, vy, vz]` in room metres and m/s. Room axes are
x forward, y left, z up. Each lane's takeoff frame translates those axes to its reset position at heading zero.
The simulator uses `contracts.frames` for the game conversion.

## QuadOut

| Field | Shape | Units and frame | Source and convention |
| --- | --- | --- | --- |
| `truth_pos`, `truth_vel` | `(N, 3)` each | m, m/s in room frame | Plant state or the stub's velocity response |
| `est_pos`, `est_vel` | `(N, 3)` each | m, m/s in room frame | Estimate available after the step, including its modeled delay |
| `status` | `(N,)` | Integer code | Plant status, with `0` for OK. Always `0` for the stub. |
| `truth_rpy` | `(N, 3)` | rad, room axes | Optional plant ZYX Euler angles, with pitch positive nose down |
| `telemetry` | `(N, 13)` | See columns below | Row supplied to MLP #2 on this tick, or the stub's proxy row. Same layout as the runner's `log`. |
| `last_action` | `(N, 4)` | deg, deg, deg/s, u16 units | `[roll, pitch, yaw_rate, thrust]` for this tick. Roll is positive right side down, pitch positive nose down, yaw rate positive clockwise. The runner's `action` record holds the raw MLP output, including fractional thrust before packing. |
| `sample_age` | `(N,)` | s | Age of the paired telemetry at policy use |
| `telemetry_source` | Batch-wide string | | `"fitted"` for MLP #2 and the fitted estimate, `"stub"` for stand-ins |
| `est_rpy` | `(N, 3)` | deg, takeoff axes | Read-only property for `telemetry[:, 6:9]`. Pitch uses the legacy nose-up-positive sign. |
| `gyro` | `(N, 3)` | deg/s, body axes | Read-only property for `telemetry[:, 9:12]`, in body forward, left, up order |
| `vbat` | `(N,)` | V | Read-only property for `telemetry[:, 12]` |

| Telemetry columns | Runner fields | Units and convention |
| --- | --- | --- |
| `0:3` | `stateEstimate.x/y/z` | m in takeoff frame |
| `3:6` | `stateEstimate.vx/vy/vz` | m/s in takeoff frame |
| `6:9` | `stateEstimate.roll/pitch/yaw` | deg. Roll is positive right side down, legacy pitch is `-theta` (nose up positive), and yaw is positive from +x toward +y. |
| `9:12` | `gyro.x/y/z` | deg/s, filtered body rates in forward, left, up order |
| `12` | `pm.vbat` | V, terminal battery voltage |

Telemetry fields default to `None` for existing `QuadOut` callers. Reset seeds selected lanes with a fresh row
and a held hover command. Paused lanes retain their previous telemetry and command.

`FittedQuad` pairs the exact input row to `TorchMLPPolicy.act` with its raw output. The controller applies the
landed ToF datum internally for its absolute-height features. The fitted estimate holds its row for one 100 Hz tick,
so `sample_age` is 0.01 s during normal steps and zero for reset or the perfect-estimate mode. The real runner
reports sample age on its clock relative to the minimum observed downlink transit, with p50 8.3 ms and p95
10.3 ms in the recorded policy phase. [Runner record format](../external/cfsim/deploy/runner.py)
[Flight metadata](../external/cfsim/flights/20261204-225220_ui_student/meta.json)

`StubQuad` applies a first-order velocity response to the TrackingExpert command. Its position estimate integrates
scaled velocity from a horizontal offset drawn at reset. The telemetry row uses the position and velocity supplied
to the velocity law. The stub derives roll and pitch from commanded acceleration, holds yaw at zero, and estimates
body rates from the attitude change. The thrust stand-in uses nominal hover thrust adjusted for vertical acceleration
and tilt. Battery voltage is fixed at 3.8 V (`bat_v_fixed`) and sample age is zero. [Expert defaults](../external/cfsim/runtime/expert.py)
[Crazyflie parameters](../external/cfsim/cfsim/params.py)

Raw Flow-deck flow and quality and raw ToF range are excluded until a fitted model reproduces them faithfully
(plan-policy §2.1).
