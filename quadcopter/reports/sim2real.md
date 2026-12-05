# December 5 Crazyflie flight logs

The default [`mlp2.mlp.pt`](../models/mlp2.mlp.pt) contains the same round 1 tracking weights and observation normalization as the network recorded in both December 5 flights. The apparent mismatch came from attributing the default checkpoint to the December 4 flight. That flight used the round 4 `models/fly/student.npz` policy, while the default checkpoint identifies `external/cfsim/models/track/student.npz` as its source. [Default selection](../fitted.py) · [December 4 metadata](../../external/cfsim/flights/20261204-225220_ui_student/meta.json)

## Checkpoint provenance

| Source | Round | Training rows | `git_free_hash` prefix |
| --- | ---: | ---: | --- |
| December 5 figure-8 flight metadata | 1 | 7,004,028 | `d20cedfa8765` |
| December 5 up/down flight metadata | 1 | 7,004,028 | `d20cedfa8765` |
| Default Torch checkpoint | 1 | 7,004,028 | `d20cedfa8765` |
| December 4 flight metadata | 4 | 14,002,782 | `229c94941b19` |

Recomputing `git_free_hash` from the local cfsim NPZ and from the default Torch checkpoint gave `d20cedfa8765868a9aa80ebddc904e27ba34d600e182eb6a20d5c8eb68d4551c` in both cases. The hash covers the layer weights, biases and observation normalization. The local `models/track/student.npz` was byte-identical to the vendored NPZ. Its file SHA-256 was `edc8f3d24f600d04dbe2a32868deb0b8d5fbfd0ba2bfc2ca08bb227847446e1b`, matching the source SHA-256 in the converted checkpoint. [Hash definition](../../external/cfsim/runtime/mlp.py) · [Converter](../fit/convert_mlp.py)

## Recorded tracking

![Top view of the figure-8 estimate and target, alongside the up/down altitude recording](sim2real_recorded_flights.png)

| Recording window | Ticks | Position RMS | Position median | Position p90 | Position max | Velocity RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Figure-8, entire policy phase | 2,226 | 10.40 cm | 9.80 cm | 15.12 cm | 19.70 cm | 0.206 m/s |
| Figure-8, moving target | 1,929 | 10.76 cm | 10.16 cm | 15.37 cm | 19.70 cm | 0.211 m/s |
| Up/down, policy hover | 500 | 8.27 cm | 5.63 cm | 13.24 cm | 21.73 cm | 0.200 m/s |

Each error is the three-dimensional distance between the onboard estimate and the target from the same tick. RMS is the square root of the mean squared distance. The moving figure-8 window includes policy ticks with a nonzero target velocity. The estimated path spans 3.184 × 1.635 m in x and y against the target's 3.000 × 1.500 m. The up/down policy phase is the five-second hover at a stationary 1.000 m setpoint. Estimated height ranged from 0.961 to 1.051 m in that window, with a peak of 5.1 cm above the setpoint. The full-height trace also shows takeoff and landing.

The recordings establish checkpoint provenance and describe tracking relative to the onboard estimate. Independent trajectory measurements were unavailable. Command parity, simulator fidelity and the relative contribution of the plant and estimator remain unmeasured here.

## Reproduce the plot and numbers

Run from the repo root with the existing `aero` environment. The script reads `meta.json` and `flight.npz` with `git show` from revision `ea04570fc35299f91a3c3776e5d975977246143e` under `real/logs/2026-12-05/`, in `20261205-142859_ui_student` and `20261205-133013_updown_1m_mlp2`.

```sh
uv run --no-sync python quadcopter/tools/summarize_recorded_flights.py
```
