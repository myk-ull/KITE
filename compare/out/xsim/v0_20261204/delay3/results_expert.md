# Cross-sim closed-loop results (2026-12-04)

Cases: 64 (`compare/out/xsim/cases.json`, seed 20261204), 127 target segments of 4.0 s; air spawn at [0.0, 0.0, 1.0]; success = true distance <= 0.10 m for 1.0 s continuously within the segment, no crash. Harness link for the references and cfsim-nominal: delay 3 step(s) of 10 ms, noise 0.0. Firmware 2026.08.

| policy | sim | mass | success % | success on estimate % | crash % | median time-to-target s | hover RMS m | reached % | max tilt ° (median) | thrust cap % | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| expert | cfsim-nominal | cfsim | 100.0 | 100.0 | 0.0 | 1.27 | 0.029 | 100.0 | 24.8 | 1.9 | 0.8 |
| expert | crazyflow | matched | 100.0 | 100.0 | 0.0 | 1.32 | 0.029 | 100.0 | 25.3 | 3.1 | 5.0 |
| expert | gpd-dyn | matched | 100.0 | 100.0 | 0.0 | 1.28 | 0.032 | 100.0 | 24.0 | 1.1 | 8.2 |

Criterion 5: not evaluated (no student policy in this run).
