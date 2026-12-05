# Cross-sim closed-loop results (2026-12-04)

Cases: 64 (`compare/out/xsim/cases.json`, seed 20261204), 127 target segments of 4.0 s; air spawn at [0.0, 0.0, 1.0]; success = true distance <= 0.10 m for 1.0 s continuously within the segment, no crash. Harness link for the references and cfsim-nominal: delay 1 step(s) of 10 ms, noise 0.0. Firmware 2026.08.

| policy | sim | mass | success % | success on estimate % | crash % | median time-to-target s | hover RMS m | reached % | max tilt ° (median) | thrust cap % | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| expert | cfsim | cfsim | 30.7 | 92.9 | 0.0 | 1.42 | 0.176 | 64.6 | 25.3 | 3.2 | 0.8 |
| expert | cfsim-nominal | cfsim | 100.0 | 100.0 | 0.0 | 1.30 | 0.028 | 100.0 | 24.0 | 1.6 | 0.4 |
| expert | crazyflow | matched | 100.0 | 100.0 | 0.0 | 1.34 | 0.029 | 100.0 | 24.8 | 2.6 | 4.5 |
| expert | crazyflow | native | 100.0 | 100.0 | 0.0 | 1.35 | 0.029 | 100.0 | 24.9 | 3.1 | 4.5 |
| expert | crazyflow-id | matched | 100.0 | 100.0 | 0.0 | 1.41 | 0.029 | 100.0 | 25.4 | 2.2 | 6.0 |
| expert | crazyflow-id | native | 100.0 | 100.0 | 0.0 | 1.41 | 0.029 | 100.0 | 25.4 | 2.7 | 5.9 |
| expert | gpd-dyn | matched | 100.0 | 100.0 | 0.0 | 1.24 | 0.027 | 100.0 | 23.2 | 0.8 | 15.9 |
| expert | gpd-dyn | native | 100.0 | 100.0 | 0.0 | 1.26 | 0.028 | 100.0 | 23.1 | 0.5 | 16.1 |
| expert | gpd-dmeas | matched | 100.0 | 100.0 | 0.0 | 1.24 | 0.026 | 100.0 | 23.6 | 0.8 | 16.5 |
| expert | gpd-dmeas | native | 100.0 | 100.0 | 0.0 | 1.25 | 0.027 | 100.0 | 23.6 | 0.5 | 16.5 |
| expert | gpd-pyb | matched | 100.0 | 100.0 | 0.0 | 1.24 | 0.026 | 100.0 | 24.8 | 0.8 | 7.5 |
| expert | gpd-pyb | native | 100.0 | 100.0 | 0.0 | 1.26 | 0.028 | 100.0 | 23.2 | 0.5 | 7.3 |

Criterion 5: not evaluated (no student policy in this run).
