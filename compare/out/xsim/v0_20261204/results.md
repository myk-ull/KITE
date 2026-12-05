# Cross-sim closed-loop results (2026-12-04)

Cases: 64 (`compare/out/xsim/cases.json`, seed 20261204), 127 target segments of 4.0 s; air spawn at [0.0, 0.0, 1.0]; success = true distance <= 0.10 m for 1.0 s continuously within the segment, no crash. Harness link for the references and cfsim-nominal: delay 1 step(s) of 10 ms, noise 0.0. Firmware 2026.08.

| policy | sim | mass | success % | success on estimate % | crash % | median time-to-target s | hover RMS m | reached % | max tilt ° (median) | thrust cap % | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| expert | cfsim | cfsim | 30.7 | 92.9 | 0.0 | 1.42 | 0.176 | 64.6 | 25.3 | 3.2 | 1.0 |
| expert | cfsim-nominal | cfsim | 100.0 | 100.0 | 0.0 | 1.30 | 0.028 | 100.0 | 24.0 | 1.6 | 0.5 |
| expert | crazyflow | matched | 100.0 | 100.0 | 0.0 | 1.34 | 0.029 | 100.0 | 24.8 | 2.6 | 6.8 |
| expert | crazyflow | native | 100.0 | 100.0 | 0.0 | 1.35 | 0.029 | 100.0 | 24.9 | 3.1 | 6.8 |
| expert | gpd-dyn | matched | 100.0 | 100.0 | 0.0 | 1.24 | 0.027 | 100.0 | 23.2 | 0.8 | 13.5 |
| expert | gpd-dyn | native | 100.0 | 100.0 | 0.0 | 1.26 | 0.028 | 100.0 | 23.1 | 0.5 | 13.5 |
| expert | gpd-dmeas | matched | 100.0 | 100.0 | 0.0 | 1.24 | 0.026 | 100.0 | 23.6 | 0.8 | 13.3 |
| expert | gpd-dmeas | native | 100.0 | 100.0 | 0.0 | 1.25 | 0.027 | 100.0 | 23.6 | 0.5 | 13.2 |
| student | cfsim | cfsim | 26.0 | 87.4 | 0.0 | 1.42 | 0.178 | 66.1 | 25.3 | 1.0 | 0.5 |
| student | cfsim-nominal | cfsim | 100.0 | 100.0 | 0.0 | 1.30 | 0.020 | 100.0 | 23.9 | 0.5 | 0.6 |
| student | crazyflow | matched | 100.0 | 100.0 | 0.0 | 1.35 | 0.020 | 100.0 | 24.6 | 0.8 | 6.8 |
| student | crazyflow | native | 100.0 | 100.0 | 0.0 | 1.34 | 0.016 | 100.0 | 24.5 | 1.0 | 6.7 |
| student | gpd-dyn | matched | 100.0 | 100.0 | 0.0 | 1.25 | 0.021 | 100.0 | 22.8 | 0.2 | 18.2 |
| student | gpd-dyn | native | 100.0 | 100.0 | 0.0 | 1.34 | 0.041 | 100.0 | 22.7 | 0.1 | 18.2 |
| student | gpd-dmeas | matched | 100.0 | 100.0 | 0.0 | 1.24 | 0.021 | 100.0 | 23.3 | 0.2 | 18.1 |
| student | gpd-dmeas | native | 100.0 | 100.0 | 0.0 | 1.32 | 0.040 | 100.0 | 23.1 | 0.1 | 18.1 |

## Criterion 5 (pre-registered): student success >= that sim's expert success - 10 pp

| sim | mass | expert % | student % | threshold % | result |
|---|---|---|---|---|---|
| crazyflow | matched | 100.0 | 100.0 | 90.0 | **PASS** |
| crazyflow | native | 100.0 | 100.0 | 90.0 | **PASS** |
| gpd-dyn | matched | 100.0 | 100.0 | 90.0 | **PASS** |
| gpd-dyn | native | 100.0 | 100.0 | 90.0 | **PASS** |

Overall criterion 5 (all rows must pass): **PASS**
