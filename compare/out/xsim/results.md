# Cross-sim closed-loop results (2026-12-04)

Cases: 64 (`compare/out/xsim/cases.json`, seed 20261204), 127 target segments of 4.0 s; air spawn at [0.0, 0.0, 1.0]; success = true distance <= 0.10 m on every sample of the LAST 1.0 s of the segment (pre-registered rule; 'any 1-s run' rule in brackets), no crash. Success 95 % CI: Clopper-Pearson over segments. Harness link for the references and cfsim-nominal: delay 1 step(s) of 10 ms, noise 0.0. Firmware 2026.08.

| policy | sim | mass | success % (any-run rule) | 95 % CI | success on estimate % | crash % | median time-to-target s | hover RMS m | reached % | max tilt ° (median) | thrust cap % | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| expert | cfsim | cfsim | 36.2 (51.2) | 27.9–45.2 | 98.4 | 0.0 | 1.35 | 0.138 | 74.0 | 24.8 | 2.5 | 1.9 |
| expert | cfsim-nominal | cfsim | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.30 | 0.028 | 100.0 | 24.0 | 1.6 | 1.0 |
| expert | crazyflow | matched | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.34 | 0.029 | 100.0 | 24.8 | 2.6 | 10.5 |
| expert | crazyflow | native | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.35 | 0.029 | 100.0 | 24.9 | 3.1 | 10.4 |
| expert | gpd-dyn | matched | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.24 | 0.027 | 100.0 | 23.2 | 0.8 | 22.4 |
| expert | gpd-dyn | native | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.26 | 0.028 | 100.0 | 23.1 | 0.5 | 22.5 |
| expert | gpd-dmeas | matched | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.24 | 0.026 | 100.0 | 23.6 | 0.8 | 19.8 |
| expert | gpd-dmeas | native | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.25 | 0.027 | 100.0 | 23.6 | 0.5 | 19.7 |
| student | cfsim | cfsim | 37.0 (50.4) | 28.6–46.0 | 98.4 | 0.0 | 1.34 | 0.138 | 74.0 | 24.6 | 2.2 | 1.2 |
| student | cfsim-nominal | cfsim | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.30 | 0.028 | 100.0 | 24.0 | 1.4 | 1.1 |
| student | crazyflow | matched | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.34 | 0.029 | 100.0 | 24.7 | 2.3 | 9.4 |
| student | crazyflow | native | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.34 | 0.029 | 100.0 | 24.7 | 2.8 | 9.3 |
| student | gpd-dyn | matched | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.25 | 0.027 | 100.0 | 23.0 | 0.7 | 23.3 |
| student | gpd-dyn | native | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.27 | 0.028 | 100.0 | 23.0 | 0.4 | 23.3 |
| student | gpd-dmeas | matched | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.25 | 0.026 | 100.0 | 23.5 | 0.7 | 22.7 |
| student | gpd-dmeas | native | 100.0 (100.0) | 97.1–100.0 | 100.0 | 0.0 | 1.25 | 0.027 | 100.0 | 23.5 | 0.4 | 22.7 |

## Criterion 5 (pre-registered): student success >= that sim's expert success - 10 pp

| sim | mass | expert % | student % | threshold % | result |
|---|---|---|---|---|---|
| crazyflow | matched | 100.0 | 100.0 | 90.0 | **PASS** |
| crazyflow | native | 100.0 | 100.0 | 90.0 | **PASS** |
| gpd-dyn | matched | 100.0 | 100.0 | 90.0 | **PASS** |
| gpd-dyn | native | 100.0 | 100.0 | 90.0 | **PASS** |

Overall criterion 5 (all rows must pass): **PASS**
