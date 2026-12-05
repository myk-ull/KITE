# Cross-sim closed-loop results (2026-12-04)

Cases: 128 (`compare/out/xsim/fresh128_seed777/cases.json`, seed 777), 255 target segments of 4.0 s; air spawn at [0.0, 0.0, 1.0]; success = true distance <= 0.10 m on every sample of the LAST 1.0 s of the segment (pre-registered rule; 'any 1-s run' rule in brackets), no crash. Success 95 % CI: Clopper-Pearson over segments. Harness link for the references and cfsim-nominal: delay 2 step(s) of 10 ms, noise 1.0. Firmware 2026.08.

| policy | sim | mass | success % (any-run rule) | 95 % CI | success on estimate % | crash % | median time-to-target s | hover RMS m | reached % | max tilt ° (median) | thrust cap % | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| expert | cfsim | cfsim | 35.7 (47.8) | 29.8–41.9 | 98.4 | 0.0 | 1.38 | 0.142 | 76.5 | 25.0 | 2.3 | 1.0 |
| expert | cfsim-nominal | cfsim | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.30 | 0.028 | 100.0 | 24.9 | 1.6 | 0.6 |
| expert | crazyflow | matched | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.32 | 0.028 | 100.0 | 25.3 | 2.4 | 6.0 |
| expert | crazyflow | native | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.32 | 0.028 | 100.0 | 25.3 | 3.0 | 6.0 |
| expert | gpd-dyn | matched | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.24 | 0.028 | 100.0 | 23.8 | 0.9 | 24.2 |
| expert | gpd-dyn | native | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.24 | 0.029 | 100.0 | 23.8 | 0.5 | 24.2 |
| student | cfsim | cfsim | 35.3 (47.5) | 29.4–41.5 | 98.4 | 0.0 | 1.38 | 0.142 | 76.5 | 25.1 | 2.0 | 0.8 |
| student | cfsim-nominal | cfsim | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.30 | 0.028 | 100.0 | 24.8 | 1.4 | 0.8 |
| student | crazyflow | matched | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.32 | 0.028 | 100.0 | 25.2 | 2.2 | 6.8 |
| student | crazyflow | native | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.32 | 0.028 | 100.0 | 25.2 | 2.7 | 6.8 |
| student | gpd-dyn | matched | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.24 | 0.028 | 100.0 | 23.8 | 0.8 | 25.1 |
| student | gpd-dyn | native | 100.0 (100.0) | 98.6–100.0 | 100.0 | 0.0 | 1.25 | 0.029 | 100.0 | 23.7 | 0.5 | 25.0 |

## Criterion 5 (pre-registered): student success >= that sim's expert success - 10 pp

| sim | mass | expert % | student % | threshold % | result |
|---|---|---|---|---|---|
| crazyflow | matched | 100.0 | 100.0 | 90.0 | **PASS** |
| crazyflow | native | 100.0 | 100.0 | 90.0 | **PASS** |
| gpd-dyn | matched | 100.0 | 100.0 | 90.0 | **PASS** |
| gpd-dyn | native | 100.0 | 100.0 | 90.0 | **PASS** |

Overall criterion 5 (all rows must pass): **PASS**
