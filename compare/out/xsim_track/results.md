# Cross-sim moving-marker results (T5, 2026-12-04)

64 cases (16 per moving type, seed 20261205), 12 s, air spawn at [0.0, 0.0, 1.0], harness delay 1 step(s), noise 0.0. Error = mean TRUE 3-D distance to the marker over [2, 12] s, non-crashed cases.

| policy | sim | mass | mean err m | line | circle8 | wander | replay | crashes | wall s |
|---|---|---|---|---|---|---|---|---|---|
| teacher | crazyflow | matched | 0.0151 | 0.0200 | 0.0235 | 0.0074 | 0.0095 | 0 | 4.0 |
| teacher | crazyflow | native | 0.0156 | 0.0205 | 0.0238 | 0.0081 | 0.0101 | 0 | 3.9 |
| teacher | gpd-dyn | matched | 0.0138 | 0.0196 | 0.0215 | 0.0062 | 0.0081 | 0 | 12.0 |
| teacher | gpd-dyn | native | 0.0180 | 0.0232 | 0.0246 | 0.0117 | 0.0126 | 0 | 12.0 |
| teacher | cfsim-nominal | matched | 0.0147 | 0.0197 | 0.0226 | 0.0072 | 0.0092 | 0 | 0.4 |
| mlp2 | crazyflow | matched | 0.0151 | 0.0200 | 0.0235 | 0.0074 | 0.0095 | 0 | 4.0 |
| mlp2 | crazyflow | native | 0.0156 | 0.0204 | 0.0237 | 0.0080 | 0.0101 | 0 | 4.0 |
| mlp2 | gpd-dyn | matched | 0.0137 | 0.0196 | 0.0213 | 0.0061 | 0.0080 | 0 | 13.6 |
| mlp2 | gpd-dyn | native | 0.0180 | 0.0232 | 0.0245 | 0.0116 | 0.0127 | 0 | 13.5 |
| mlp2 | cfsim-nominal | matched | 0.0146 | 0.0196 | 0.0225 | 0.0072 | 0.0092 | 0 | 0.4 |
| mlp2_scratch | crazyflow | matched | 0.0150 | 0.0199 | 0.0234 | 0.0073 | 0.0094 | 0 | 4.1 |
| mlp2_scratch | crazyflow | native | 0.0155 | 0.0204 | 0.0237 | 0.0080 | 0.0099 | 0 | 4.1 |
| mlp2_scratch | gpd-dyn | matched | 0.0138 | 0.0196 | 0.0214 | 0.0061 | 0.0080 | 0 | 13.7 |
| mlp2_scratch | gpd-dyn | native | 0.0180 | 0.0232 | 0.0246 | 0.0116 | 0.0126 | 0 | 13.7 |
| mlp2_scratch | cfsim-nominal | matched | 0.0146 | 0.0196 | 0.0225 | 0.0071 | 0.0090 | 0 | 0.4 |
| mlp1 | crazyflow | matched | 0.1007 | 0.1043 | 0.1421 | 0.0825 | 0.0741 | 0 | 4.2 |
| mlp1 | crazyflow | native | 0.1005 | 0.1040 | 0.1417 | 0.0822 | 0.0742 | 0 | 4.2 |
| mlp1 | gpd-dyn | matched | 0.0926 | 0.0958 | 0.1308 | 0.0756 | 0.0684 | 0 | 14.0 |
| mlp1 | gpd-dyn | native | 0.0934 | 0.0969 | 0.1315 | 0.0767 | 0.0684 | 0 | 14.0 |
| mlp1 | cfsim-nominal | matched | 0.1003 | 0.1037 | 0.1413 | 0.0824 | 0.0739 | 0 | 0.4 |

## T5: mlp2 error <= 1.5 x teacher and crashes <= teacher + 1

| sim | mass | teacher m | MLP #2 m | ratio | threshold m | crashes T/M | result |
|---|---|---|---|---|---|---|---|
| crazyflow | matched | 0.0151 | 0.0151 | 1.00 | 0.0227 | 0/0 | **PASS** |
| crazyflow | native | 0.0156 | 0.0156 | 1.00 | 0.0234 | 0/0 | **PASS** |
| gpd-dyn | matched | 0.0138 | 0.0137 | 0.99 | 0.0207 | 0/0 | **PASS** |
| gpd-dyn | native | 0.0180 | 0.0180 | 1.00 | 0.0270 | 0/0 | **PASS** |

Overall T5: **PASS**
