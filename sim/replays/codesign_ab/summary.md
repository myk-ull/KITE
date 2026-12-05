# Co-design replay comparison

Run `runs/codesign-mps-tailless` · published generation 7 · device `cpu`
· seed 3 · 8 paired starts per map.

Baseline best `7d2c3438e30e3653` and all-time evolved best `00faf4a493e86643` use the supplied frozen league brains
and the co-design surrogate decks. The one-based start labels use the run's lane IDs beginning at zero.
Paired games share spawn positions and marker position. Each airframe uses its own launch trim.
Closest approach is the minimum 3D center-to-center distance at the recorded physics ticks
from launch through termination. A dash indicates no reach event.

[Open the replay viewer](index.html)

| Map | Start | Baseline outcome | Reach (s) | Closest (m) | Evolved outcome | Reach (s) | Closest (m) |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| blue_mountains | 1 | timeout | — | 11.07 | timeout | — | 11.42 |
| blue_mountains | 2 | timeout | — | 48.62 | timeout | — | 47.82 |
| blue_mountains | 3 | reached | 10.56 | 8.66 | reached | 10.55 | 8.74 |
| blue_mountains | 4 | reached | 5.89 | 15.36 | reached | 5.92 | 14.99 |
| blue_mountains | 5 | reached | 13.69 | 7.64 | reached | 13.49 | 8.12 |
| blue_mountains | 6 | reached | 11.79 | 65.45 | reached | 11.62 | 66.84 |
| blue_mountains | 7 | reached | 10.17 | 28.52 | reached | 10.05 | 29.64 |
| blue_mountains | 8 | reached | 7.84 | 70.29 | reached | 7.82 | 70.77 |
| flat | 1 | reached | 8.70 | 11.12 | reached | 8.75 | 11.06 |
| flat | 2 | reached | 8.05 | 41.11 | reached | 8.08 | 40.37 |
| flat | 3 | reached | 10.45 | 8.44 | reached | 10.50 | 8.61 |
| flat | 4 | timeout | — | 18.52 | timeout | — | 18.11 |
| flat | 5 | reached | 12.34 | 10.00 | reached | 12.36 | 9.68 |
| flat | 6 | reached | 12.15 | 54.56 | reached | 12.07 | 55.69 |
| flat | 7 | reached | 10.06 | 29.18 | reached | 10.01 | 29.81 |
| flat | 8 | reached | 8.60 | 61.50 | reached | 8.66 | 61.06 |
