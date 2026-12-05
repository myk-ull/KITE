# Tello trajectory export

Exported 202 of 263 episodes with a 0 game m height offset. Room setup `real/tello/alloy_hackathon_drone/room.json`.

`Pass` means all file checks were available and passed. `Provisional` means the player returned no file failures with the available room measurements. Flight configuration is listed separately.

| Method | Pass | Provisional | Fail |
| --- | ---: | ---: | ---: |
| A | 0 | 156 | 46 |
| B | 0 | 156 | 46 |

## OPEN room setup

- takeoff_mark_m is OPEN (room setup 6.7, metres from the room origin).
- ceiling_m, ceiling_clearance_m, and clearance_reason are OPEN (room setup 6.8 and check 10.6c).
- low_battery_pct and low_battery_reason are OPEN (set them from check C2).
- stale_link_s is OPEN (set it from the state rate in check C1, in seconds).
- lead_in_s is OPEN (set it after you see how long the Tello takes to reach the path speed).
- rc_m_per_s_per_stick is OPEN (set it from check C3, metres per second for one stick unit).
- axis is OPEN (set it from check C4).
- command_lag_s is OPEN. The plan source uses a shift of 0 until check C5 or C8.
- vgx/vgy/vgz units are OPEN. plan_error stays empty until check C3 fills them.
- plan_error_limit_m is OPEN. ok is not cleared by plan_error until you set a limit.
- crazyflie_mark_m is OPEN. Tell Ethan when you measure it (room setup 6.7).

## Paths

Sorted by method passes, then provisional passes, then interest. Interest favours more distinct recorded tag, reach, or evasion event types, a closer simulated quad pass, and more 3D flight-direction change. `?` means the recording has no evasion label. Turn angle measures motion only.

| # | Path | Outcome | Duration (s) | Max speed (room m/s) | Height (room m) | In-window events | Closest (game m at window s) | Turn (°) | A | B |
| ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| 1 | [blue_mountains/5-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/5-0.json) | tagged | 0.42 | 0.449 | 1.315–1.330 | tagged, evasion ? | 4.12 at 0.42 | 2.6 | provisional | provisional |
| 2 | [flat/0-0](paths/runs/check-v4/flat/recorded/flat/episodes/0-0.json) | tagged | 1.45 | 0.366 | 1.833–1.840 | tagged, evasion ? | 4.20 at 1.45 | 1.3 | provisional | provisional |
| 3 | [blue_mountains/88-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/88-0.json) | tagged | 0.08 | 0.434 | 1.820–1.823 | tagged, evasion ? | 4.28 at 0.08 | 3.3 | provisional | provisional |
| 4 | [flat/88-0](paths/runs/check-v4/flat/recorded/flat/episodes/88-0.json) | tagged | 0.04 | 0.438 | 1.855–1.857 | tagged, evasion ? | 4.29 at 0.04 | 1.8 | provisional | provisional |
| 5 | [blue_mountains/6-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/6-0.json) | tagged | 0.09 | 0.404 | 1.915–1.917 | tagged, evasion ? | 4.31 at 0.09 | 0.8 | provisional | provisional |
| 6 | [blue_mountains/23-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/23-0.json) | tagged | 0.02 | 0.478 | 1.678–1.679 | tagged, evasion ? | 4.35 at 0.02 | 0.2 | provisional | provisional |
| 7 | [blue_mountains/26-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/26-0.json) | tagged | 0.10 | 0.356 | 1.475–1.478 | tagged, evasion ? | 4.36 at 0.10 | 0.6 | provisional | provisional |
| 8 | [blue_mountains/38-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/38-0.json) | tagged | 0.66 | 0.558 | 1.642–1.700 | tagged, evasion ? | 4.38 at 0.66 | 4.8 | provisional | provisional |
| 9 | [blue_mountains/50-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/50-0.json) | tagged | 0.05 | 0.369 | 1.773–1.774 | tagged, evasion ? | 4.39 at 0.05 | 2.2 | provisional | provisional |
| 10 | [blue_mountains/20-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/20-0.json) | tagged | 0.11 | 0.404 | 1.603–1.606 | tagged, evasion ? | 4.41 at 0.11 | 0.1 | provisional | provisional |
| 11 | [flat/6-0](paths/runs/check-v4/flat/recorded/flat/episodes/6-0.json) | tagged | 0.06 | 0.542 | 1.495–1.496 | tagged, evasion ? | 4.42 at 0.06 | 2.6 | provisional | provisional |
| 12 | [blue_mountains/56-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/56-0.json) | tagged | 2.77 | 0.336 | 1.588–1.662 | tagged, evasion ? | 4.43 at 2.77 | 5.5 | provisional | provisional |
| 13 | [flat/67-0](paths/runs/check-v4/flat/recorded/flat/episodes/67-0.json) | tagged | 0.22 | 0.420 | 1.879–1.885 | tagged, evasion ? | 4.44 at 0.22 | 8.5 | provisional | provisional |
| 14 | [flat/02-flat-tagged](paths/runs/close-search-v2/selected/episodes/02-flat-tagged.json) | tagged | 0.21 | 0.284 | 1.773–1.774 | tagged, evasion ? | 4.44 at 0.21 | 1.8 | provisional | provisional |
| 15 | [blue_mountains/45-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/45-0.json) | tagged | 0.05 | 0.542 | 1.628–1.632 | tagged, evasion ? | 4.46 at 0.05 | 1.8 | provisional | provisional |
| 16 | [flat/26-0](paths/runs/check-v4/flat/recorded/flat/episodes/26-0.json) | tagged | 0.10 | 0.405 | 1.539–1.541 | tagged, evasion ? | 4.47 at 0.10 | 5.7 | provisional | provisional |
| 17 | [blue_mountains/89-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/89-0.json) | tagged | 0.34 | 0.357 | 1.470–1.476 | tagged, evasion ? | 4.47 at 0.34 | 4.8 | provisional | provisional |
| 18 | [flat/56-0](paths/runs/check-v4/flat/recorded/flat/episodes/56-0.json) | tagged | 2.79 | 0.347 | 1.762–1.768 | tagged, evasion ? | 4.47 at 2.79 | 3.7 | provisional | provisional |
| 19 | [blue_mountains/87-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/87-0.json) | tagged | 0.43 | 0.401 | 1.565–1.577 | tagged, evasion ? | 4.49 at 0.43 | 13.2 | provisional | provisional |
| 20 | [blue_mountains/48-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/48-0.json) | tagged | 0.80 | 0.544 | 1.665–1.679 | tagged, evasion ? | 4.50 at 0.80 | 2.1 | provisional | provisional |
| 21 | [flat/48-0](paths/runs/check-v4/flat/recorded/flat/episodes/48-0.json) | tagged | 0.72 | 0.522 | 1.694–1.718 | tagged, evasion ? | 4.52 at 0.72 | 2.1 | provisional | provisional |
| 22 | [flat/13-0](paths/runs/check-v4/flat/recorded/flat/episodes/13-0.json) | tagged | 0.37 | 0.530 | 1.556–1.572 | tagged, evasion ? | 4.52 at 0.37 | 8.9 | provisional | provisional |
| 23 | [blue_mountains/67-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/67-0.json) | tagged | 0.12 | 0.375 | 1.752–1.757 | tagged, evasion ? | 4.52 at 0.12 | 3.9 | provisional | provisional |
| 24 | [flat/17-0](paths/runs/check-v4/flat/recorded/flat/episodes/17-0.json) | tagged | 0.36 | 0.540 | 1.432–1.456 | tagged, evasion ? | 4.55 at 0.36 | 1.1 | provisional | provisional |
| 25 | [flat/87-0](paths/runs/check-v4/flat/recorded/flat/episodes/87-0.json) | tagged | 0.22 | 0.392 | 1.579–1.585 | tagged, evasion ? | 4.56 at 0.22 | 10.8 | provisional | provisional |
| 26 | [flat/45-0](paths/runs/check-v4/flat/recorded/flat/episodes/45-0.json) | tagged | 0.04 | 0.544 | 1.538–1.542 | tagged, evasion ? | 4.57 at 0.04 | 1.6 | provisional | provisional |
| 27 | [flat/25-0](paths/runs/check-v4/flat/recorded/flat/episodes/25-0.json) | tagged | 0.18 | 0.437 | 1.371–1.380 | tagged, evasion ? | 4.57 at 0.18 | 3.7 | provisional | provisional |
| 28 | [blue_mountains/106-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/106-0.json) | tagged | 0.03 | 0.398 | 1.340–1.341 | tagged, evasion ? | 4.57 at 0.03 | 1.3 | provisional | provisional |
| 29 | [blue_mountains/126-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/126-0.json) | tagged | 0.16 | 0.331 | 1.683–1.686 | tagged, evasion ? | 4.60 at 0.16 | 6.6 | provisional | provisional |
| 30 | [flat/69-0](paths/runs/check-v4/flat/recorded/flat/episodes/69-0.json) | tagged | 0.48 | 0.493 | 1.828–1.834 | tagged, evasion ? | 4.60 at 0.48 | 9.3 | provisional | provisional |
| 31 | [blue_mountains/93-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/93-0.json) | tagged | 2.13 | 0.355 | 1.748–1.760 | tagged, evasion ? | 4.61 at 2.13 | 11.6 | provisional | provisional |
| 32 | [blue_mountains/00-blue_mountains-tagged](paths/runs/close-search-v2/selected/episodes/00-blue_mountains-tagged.json) | tagged | 1.50 | 0.349 | 1.598–1.600 | tagged, evasion ? | 4.62 at 1.50 | 3.5 | provisional | provisional |
| 33 | [flat/86-0](paths/runs/check-v4/flat/recorded/flat/episodes/86-0.json) | tagged | 0.33 | 0.375 | 1.527–1.554 | tagged, evasion ? | 4.63 at 0.33 | 4.8 | provisional | provisional |
| 34 | [flat/03-flat-tagged](paths/runs/close-search-v2/selected/episodes/03-flat-tagged.json) | tagged | 1.29 | 0.335 | 1.779–1.804 | tagged, evasion ? | 4.63 at 1.29 | 31.7 | provisional | provisional |
| 35 | [blue_mountains/108-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/108-0.json) | tagged | 0.43 | 0.335 | 1.765–1.768 | tagged, evasion ? | 4.63 at 0.43 | 0.4 | provisional | provisional |
| 36 | [flat/89-0](paths/runs/check-v4/flat/recorded/flat/episodes/89-0.json) | tagged | 0.28 | 0.369 | 1.648–1.653 | tagged, evasion ? | 4.70 at 0.28 | 7.0 | provisional | provisional |
| 37 | [flat/108-0](paths/runs/check-v4/flat/recorded/flat/episodes/108-0.json) | tagged | 0.42 | 0.335 | 1.791–1.792 | tagged, evasion ? | 4.73 at 0.42 | 1.6 | provisional | provisional |
| 38 | [flat/7-0](paths/runs/check-v4/flat/recorded/flat/episodes/7-0.json) | reached | 3.61 | 0.469 | 1.805–1.845 | reached, evasion ? | 4.75 at 0.50 | 3.9 | provisional | provisional |
| 39 | [flat/126-0](paths/runs/check-v4/flat/recorded/flat/episodes/126-0.json) | tagged | 0.06 | 0.322 | 1.740–1.741 | tagged, evasion ? | 4.80 at 0.06 | 3.1 | provisional | provisional |
| 40 | [flat/06-flat-reached](paths/runs/close-search-v2/selected/episodes/06-flat-reached.json) | reached | 4.19 | 0.371 | 1.798–1.798 | reached, evasion ? | 4.82 at 0.40 | 0.1 | provisional | provisional |
| 41 | [flat/47-0](paths/runs/check-v4/flat/recorded/flat/episodes/47-0.json) | reached | 3.38 | 0.490 | 1.802–1.828 | reached, evasion ? | 4.87 at 0.00 | 3.7 | provisional | provisional |
| 42 | [flat/116-0](paths/runs/check-v4/flat/recorded/flat/episodes/116-0.json) | reached | 4.63 | 0.374 | 1.718–1.827 | reached, evasion ? | 4.94 at 0.40 | 71.1 | provisional | provisional |
| 43 | [blue_mountains/0-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/0-0.json) | reached | 4.01 | 0.470 | 1.867–1.912 | reached, evasion ? | 5.68 at 1.00 | 4.5 | provisional | provisional |
| 44 | [flat/105-0](paths/runs/check-v4/flat/recorded/flat/episodes/105-0.json) | reached | 4.99 | 0.383 | 1.466–1.636 | reached, evasion ? | 5.73 at 1.70 | 18.2 | provisional | provisional |
| 45 | [blue_mountains/47-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/47-0.json) | reached | 4.03 | 0.439 | 1.712–1.791 | reached, evasion ? | 5.74 at 0.00 | 5.4 | provisional | provisional |
| 46 | [blue_mountains/04-blue_mountains-reached](paths/runs/close-search-v2/selected/episodes/04-blue_mountains-reached.json) | reached | 4.73 | 0.380 | 1.891–1.898 | reached, evasion ? | 6.33 at 0.00 | 3.3 | provisional | provisional |
| 47 | [flat/71-0](paths/runs/check-v4/flat/recorded/flat/episodes/71-0.json) | reached | 3.64 | 0.465 | 1.660–1.739 | reached, evasion ? | 6.37 at 0.80 | 2.0 | provisional | provisional |
| 48 | [blue_mountains/71-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/71-0.json) | reached | 3.76 | 0.452 | 1.663–1.707 | reached, evasion ? | 6.54 at 0.80 | 3.4 | provisional | provisional |
| 49 | [blue_mountains/46-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/46-0.json) | reached | 4.77 | 0.371 | 1.446–1.497 | reached, evasion ? | 7.68 at 0.00 | 0.4 | provisional | provisional |
| 50 | [blue_mountains/103-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/103-0.json) | reached | 4.63 | 0.355 | 1.486–1.531 | reached, evasion ? | 7.92 at 0.70 | 5.1 | provisional | provisional |
| 51 | [flat/46-0](paths/runs/check-v4/flat/recorded/flat/episodes/46-0.json) | reached | 4.44 | 0.409 | 1.450–1.659 | reached, evasion ? | 7.93 at 0.40 | 0.5 | provisional | provisional |
| 52 | [blue_mountains/69-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/69-0.json) | reached | 2.90 | 0.559 | 1.814–1.971 | reached, evasion ? | 8.23 at 0.50 | 1.9 | provisional | provisional |
| 53 | [flat/11-0](paths/runs/check-v4/flat/recorded/flat/episodes/11-0.json) | reached | 5.00 | 0.309 | 1.736–1.761 | reached, evasion ? | 8.77 at 0.40 | 0.6 | provisional | provisional |
| 54 | [blue_mountains/34-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/34-0.json) | reached | 4.76 | 0.341 | 1.444–1.524 | reached, evasion ? | 9.09 at 1.40 | 1.0 | provisional | provisional |
| 55 | [flat/103-0](paths/runs/check-v4/flat/recorded/flat/episodes/103-0.json) | reached | 4.33 | 0.385 | 1.489–1.648 | reached, evasion ? | 9.18 at 0.70 | 0.2 | provisional | provisional |
| 56 | [flat/41-0](paths/runs/check-v4/flat/recorded/flat/episodes/41-0.json) | reached | 4.23 | 0.361 | 1.657–1.707 | reached, evasion ? | 9.19 at 0.00 | 0.4 | provisional | provisional |
| 57 | [blue_mountains/70-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/70-0.json) | reached | 4.34 | 0.422 | 1.353–1.527 | reached, evasion ? | 9.22 at 0.00 | 1.9 | provisional | provisional |
| 58 | [blue_mountains/7-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/7-0.json) | reached | 3.58 | 0.452 | 1.923–2.041 | reached, evasion ? | 9.39 at 0.00 | 0.2 | provisional | provisional |
| 59 | [flat/18-0](paths/runs/check-v4/flat/recorded/flat/episodes/18-0.json) | reached | 4.48 | 0.389 | 1.451–1.592 | reached, evasion ? | 10.06 at 0.60 | 0.4 | provisional | provisional |
| 60 | [blue_mountains/14-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/14-0.json) | reached | 3.69 | 0.442 | 1.645–1.835 | reached, evasion ? | 10.39 at 0.00 | 5.8 | provisional | provisional |
| 61 | [blue_mountains/28-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/28-0.json) | reached | 4.35 | 0.461 | 1.593–1.757 | reached, evasion ? | 10.42 at 1.40 | 0.2 | provisional | provisional |
| 62 | [flat/31-0](paths/runs/check-v4/flat/recorded/flat/episodes/31-0.json) | reached | 4.84 | 0.360 | 1.759–1.778 | reached, evasion ? | 10.45 at 1.10 | 0.2 | provisional | provisional |
| 63 | [blue_mountains/18-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/18-0.json) | reached | 4.20 | 0.437 | 1.463–1.667 | reached, evasion ? | 10.51 at 1.30 | 9.3 | provisional | provisional |
| 64 | [blue_mountains/107-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/107-0.json) | reached | 5.49 | 0.329 | 1.567–1.665 | reached, evasion ? | 11.19 at 0.10 | 0.1 | provisional | provisional |
| 65 | [blue_mountains/123-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/123-0.json) | reached | 3.59 | 0.456 | 1.618–1.840 | reached, evasion ? | 11.52 at 0.00 | 0.8 | provisional | provisional |
| 66 | [flat/70-0](paths/runs/check-v4/flat/recorded/flat/episodes/70-0.json) | reached | 4.66 | 0.401 | 1.350–1.545 | reached, evasion ? | 11.55 at 0.00 | 0.1 | provisional | provisional |
| 67 | [flat/14-0](paths/runs/check-v4/flat/recorded/flat/episodes/14-0.json) | reached | 4.04 | 0.387 | 1.523–1.651 | reached, evasion ? | 11.60 at 0.60 | 0.4 | provisional | provisional |
| 68 | [flat/96-0](paths/runs/check-v4/flat/recorded/flat/episodes/96-0.json) | reached | 4.97 | 0.348 | 1.699–1.740 | reached, evasion ? | 11.85 at 2.50 | 0.4 | provisional | provisional |
| 69 | [blue_mountains/41-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/41-0.json) | reached | 3.36 | 0.464 | 1.672–1.863 | reached, evasion ? | 12.16 at 0.00 | 0.1 | provisional | provisional |
| 70 | [flat/92-0](paths/runs/check-v4/flat/recorded/flat/episodes/92-0.json) | reached | 5.49 | 0.423 | 1.828–1.861 | reached, evasion ? | 12.21 at 0.00 | 2.4 | provisional | provisional |
| 71 | [flat/107-0](paths/runs/check-v4/flat/recorded/flat/episodes/107-0.json) | reached | 5.33 | 0.342 | 1.676–1.723 | reached, evasion ? | 12.24 at 0.20 | 0.3 | provisional | provisional |
| 72 | [flat/30-0](paths/runs/check-v4/flat/recorded/flat/episodes/30-0.json) | reached | 4.34 | 0.356 | 1.811–1.821 | reached, evasion ? | 12.30 at 1.00 | 0.2 | provisional | provisional |
| 73 | [blue_mountains/96-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/96-0.json) | reached | 4.69 | 0.366 | 1.702–1.762 | reached, evasion ? | 13.02 at 1.80 | 0.3 | provisional | provisional |
| 74 | [blue_mountains/39-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/39-0.json) | reached | 4.61 | 0.349 | 1.501–1.564 | reached, evasion ? | 13.60 at 1.60 | 0.9 | provisional | provisional |
| 75 | [flat/123-0](paths/runs/check-v4/flat/recorded/flat/episodes/123-0.json) | reached | 4.47 | 0.355 | 1.603–1.665 | reached, evasion ? | 13.97 at 0.10 | 0.3 | provisional | provisional |
| 76 | [blue_mountains/92-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/92-0.json) | reached | 5.96 | 0.378 | 1.749–1.818 | reached, evasion ? | 14.04 at 1.00 | 1.5 | provisional | provisional |
| 77 | [flat/80-0](paths/runs/check-v4/flat/recorded/flat/episodes/80-0.json) | reached | 4.58 | 0.399 | 1.465–1.634 | reached, evasion ? | 15.04 at 1.60 | 0.2 | provisional | provisional |
| 78 | [flat/2-0](paths/runs/check-v4/flat/recorded/flat/episodes/2-0.json) | reached | 4.94 | 0.437 | 1.490–1.718 | reached, evasion ? | 15.36 at 1.00 | 0.4 | provisional | provisional |
| 79 | [blue_mountains/30-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/30-0.json) | reached | 3.84 | 0.403 | 1.830–1.929 | reached, evasion ? | 15.46 at 0.00 | 0.6 | provisional | provisional |
| 80 | [blue_mountains/80-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/80-0.json) | reached | 4.11 | 0.450 | 1.476–1.735 | reached, evasion ? | 15.79 at 1.60 | 1.0 | provisional | provisional |
| 81 | [flat/34-0](paths/runs/check-v4/flat/recorded/flat/episodes/34-0.json) | reached | 4.36 | 0.374 | 1.542–1.646 | reached, evasion ? | 16.25 at 1.60 | 0.4 | provisional | provisional |
| 82 | [flat/39-0](paths/runs/check-v4/flat/recorded/flat/episodes/39-0.json) | reached | 4.40 | 0.372 | 1.580–1.682 | reached, evasion ? | 16.58 at 1.70 | 0.3 | provisional | provisional |
| 83 | [flat/115-0](paths/runs/check-v4/flat/recorded/flat/episodes/115-0.json) | reached | 4.50 | 0.361 | 1.607–1.682 | reached, evasion ? | 17.45 at 0.70 | 0.5 | provisional | provisional |
| 84 | [blue_mountains/9-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/9-0.json) | reached | 3.90 | 0.452 | 1.456–1.633 | reached, evasion ? | 17.47 at 0.00 | 4.0 | provisional | provisional |
| 85 | [blue_mountains/11-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/11-0.json) | reached | 4.19 | 0.376 | 1.550–1.661 | reached, evasion ? | 18.24 at 1.50 | 1.2 | provisional | provisional |
| 86 | [blue_mountains/120-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/120-0.json) | reached | 4.92 | 0.456 | 1.304–1.634 | reached, evasion ? | 19.11 at 2.40 | 1.7 | provisional | provisional |
| 87 | [blue_mountains/115-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/115-0.json) | reached | 3.82 | 0.431 | 1.619–1.819 | reached, evasion ? | 19.33 at 0.00 | 0.9 | provisional | provisional |
| 88 | [flat/9-0](paths/runs/check-v4/flat/recorded/flat/episodes/9-0.json) | reached | 4.23 | 0.412 | 1.386–1.559 | reached, evasion ? | 22.19 at 0.00 | 0.1 | provisional | provisional |
| 89 | [flat/44-0](paths/runs/check-v4/flat/recorded/flat/episodes/44-0.json) | reached | 5.88 | 0.339 | 1.782–1.792 | reached, evasion ? | 22.22 at 3.50 | 0.1 | provisional | provisional |
| 90 | [flat/83-0](paths/runs/check-v4/flat/recorded/flat/episodes/83-0.json) | reached | 4.30 | 0.425 | 1.766–1.822 | reached, evasion ? | 23.83 at 0.00 | 2.5 | provisional | provisional |
| 91 | [blue_mountains/83-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/83-0.json) | reached | 3.41 | 0.526 | 1.772–1.929 | reached, evasion ? | 23.95 at 0.50 | 0.4 | provisional | provisional |
| 92 | [blue_mountains/44-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/44-0.json) | reached | 6.02 | 0.340 | 1.654–1.765 | reached, evasion ? | 26.62 at 3.80 | 3.9 | provisional | provisional |
| 93 | [flat/28-0](paths/runs/check-v4/flat/recorded/flat/episodes/28-0.json) | reached | 3.86 | 0.510 | 1.454–1.606 | reached, evasion ? | 27.54 at 1.90 | 0.5 | provisional | provisional |
| 94 | [flat/117-0](paths/runs/check-v4/flat/recorded/flat/episodes/117-0.json) | reached | 5.03 | 0.360 | 1.612–1.699 | reached, evasion ? | 27.72 at 2.00 | 0.3 | provisional | provisional |
| 95 | [flat/119-0](paths/runs/check-v4/flat/recorded/flat/episodes/119-0.json) | reached | 4.75 | 0.512 | 1.676–1.769 | reached, evasion ? | 28.16 at 3.50 | 3.2 | provisional | provisional |
| 96 | [blue_mountains/57-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/57-0.json) | reached | 4.18 | 0.372 | 1.371–1.409 | reached, evasion ? | 28.18 at 3.30 | 0.4 | provisional | provisional |
| 97 | [blue_mountains/117-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/117-0.json) | reached | 4.84 | 0.367 | 1.613–1.660 | reached, evasion ? | 28.61 at 1.90 | 0.4 | provisional | provisional |
| 98 | [blue_mountains/119-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/119-0.json) | reached | 4.62 | 0.520 | 1.679–1.739 | reached, evasion ? | 29.33 at 3.50 | 4.2 | provisional | provisional |
| 99 | [flat/65-0](paths/runs/check-v4/flat/recorded/flat/episodes/65-0.json) | reached | 3.68 | 0.562 | 1.325–1.699 | reached, evasion ? | 30.30 at 1.80 | 2.3 | provisional | provisional |
| 100 | [blue_mountains/112-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/112-0.json) | reached | 3.69 | 0.463 | 1.586–1.607 | reached, evasion ? | 31.22 at 2.30 | 5.1 | provisional | provisional |
| 101 | [blue_mountains/65-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/65-0.json) | reached | 3.59 | 0.566 | 1.304–1.641 | reached, evasion ? | 31.30 at 1.80 | 2.7 | provisional | provisional |
| 102 | [flat/61-0](paths/runs/check-v4/flat/recorded/flat/episodes/61-0.json) | reached | 2.89 | 0.565 | 1.341–1.627 | reached, evasion ? | 34.58 at 2.10 | 0.7 | provisional | provisional |
| 103 | [blue_mountains/40-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/40-0.json) | reached | 3.94 | 0.421 | 1.640–1.682 | reached, evasion ? | 36.03 at 2.20 | 2.9 | provisional | provisional |
| 104 | [flat/112-0](paths/runs/check-v4/flat/recorded/flat/episodes/112-0.json) | reached | 3.11 | 0.517 | 1.594–1.700 | reached, evasion ? | 36.22 at 2.10 | 0.6 | provisional | provisional |
| 105 | [flat/55-0](paths/runs/check-v4/flat/recorded/flat/episodes/55-0.json) | reached | 3.63 | 0.451 | 1.573–1.665 | reached, evasion ? | 36.41 at 2.00 | 1.2 | provisional | provisional |
| 106 | [blue_mountains/4-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/4-0.json) | reached | 4.53 | 0.456 | 1.532–1.658 | reached, evasion ? | 40.81 at 4.30 | 3.3 | provisional | provisional |
| 107 | [flat/40-0](paths/runs/check-v4/flat/recorded/flat/episodes/40-0.json) | reached | 3.37 | 0.491 | 1.691–1.757 | reached, evasion ? | 43.01 at 2.10 | 2.1 | provisional | provisional |
| 108 | [blue_mountains/55-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/55-0.json) | reached | 2.70 | 0.575 | 1.578–1.826 | reached, evasion ? | 46.78 at 1.60 | 2.5 | provisional | provisional |
| 109 | [flat/3-0](paths/runs/check-v4/flat/recorded/flat/episodes/3-0.json) | reached | 4.07 | 0.385 | 1.614–1.682 | reached, evasion ? | 50.78 at 2.70 | 0.4 | provisional | provisional |
| 110 | [blue_mountains/125-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/125-0.json) | reached | 4.40 | 0.516 | 1.548–1.628 | reached, evasion ? | 50.85 at 4.40 | 3.9 | provisional | provisional |
| 111 | [blue_mountains/74-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/74-0.json) | reached | 4.66 | 0.380 | 1.752–1.854 | reached, evasion ? | 50.96 at 4.66 | 0.5 | provisional | provisional |
| 112 | [flat/4-0](paths/runs/check-v4/flat/recorded/flat/episodes/4-0.json) | reached | 3.78 | 0.562 | 1.449–1.660 | reached, evasion ? | 51.36 at 3.60 | 2.0 | provisional | provisional |
| 113 | [blue_mountains/118-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/118-0.json) | reached | 3.01 | 0.565 | 1.567–1.859 | reached, evasion ? | 52.20 at 2.90 | 1.5 | provisional | provisional |
| 114 | [flat/74-0](paths/runs/check-v4/flat/recorded/flat/episodes/74-0.json) | reached | 5.02 | 0.351 | 1.743–1.776 | reached, evasion ? | 52.33 at 5.02 | 0.4 | provisional | provisional |
| 115 | [flat/118-0](paths/runs/check-v4/flat/recorded/flat/episodes/118-0.json) | reached | 3.15 | 0.550 | 1.477–1.650 | reached, evasion ? | 54.03 at 2.90 | 3.2 | provisional | provisional |
| 116 | [flat/72-0](paths/runs/check-v4/flat/recorded/flat/episodes/72-0.json) | reached | 3.27 | 0.524 | 1.611–1.718 | reached, evasion ? | 54.34 at 1.60 | 1.2 | provisional | provisional |
| 117 | [flat/125-0](paths/runs/check-v4/flat/recorded/flat/episodes/125-0.json) | reached | 4.06 | 0.538 | 1.539–1.694 | reached, evasion ? | 55.16 at 4.06 | 1.0 | provisional | provisional |
| 118 | [blue_mountains/54-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/54-0.json) | reached | 3.34 | 0.498 | 1.420–1.468 | reached, evasion ? | 56.31 at 3.20 | 3.5 | provisional | provisional |
| 119 | [flat/54-0](paths/runs/check-v4/flat/recorded/flat/episodes/54-0.json) | reached | 2.99 | 0.539 | 1.411–1.582 | reached, evasion ? | 57.05 at 2.99 | 2.6 | provisional | provisional |
| 120 | [blue_mountains/72-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/72-0.json) | reached | 2.91 | 0.559 | 1.671–1.941 | reached, evasion ? | 57.34 at 1.50 | 1.1 | provisional | provisional |
| 121 | [flat/127-0](paths/runs/check-v4/flat/recorded/flat/episodes/127-0.json) | reached | 4.53 | 0.375 | 1.869–1.895 | reached, evasion ? | 57.68 at 4.53 | 1.9 | provisional | provisional |
| 122 | [flat/81-0](paths/runs/check-v4/flat/recorded/flat/episodes/81-0.json) | reached | 4.18 | 0.398 | 1.417–1.592 | reached, evasion ? | 57.78 at 3.30 | 0.2 | provisional | provisional |
| 123 | [blue_mountains/111-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/111-0.json) | reached | 4.05 | 0.406 | 1.661–1.684 | reached, evasion ? | 58.80 at 3.50 | 2.7 | provisional | provisional |
| 124 | [blue_mountains/127-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/127-0.json) | reached | 3.06 | 0.535 | 1.878–2.033 | reached, evasion ? | 59.27 at 3.06 | 0.3 | provisional | provisional |
| 125 | [blue_mountains/3-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/3-0.json) | reached | 3.59 | 0.452 | 1.722–1.925 | reached, evasion ? | 61.07 at 2.30 | 5.5 | provisional | provisional |
| 126 | [blue_mountains/81-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/81-0.json) | reached | 3.39 | 0.500 | 1.426–1.725 | reached, evasion ? | 62.51 at 3.39 | 2.9 | provisional | provisional |
| 127 | [flat/111-0](paths/runs/check-v4/flat/recorded/flat/episodes/111-0.json) | reached | 3.64 | 0.452 | 1.691–1.760 | reached, evasion ? | 63.03 at 3.60 | 2.4 | provisional | provisional |
| 128 | [blue_mountains/75-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/75-0.json) | reached | 3.63 | 0.441 | 1.736–1.958 | reached, evasion ? | 65.66 at 3.63 | 0.9 | provisional | provisional |
| 129 | [flat/75-0](paths/runs/check-v4/flat/recorded/flat/episodes/75-0.json) | reached | 4.39 | 0.353 | 1.721–1.760 | reached, evasion ? | 68.24 at 4.39 | 0.3 | provisional | provisional |
| 130 | [blue_mountains/12-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/12-0.json) | reached | 4.60 | 0.380 | 1.454–1.457 | reached, evasion ? | 70.03 at 3.40 | 0.0 | provisional | provisional |
| 131 | [flat/12-0](paths/runs/check-v4/flat/recorded/flat/episodes/12-0.json) | reached | 4.47 | 0.393 | 1.465–1.614 | reached, evasion ? | 70.96 at 3.20 | 0.3 | provisional | provisional |
| 132 | [blue_mountains/60-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/60-0.json) | reached | 2.84 | 0.563 | 1.724–2.013 | reached, evasion ? | 72.66 at 2.84 | 0.2 | provisional | provisional |
| 133 | [flat/60-0](paths/runs/check-v4/flat/recorded/flat/episodes/60-0.json) | reached | 3.30 | 0.505 | 1.663–1.746 | reached, evasion ? | 72.71 at 3.30 | 2.3 | provisional | provisional |
| 134 | [blue_mountains/85-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/85-0.json) | reached | 4.93 | 0.477 | 1.761–1.794 | reached, evasion ? | 74.08 at 4.93 | 4.4 | provisional | provisional |
| 135 | [flat/85-0](paths/runs/check-v4/flat/recorded/flat/episodes/85-0.json) | reached | 4.89 | 0.474 | 1.759–1.811 | reached, evasion ? | 74.09 at 4.89 | 3.3 | provisional | provisional |
| 136 | [blue_mountains/1-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/1-0.json) | reached | 4.15 | 0.415 | 1.542–1.605 | reached, evasion ? | 79.96 at 4.15 | 0.7 | provisional | provisional |
| 137 | [flat/10-0](paths/runs/check-v4/flat/recorded/flat/episodes/10-0.json) | reached | 3.69 | 0.527 | 1.618–1.723 | reached, evasion ? | 81.24 at 3.69 | 1.2 | provisional | provisional |
| 138 | [flat/91-0](paths/runs/check-v4/flat/recorded/flat/episodes/91-0.json) | reached | 5.23 | 0.353 | 1.663–1.713 | reached, evasion ? | 81.39 at 5.23 | 0.3 | provisional | provisional |
| 139 | [flat/1-0](paths/runs/check-v4/flat/recorded/flat/episodes/1-0.json) | reached | 4.40 | 0.400 | 1.623–1.709 | reached, evasion ? | 82.16 at 4.40 | 0.9 | provisional | provisional |
| 140 | [blue_mountains/91-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/91-0.json) | reached | 4.80 | 0.384 | 1.672–1.783 | reached, evasion ? | 86.41 at 4.50 | 0.5 | provisional | provisional |
| 141 | [blue_mountains/10-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/10-0.json) | reached | 4.14 | 0.452 | 1.723–1.856 | reached, evasion ? | 88.45 at 4.14 | 0.8 | provisional | provisional |
| 142 | [blue_mountains/19-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/19-0.json) | crash_fw | 1.95 | 0.395 | 1.484–1.501 | evasion ? | 4.72 at 1.00 | 28.8 | provisional | provisional |
| 143 | [blue_mountains/05-blue_mountains-crash_fw](paths/runs/close-search-v2/selected/episodes/05-blue_mountains-crash_fw.json) | crash_fw | 2.12 | 0.380 | 1.548–1.563 | evasion ? | 4.74 at 1.00 | 13.5 | provisional | provisional |
| 144 | [flat/19-0](paths/runs/check-v4/flat/recorded/flat/episodes/19-0.json) | crash_fw | 1.30 | 0.391 | 1.569–1.609 | evasion ? | 4.88 at 0.80 | 23.7 | provisional | provisional |
| 145 | [blue_mountains/116-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/116-0.json) | crash_fw | 0.87 | 0.340 | 1.637–1.681 | evasion ? | 4.89 at 0.50 | 25.3 | provisional | provisional |
| 146 | [flat/122-0](paths/runs/check-v4/flat/recorded/flat/episodes/122-0.json) | crash_fw | 2.71 | 0.357 | 1.681–1.707 | evasion ? | 4.90 at 2.20 | 27.3 | provisional | provisional |
| 147 | [flat/93-0](paths/runs/check-v4/flat/recorded/flat/episodes/93-0.json) | crash_fw | 2.39 | 0.347 | 1.784–1.811 | evasion ? | 5.46 at 1.90 | 28.0 | provisional | provisional |
| 148 | [blue_mountains/105-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/105-0.json) | crash_fw | 2.01 | 0.395 | 1.622–1.682 | evasion ? | 5.86 at 1.50 | 22.1 | provisional | provisional |
| 149 | [blue_mountains/62-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/62-0.json) | crash_fw | 0.11 | 0.559 | 1.883–1.889 | evasion ? | 5.99 at 0.11 | 5.5 | provisional | provisional |
| 150 | [flat/38-0](paths/runs/check-v4/flat/recorded/flat/episodes/38-0.json) | crash_fw | 0.54 | 0.558 | 1.379–1.430 | evasion ? | 6.25 at 0.54 | 6.2 | provisional | provisional |
| 151 | [blue_mountains/25-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/25-0.json) | crash_fw | 0.08 | 0.432 | 1.396–1.400 | evasion ? | 6.31 at 0.08 | 2.7 | provisional | provisional |
| 152 | [flat/23-0](paths/runs/check-v4/flat/recorded/flat/episodes/23-0.json) | crash_fw | 0.32 | 0.436 | 1.462–1.488 | evasion ? | 8.10 at 0.32 | 3.6 | provisional | provisional |
| 153 | [blue_mountains/17-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/17-0.json) | crash_quad | 5.60 | 0.452 | 1.997–2.190 | evasion ? | 14.98 at 1.60 | 17.0 | provisional | provisional |
| 154 | [blue_mountains/2-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/2-0.json) | crash_quad | 9.73 | 0.444 | 1.485–1.851 | evasion ? | 15.50 at 0.00 | 58.7 | provisional | provisional |
| 155 | [flat/113-0](paths/runs/check-v4/flat/recorded/flat/episodes/113-0.json) | crash_fw | 0.13 | 0.317 | 1.781–1.782 | evasion ? | 18.21 at 0.00 | 4.2 | provisional | provisional |
| 156 | [flat/57-0](paths/runs/check-v4/flat/recorded/flat/episodes/57-0.json) | crash_quad | 3.30 | 0.420 | 1.391–1.547 | evasion ? | 31.62 at 3.30 | 0.5 | provisional | provisional |
| 157 | [blue_mountains/102-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/102-0.json) | tagged | 0.87 | 0.382 | 1.297–1.320 | tagged, evasion ? | 4.32 at 0.87 | 9.8 | below P2 floor (3) | below P2 floor (3) |
| 158 | [blue_mountains/32-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/32-0.json) | tagged | 0.26 | 0.403 | 1.250–1.258 | tagged, evasion ? | 4.44 at 0.26 | 2.7 | below P2 floor (4) | below P2 floor (4) |
| 159 | [flat/106-0](paths/runs/check-v4/flat/recorded/flat/episodes/106-0.json) | tagged | 0.00 | 0.393 | 1.369–1.369 | tagged, evasion ? | 4.68 at 0.00 | 0.0 | the path needs at least two points (1) | the path needs at least two points (1) |
| 160 | [flat/62-0](paths/runs/check-v4/flat/recorded/flat/episodes/62-0.json) | reached | 2.99 | 0.565 | 1.132–1.537 | reached, evasion ? | 5.24 at 0.20 | 32.0 | below P2 floor (15) | below P2 floor (15) |
| 161 | [flat/36-0](paths/runs/check-v4/flat/recorded/flat/episodes/36-0.json) | reached | 4.03 | 0.412 | 1.222–1.433 | reached, evasion ? | 5.44 at 0.80 | 34.4 | below P2 floor (14) | below P2 floor (14) |
| 162 | [blue_mountains/58-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/58-0.json) | reached | 3.17 | 0.520 | 1.225–1.365 | reached, evasion ? | 5.74 at 0.00 | 0.3 | below P2 floor (18) | below P2 floor (18) |
| 163 | [flat/33-0](paths/runs/check-v4/flat/recorded/flat/episodes/33-0.json) | reached | 5.17 | 0.447 | 1.272–1.670 | reached, evasion ? | 6.00 at 0.00 | 15.4 | below P2 floor (4) | below P2 floor (4) |
| 164 | [flat/5-0](paths/runs/check-v4/flat/recorded/flat/episodes/5-0.json) | reached | 3.36 | 0.572 | 1.112–1.430 | reached, evasion ? | 6.13 at 1.20 | 4.8 | below P2 floor (22) | below P2 floor (22) |
| 165 | [flat/27-0](paths/runs/check-v4/flat/recorded/flat/episodes/27-0.json) | reached | 3.75 | 0.452 | 1.121–1.372 | reached, evasion ? | 6.20 at 0.00 | 2.0 | below P2 floor (28) | below P2 floor (28) |
| 166 | [flat/32-0](paths/runs/check-v4/flat/recorded/flat/episodes/32-0.json) | reached | 3.00 | 0.542 | 1.086–1.300 | reached, evasion ? | 6.21 at 0.20 | 10.1 | below P2 floor (31) | below P2 floor (31) |
| 167 | [blue_mountains/98-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/98-0.json) | reached | 3.96 | 0.495 | 1.237–1.568 | reached, evasion ? | 6.35 at 0.00 | 3.2 | below P2 floor (9) | below P2 floor (9) |
| 168 | [flat/121-0](paths/runs/check-v4/flat/recorded/flat/episodes/121-0.json) | reached | 3.42 | 0.552 | 1.259–1.615 | reached, evasion ? | 6.68 at 1.60 | 1.2 | below P2 floor (5) | below P2 floor (5) |
| 169 | [flat/82-0](paths/runs/check-v4/flat/recorded/flat/episodes/82-0.json) | reached | 3.50 | 0.568 | 1.236–1.591 | reached, evasion ? | 7.14 at 0.00 | 0.4 | below P2 floor (7) | below P2 floor (7) |
| 170 | [flat/58-0](paths/runs/check-v4/flat/recorded/flat/episodes/58-0.json) | reached | 2.93 | 0.548 | 1.212–1.379 | reached, evasion ? | 7.25 at 0.00 | 2.9 | below P2 floor (19) | below P2 floor (19) |
| 171 | [blue_mountains/121-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/121-0.json) | reached | 3.24 | 0.560 | 1.152–1.460 | reached, evasion ? | 7.47 at 1.60 | 1.3 | below P2 floor (17) | below P2 floor (17) |
| 172 | [flat/24-0](paths/runs/check-v4/flat/recorded/flat/episodes/24-0.json) | reached | 3.13 | 0.544 | 0.970–1.397 | reached, evasion ? | 7.63 at 0.00 | 9.8 | below P2 floor (26) | below P2 floor (26) |
| 173 | [flat/63-0](paths/runs/check-v4/flat/recorded/flat/episodes/63-0.json) | reached | 4.68 | 0.432 | 1.159–1.465 | reached, evasion ? | 7.65 at 1.20 | 32.2 | below P2 floor (20) | below P2 floor (20) |
| 174 | [flat/78-0](paths/runs/check-v4/flat/recorded/flat/episodes/78-0.json) | reached | 2.86 | 0.557 | 1.229–1.467 | reached, evasion ? | 9.72 at 0.00 | 5.7 | below P2 floor (12) | below P2 floor (12) |
| 175 | [flat/100-0](paths/runs/check-v4/flat/recorded/flat/episodes/100-0.json) | reached | 4.18 | 0.466 | 1.063–1.391 | reached, evasion ? | 9.81 at 2.10 | 3.3 | below P2 floor (31) | below P2 floor (31) |
| 176 | [blue_mountains/78-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/78-0.json) | reached | 3.01 | 0.533 | 1.243–1.380 | reached, evasion ? | 9.94 at 0.00 | 0.4 | below P2 floor (14) | below P2 floor (14) |
| 177 | [blue_mountains/64-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/64-0.json) | reached | 4.63 | 0.446 | 1.217–1.489 | reached, evasion ? | 10.12 at 0.30 | 1.0 | below P2 floor (16) | below P2 floor (16) |
| 178 | [flat/64-0](paths/runs/check-v4/flat/recorded/flat/episodes/64-0.json) | reached | 4.86 | 0.421 | 1.206–1.452 | reached, evasion ? | 10.27 at 0.00 | 0.7 | below P2 floor (20) | below P2 floor (20) |
| 179 | [flat/102-0](paths/runs/check-v4/flat/recorded/flat/episodes/102-0.json) | reached | 3.58 | 0.449 | 1.182–1.438 | reached, evasion ? | 10.58 at 1.30 | 2.9 | below P2 floor (18) | below P2 floor (18) |
| 180 | [flat/109-0](paths/runs/check-v4/flat/recorded/flat/episodes/109-0.json) | reached | 3.06 | 0.564 | 1.144–1.450 | reached, evasion ? | 10.98 at 0.30 | 0.3 | below P2 floor (16) | below P2 floor (16) |
| 181 | [blue_mountains/100-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/100-0.json) | reached | 3.98 | 0.497 | 1.077–1.429 | reached, evasion ? | 11.41 at 2.10 | 3.3 | below P2 floor (26) | below P2 floor (26) |
| 182 | [blue_mountains/66-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/66-0.json) | reached | 3.93 | 0.471 | 1.210–1.476 | reached, evasion ? | 15.13 at 0.00 | 1.3 | below P2 floor (15) | below P2 floor (15) |
| 183 | [flat/66-0](paths/runs/check-v4/flat/recorded/flat/episodes/66-0.json) | reached | 4.24 | 0.437 | 1.197–1.445 | reached, evasion ? | 16.72 at 0.00 | 1.5 | below P2 floor (19) | below P2 floor (19) |
| 184 | [blue_mountains/104-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/104-0.json) | reached | 4.79 | 0.374 | 1.254–1.339 | reached, evasion ? | 17.63 at 0.00 | 0.6 | below P2 floor (25) | below P2 floor (25) |
| 185 | [flat/120-0](paths/runs/check-v4/flat/recorded/flat/episodes/120-0.json) | reached | 5.14 | 0.434 | 1.295–1.584 | reached, evasion ? | 18.70 at 2.50 | 0.8 | below P2 floor (2) | below P2 floor (2) |
| 186 | [blue_mountains/99-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/99-0.json) | reached | 3.36 | 0.565 | 1.108–1.426 | reached, evasion ? | 18.98 at 0.00 | 1.4 | below P2 floor (21) | below P2 floor (21) |
| 187 | [flat/99-0](paths/runs/check-v4/flat/recorded/flat/episodes/99-0.json) | reached | 3.34 | 0.562 | 1.143–1.462 | reached, evasion ? | 20.18 at 0.00 | 0.2 | below P2 floor (18) | below P2 floor (18) |
| 188 | [flat/104-0](paths/runs/check-v4/flat/recorded/flat/episodes/104-0.json) | reached | 4.23 | 0.425 | 1.251–1.483 | reached, evasion ? | 20.85 at 0.70 | 1.0 | below P2 floor (10) | below P2 floor (10) |
| 189 | [blue_mountains/22-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/22-0.json) | reached | 3.71 | 0.440 | 1.177–1.376 | reached, evasion ? | 44.74 at 2.70 | 5.6 | below P2 floor (28) | below P2 floor (28) |
| 190 | [flat/22-0](paths/runs/check-v4/flat/recorded/flat/episodes/22-0.json) | reached | 3.22 | 0.516 | 1.096–1.462 | reached, evasion ? | 47.82 at 2.60 | 6.7 | below P2 floor (20) | below P2 floor (20) |
| 191 | [flat/16-0](paths/runs/check-v4/flat/recorded/flat/episodes/16-0.json) | reached | 3.79 | 0.502 | 0.966–1.343 | reached, evasion ? | 54.17 at 3.79 | 5.5 | below P2 floor (34) | below P2 floor (34) |
| 192 | [blue_mountains/51-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/51-0.json) | reached | 3.86 | 0.546 | 1.008–1.466 | reached, evasion ? | 61.77 at 3.86 | 7.0 | below P2 floor (26) | below P2 floor (26) |
| 193 | [flat/51-0](paths/runs/check-v4/flat/recorded/flat/episodes/51-0.json) | reached | 4.18 | 0.484 | 0.993–1.345 | reached, evasion ? | 61.85 at 4.18 | 6.0 | below P2 floor (38) | below P2 floor (38) |
| 194 | [blue_mountains/43-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/43-0.json) | reached | 3.77 | 0.546 | 1.226–1.434 | reached, evasion ? | 71.22 at 3.77 | 0.6 | below P2 floor (14) | below P2 floor (14) |
| 195 | [flat/43-0](paths/runs/check-v4/flat/recorded/flat/episodes/43-0.json) | reached | 3.71 | 0.552 | 1.211–1.454 | reached, evasion ? | 71.46 at 3.71 | 3.5 | below P2 floor (17) | below P2 floor (17) |
| 196 | [flat/94-0](paths/runs/check-v4/flat/recorded/flat/episodes/94-0.json) | reached | 4.55 | 0.446 | 1.249–1.575 | reached, evasion ? | 74.28 at 4.55 | 3.0 | below P2 floor (9) | below P2 floor (9) |
| 197 | [blue_mountains/94-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/94-0.json) | reached | 4.54 | 0.458 | 1.264–1.593 | reached, evasion ? | 74.32 at 4.54 | 1.6 | below P2 floor (6) | below P2 floor (6) |
| 198 | [flat/29-0](paths/runs/check-v4/flat/recorded/flat/episodes/29-0.json) | reached | 3.01 | 0.566 | 1.221–1.526 | reached, evasion ? | 75.47 at 2.70 | 0.5 | below P2 floor (9) | below P2 floor (9) |
| 199 | [blue_mountains/109-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/109-0.json) | timeout | 0.00 | 0.356 | 1.154–1.154 | evasion ? | 9.73 at 0.00 | 0.0 | the path needs at least two points (1) | the path needs at least two points (1) |
| 200 | [flat/110-0](paths/runs/check-v4/flat/recorded/flat/episodes/110-0.json) | crash_fw | 0.00 | 0.297 | 1.751–1.751 | evasion ? | 10.40 at 0.00 | 0.0 | the path needs at least two points (1) | the path needs at least two points (1) |
| 201 | [blue_mountains/82-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/82-0.json) | timeout | 1.73 | 0.359 | 1.133–1.136 | evasion ? | 23.28 at 0.00 | 4.1 | below P2 floor (19) | below P2 floor (19) |
| 202 | [blue_mountains/29-0](paths/runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/29-0.json) | timeout | 1.13 | 0.380 | 1.194–1.204 | evasion ? | 41.67 at 0.90 | 10.2 | below P2 floor (13) | below P2 floor (13) |

## Skipped episodes

- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/101-0` — fixed-wing finished outside the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/110-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/113-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/114-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/122-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/124-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/13-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/15-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/16-0` — fixed-wing finished outside the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/21-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/24-0` — fixed-wing finished outside the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/27-0` — fixed-wing finished outside the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/31-0` — fixed-wing finished outside the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/33-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/35-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/36-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/37-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/42-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/49-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/52-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/53-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/59-0` — fixed-wing finished outside the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/61-0` — fixed-wing finished outside the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/63-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/68-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/73-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/76-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/77-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/79-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/8-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/84-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/86-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/90-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/95-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/97-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/101-0` — fixed-wing finished outside the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/114-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/124-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/15-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/20-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/21-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/35-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/37-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/42-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/49-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/50-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/52-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/53-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/59-0` — fixed-wing finished outside the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/68-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/73-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/76-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/77-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/79-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/8-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/84-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/90-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/95-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/97-0` — fixed-wing never entered the horizontal room fence
- `runs/check-v4/flat/recorded/flat/episodes/98-0` — fixed-wing never entered the horizontal room fence
- `runs/close-search-v2/selected/episodes/01-blue_mountains-tagged` — fixed-wing never entered the horizontal room fence
