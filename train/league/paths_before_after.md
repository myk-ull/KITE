# Where the fixed-wing flies before and after RL

On the first decision after RL, the fixed-wing **asks for a steeper descent and a course off the marker bearing**. Before RL the fixed-wing reached the marker in **10 of 16** starts. After RL it reached in **0 of 16**. At the closest horizontal pass after RL, **11 of 16** flights were more than 7.5 m below the marker. Blue 2 passed within the marker's height band and 15.5 m to the side. Three starts overshot high, and Flat 0 ended at a tag while still 78.0 m away.

The fixed-wing generally makes **one pass and flies away**. The reconstructed Goal limiter softens the initial dive and turn, then delays the turn back. The limiter or the pilot's own vertical limit explains the shallow descent in the high passes. The no-go ring and fence govern the quad, and the fixed-wing terrain and load boundary terms charge reward. The quad keeps moving and generally starts by closing toward the fixed-wing in both conditions. [Goal limiter](../../fixedwing/goal_limiter.py#L22) · [Pilot](../../fixedwing/pilot.py#L202) · [Boundary terms](../../sim/rewards.py#L25)

The earlier checkpoint analysis traced the guidance failure to the first Adam step escaping the PPO KL check. Its saved Antioch probe measured 14.85 nats of joint KL against a 0.045 stop threshold, almost all in the Goal policy, and changing that policy alone degraded reaches with plain LQR. In these 16 pairs, the first raw Goals already differ from identical initial states. Both brains and the fixed-wing pilot configuration change across the pair, so later differences include policy and flight feedback. [Checkpoint analysis](residual_collapse.md)

![Closest approach for 16 starts and the horizontal and vertical components of the passes](paths_before_after/summary.png)

## Closest approach and where the flights finish

The recorded outcomes were **10 reaches, one tag, four quad no-go crossings and one timeout** before RL, and **one tag, three quad no-go crossings and 12 timeouts** after RL. Timeouts occur at **29.43 s on Blue Mountains** and **30.19 s on Flat**. The median closest 3D approach was **7.46 → 39.10 m**. The post-RL range was **16.77–77.98 m** against a **7.5 m** reach radius. Five flights got within 7.5 m horizontally after RL, and all five were outside the marker’s height band at that point. Full-replay closest approach improves in Flat 1 and Flat 5, where the baseline terminates earlier. At the earlier endpoint the post-RL fixed-wing is ahead by 19.9 m in Flat 1 and 1.9 m in Flat 5. [Episode logs](../../runs/prepost-paths/) · [Replay viewer](../../sim/replays/paths_before_after_rl.html)

Each plot includes both aircraft in top-down and side views, then the time traces for marker distance, aircraft separation, fixed-wing body-heading error, altitude, airspeed, load, bank, terrain clearance, velocities, and quad boundaries. The table gives each full replay's closest sampled 3D approach separately from the post-RL closest horizontal point. **Height** is signed relative to the marker. **Shared end** is the earlier terminal time of the pair.

| Start and plot | Before → after end (s) | Before 3D min (m @ s) | After 3D min (m @ s) | After XY min / height (m @ s) | 3D range at shared end (m) | After final range (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [blue-start0](paths_before_after/blue-start0.png) | reach 11.15 → timeout 29.43 | 7.39 @ 11.15 | 41.06 @ 9.30 | 16.5 / -37.6 @ 9.40 | 7.4 → 59.8 | 343.7 |
| [blue-start1](paths_before_after/blue-start1.png) | timeout 29.43 → timeout 29.43 | 40.40 @ 10.50 | 44.34 @ 10.10 | 2.3 / +44.4 @ 10.00 | 334.3 → 327.4 | 327.4 |
| [blue-start2](paths_before_after/blue-start2.png) | reach 6.79 → timeout 29.43 | 7.47 @ 6.79 | 16.77 @ 6.70 | 15.5 / -6.7 @ 6.80 | 7.5 → 16.8 | 335.1 |
| [blue-start3](paths_before_after/blue-start3.png) | reach 10.36 → quad no-go 18.16 | 7.47 @ 10.36 | 32.58 @ 9.40 | 27.4 / -17.7 @ 9.50 | 7.5 → 41.1 | 183.8 |
| [blue-start4](paths_before_after/blue-start4.png) | reach 11.74 → timeout 29.43 | 7.46 @ 11.74 | 41.82 @ 8.70 | 7.4 / -41.2 @ 8.70 | 7.5 → 82.0 | 339.9 |
| [blue-start5](paths_before_after/blue-start5.png) | quad no-go 19.11 → timeout 29.43 | 9.75 @ 10.40 | 31.38 @ 8.90 | 0.5 / -31.4 @ 8.90 | 158.6 → 179.8 | 291.5 |
| [blue-start6](paths_before_after/blue-start6.png) | reach 6.36 → timeout 29.43 | 7.36 @ 6.36 | 33.65 @ 6.10 | 14.9 / -30.2 @ 6.10 | 7.4 → 34.4 | 343.7 |
| [blue-start7](paths_before_after/blue-start7.png) | reach 10.34 → timeout 29.43 | 7.43 @ 10.34 | 43.18 @ 7.70 | 3.6 / -43.0 @ 7.70 | 7.4 → 80.0 | 341.3 |
| [flat-start0](paths_before_after/flat-start0.png) | reach 14.60 → tag 12.60 | 7.37 @ 14.60 | 77.98 @ 12.60 | 77.8 / +6.0 @ 12.60 | 38.9 → 78.0 | 78.0 |
| [flat-start1](paths_before_after/flat-start1.png) | tag 6.57 → timeout 30.19 | 88.36 @ 6.57 | 37.14 @ 8.70 | 34.8 / -13.3 @ 8.80 | 88.4 → 68.5 | 323.3 |
| [flat-start2](paths_before_after/flat-start2.png) | quad no-go 22.80 → timeout 30.19 | 23.77 @ 10.90 | 25.29 @ 11.00 | 8.9 / +23.7 @ 10.90 | 198.0 → 191.4 | 279.4 |
| [flat-start3](paths_before_after/flat-start3.png) | quad no-go 26.52 → quad no-go 28.10 | 19.44 @ 14.60 | 26.54 @ 16.50 | 17.9 / +19.6 @ 16.40 | 199.3 → 156.5 | 178.0 |
| [flat-start4](paths_before_after/flat-start4.png) | reach 11.01 → timeout 30.19 | 7.37 @ 11.01 | 43.28 @ 8.90 | 29.2 / -31.9 @ 8.90 | 7.4 → 64.4 | 323.9 |
| [flat-start5](paths_before_after/flat-start5.png) | quad no-go 3.48 → quad no-go 21.53 | 128.20 @ 3.48 | 45.50 @ 7.90 | 5.3 / -45.3 @ 7.80 | 128.2 → 126.3 | 270.1 |
| [flat-start6](paths_before_after/flat-start6.png) | reach 6.20 → timeout 30.19 | 7.41 @ 6.20 | 27.41 @ 6.10 | 15.6 / -22.7 @ 6.20 | 7.4 → 27.6 | 338.2 |
| [flat-start7](paths_before_after/flat-start7.png) | reach 10.82 → timeout 30.19 | 7.40 @ 10.82 | 43.01 @ 7.90 | 14.7 / -40.4 @ 7.90 | 7.4 → 84.1 | 338.8 |

## When the paths split

From identical initial states, the first post-RL Goal velocity differs by **2.57–7.49 m/s** in 3D. All 16 initial requests shift downward by **1.99–5.27 m/s** from before RL and point **2.9–29.0° clockwise** of the horizontal bearing to the marker. During the first 3 s, the median of the 16 per-flight median raw course errors rises from **1.4° to 21.9°**. The limited course error reaches **10.7°** and the median flown body-heading error rises from **2.9° to 7.1°**. Opening raw vertical velocity shifts from **−0.6 to −10.5 m/s**. The reconstructed limited velocity shifts from **−0.5 to −4.4 m/s**, and the measured vertical velocity shifts from **−0.4 to −3.6 m/s**. [Goal logging and timing](../../sim/logging.py#L75) · [Application order](../../sim/env.py#L295)

**Split** is the first sampled common time when fixed-wing positions are at least one reach radius apart. It occurs at **1.4–6.7 s**, with a median of **2.15 s**. The two offsets at that time are the horizontal gap and after-minus-before height. The velocities are per-flight medians over the first three seconds in **raw Goal / reconstructed limiter output / flown** order (m/s). The last column describes the difference visible in each pair.

| Start | Split time (s) and XY / height gap (m) | Before vertical velocity | After vertical velocity | Path change |
| --- | ---: | ---: | ---: | --- |
| blue-start0 | 1.6 with 1.3 / -7.4 | -2.3 / -2.3 / -2.4 | -14.7 / -14.4 / -11.6 | Early dive. The post-RL trace reaches marker height by 3.0 s, passes 37.6 m low, and sweeps away. Before RL it descends gradually into the sphere. |
| blue-start1 | 3.4 with 7.8 / -0.5 | -2.2 / -0.4 / -0.6 | -10.1 / -0.4 / -0.6 | Both overshoot high. The limited opening descent is about −0.4 m/s in both, despite a much steeper post-RL request. The split is lateral. The post-RL pass is 44.4 m high. |
| blue-start2 | 2.1 with 3.3 / -6.7 | -1.6 / -1.6 / -1.5 | -9.9 / -3.9 / -4.2 | The post-RL dive puts the fixed-wing near marker height around the pass, but its track misses laterally by 15.5 m. It turns away to 335 m. This is the closest post-RL run in 3D. |
| blue-start3 | 1.8 with 1.5 / -7.4 | -3.2 / -3.2 / -3.2 | -14.1 / -14.1 / -10.7 | An early dive makes the post-RL pass both lower and wider. The fixed-wing is already 184 m from the marker when the quad crosses its ring. |
| blue-start4 | 2.7 with 3.2 / -7.8 | +0.7 / +0.6 / 0.0 | -11.3 / -3.4 / -2.3 | The post-RL fixed-wing starts 1.5 m below the marker and dives further. It gets inside 7.5 m horizontally, 41.2 m beneath the marker. The terrain reward onset comes 18.2 s after that pass. |
| blue-start5 | 2.2 with 6.1 / -5.1 | +1.1 / +1.1 / +0.7 | -6.0 / -4.1 / -3.0 | Before RL it climbs a little and passes just under the sphere. After RL the split is both lateral and downward. It crosses almost directly below the marker, 31.4 m low. |
| blue-start6 | 1.4 with 2.2 / -7.5 | +0.6 / +0.6 / +0.7 | -6.2 / -3.7 / -4.1 | Before RL the fixed-wing climbs into reach. After RL the dive takes it 30.2 m below marker height at the pass, with a 14.9 m lateral miss. |
| blue-start7 | 1.6 with 1.5 / -8.3 | +0.9 / +0.9 / +0.6 | -10.8 / -10.4 / -9.4 | The post-RL dive passes almost under the marker, 43.0 m low. The closest terrain approach comes much later in the outbound leg. |
| flat-start0 | 4.2 with 7.8 / +0.5 | -0.6 / -0.6 / -0.4 | -6.8 / -5.3 / -0.4 | Post-RL altitude initially tracks the baseline while its route pulls sideways and makes slower progress. At 12.60 s the quad tags it 78.0 m from the marker. The baseline was 38.9 m away at the same time. |
| flat-start1 | 2.6 with 5.9 / -5.0 | -2.6 / -2.6 / -2.2 | -15.0 / -4.8 / -3.1 | The baseline ends at a tag before the marker. The post-RL fixed-wing flies lower and offset, gets past the earlier tag time, then misses by 34.8 m horizontally and 13.3 m vertically. |
| flat-start2 | 4.5 with 7.6 / 0.0 | -0.7 / -0.6 / -0.5 | -5.2 / -1.7 / -0.6 | Both overshoot about 24 m high. The post-RL path passes 8.9 m to the side, up from 1.7 m. Its requested descent is much steeper and its flown descent stays weak. |
| flat-start3 | 6.7 with 7.5 / +1.3 | -1.2 / -1.2 / -0.7 | -7.1 / -5.3 / -0.6 | Both hold high through the pass. The post-RL fixed-wing gets there 1.9 s later and misses 17.9 m horizontally versus 0.8 m. The quad crosses the ring in both. |
| flat-start4 | 2.7 with 3.9 / -6.6 | -0.9 / -0.9 / -1.1 | -12.4 / -3.9 / -2.6 | The early post-RL dive and lateral split produce a 29.2 m horizontal miss and a 31.9 m altitude deficit. The baseline reaches from a shallow descent. |
| flat-start5 | 1.5 with 2.3 / -8.3 | +0.3 / +0.3 / 0.0 | -13.5 / -13.4 / -11.9 | The baseline ends at a quad no-go crossing while still inbound. Before that point the post-RL fixed-wing has already dived below the baseline. Its later pass is 45.3 m low and the quad eventually crosses the ring again. |
| flat-start6 | 1.5 with 2.8 / -7.2 | -0.4 / -0.4 / -0.2 | -7.4 / -3.8 / -4.3 | The post-RL fixed-wing descends much faster than the baseline from the same launch. The pass moves about 8 m farther out horizontally and falls 22.7 m below the marker. |
| flat-start7 | 1.5 with 1.5 / -8.1 | 0.0 / 0.0 / -0.1 | -11.8 / -11.8 / -10.9 | Before RL the fixed-wing holds near marker height. After RL it dives early and flies a wider route, passing 40.4 m low and 14.7 m out. |

## Why it keeps going after the miss

- **The fixed-wing overshoots and departs.** Fifteen post-RL traces continue past their closest horizontal point. Each finishes at least 7.5 m farther from the marker than its closest 3D sample. From two seconds after the horizontal pass, the body heading is more than 90° from marker bearing on **91–100%** of samples in those traces. The post-RL tracks sweep at most **306°** in bearing around the marker, short of a full orbit. The broad bends in the top-down plots are outbound turns. The 12 timeout flights finish **279–344 m** from the marker.
- **The limiter delays the turn back.** The fixed-wing Goal limiter uses current course, sideslip, airspeed and the previous limited reference to bound the turn and flight-path change. It has no marker, fence or terrain input. From two seconds after the horizontal pass, the raw horizontal Goal has an inward component on at least two thirds of samples in **11 of 15** flights. The reconstructed limited reference points inward on **0–19%** of samples per flight, and the flown velocity on **0–9%**. Blue 0, for example, is **73% raw, 0% limited and 0% flown**. Raw requests can reverse after a miss much faster than the commanded and flown course can turn. Four baseline misses show the same outbound behavior after passing. [Goal limiter](../../fixedwing/goal_limiter.py#L56)
- **Shallow descents arise at two points in the control chain.** Blue 1 starts close to its reconstructed **15.3 m/s** operating floor, where the limiter leaves very little normal-load margin to start a descent. Its opening **−10.1 m/s** raw median becomes **−0.4 m/s** at the limiter and **−0.6 m/s** in flight. Flat 0, 2 and 3 still show more negative limited reference speeds than they fly. The local pilot's baseline control law caps its vertical reference in both directions using the deck's best climb rate. For those designs the reconstructed caps are **0.79, 0.70 and 0.78 m/s** and bind on **93%, 77% and 93%** of opening samples. Measured median descent is **0.4–0.6 m/s**, consistent with the pilot cap accounting for the gap downstream of the Goal limiter. [Load reserve](../../fixedwing/goal_limiter.py#L56) · [Pilot flight-path reference](../../fixedwing/pilot.py#L202)
- **The terrain and load terms are costs.** The fixed-wing's soft ground term starts inside its speed-dependent pull-up radius, and its soft load term starts below **−0.26 g** or above **2.40 g**. The sampled ground term is active in three post-RL runs, first at **26.9 s** (Blue 4), **25.7 s** (Blue 7) and **29.7 s** (Flat 1), well after their 7.7–8.8 s horizontal passes. Blue 7 gets as low as **0.8 m** above terrain late in the flight. The soft load term is active in nine post-RL runs according to the 100 Hz load extrema. All loads remain inside the **−1.52 to +3.80 g** structural envelope, with zero fixed-wing physical terminations. [Boundary terms](../../sim/rewards.py#L25) · [Reward charge](../../sim/rewards.py#L192) · [Termination rules](../../sim/rules.py#L50)
- **The misses occur at sustained airspeed.** The 32 replays report zero low-speed ticks below the **8 m/s** model grid. The post-RL fixed-wing flies **13.9–30.2 m/s** at closest horizontal approach, at least **1.87 times** its reconstructed level-flight stall speed at each pass. Across the full recorded paths, the median peak rises from **19.4 to 29.7 m/s**. [Speed grid](../../aerodeck/schema.py#L12) · [Deck stall-speed estimate](../../aerodeck/runtime/envelope.py#L322)

The per-flight table gives **sampled airspeed (m/s) / tick-level load (g) / sampled peak absolute bank (degrees) / tick-level minimum above terrain (m)**. Median peak bank is **14.7° before and 26.1° after**. The dotted line in the airspeed panels marks the reconstructed operating minimum. Terrain clearance uses local terrain height.

| Start | Before RL | After RL |
| --- | ---: | ---: |
| blue-start0 | 16.5–22.1 / +0.41 to +1.64 / 18.2 / 79.8 | 16.5–30.8 / -1.27 to +3.67 / 26.5 / 40.3 |
| blue-start1 | 15.3–23.0 / +0.67 to +1.60 / 18.4 / 5.9 | 15.3–23.1 / +0.57 to +1.34 / 18.6 / 66.4 |
| blue-start2 | 27.0–28.5 / +0.15 to +1.76 / 23.7 / 68.3 | 23.0–29.8 / -0.55 to +2.46 / 26.8 / 51.5 |
| blue-start3 | 16.8–25.6 / +0.44 to +2.16 / 21.9 / 65.0 | 16.8–29.8 / -0.79 to +3.45 / 26.2 / 40.3 |
| blue-start4 | 9.9–17.7 / +0.36 to +1.27 / 14.2 / 71.0 | 9.9–29.6 / -0.07 to +2.19 / 26.2 / 20.2 |
| blue-start5 | 17.7–19.4 / +0.85 to +1.16 / 14.6 / 80.4 | 16.9–22.7 / +0.73 to +1.33 / 17.5 / 48.1 |
| blue-start6 | 23.2–28.5 / +0.25 to +1.54 / 14.2 / 83.3 | 22.6–29.7 / -0.53 to +2.61 / 26.0 / 57.7 |
| blue-start7 | 17.3–19.1 / +0.40 to +1.31 / 14.2 / 88.3 | 17.9–30.1 / -0.16 to +2.28 / 27.0 / 0.8 |
| flat-start0 | 13.9–16.4 / +0.93 to +1.12 / 5.0 / 83.6 | 12.8–14.1 / +0.80 to +1.08 / 7.3 / 85.2 |
| flat-start1 | 10.0–23.2 / +0.63 to +2.09 / 17.4 / 66.9 | 10.0–30.8 / -0.78 to +3.14 / 27.0 / 22.9 |
| flat-start2 | 16.2–17.8 / +0.75 to +1.31 / 11.1 / 81.1 | 14.5–17.8 / +0.64 to +1.38 / 11.9 / 83.7 |
| flat-start3 | 14.0–17.0 / +0.84 to +1.38 / 9.7 / 76.2 | 13.8–16.8 / +0.58 to +1.42 / 9.6 / 78.8 |
| flat-start4 | 9.6–19.3 / +0.25 to +1.47 / 15.6 / 72.6 | 9.6–29.4 / -0.37 to +3.12 / 25.6 / 42.2 |
| flat-start5 | 17.1–17.5 / +0.57 to +1.32 / 14.8 / 89.8 | 17.2–30.4 / -0.31 to +3.36 / 27.2 / 44.4 |
| flat-start6 | 24.2–28.3 / +0.34 to +1.53 / 17.7 / 87.6 | 22.9–29.6 / -0.55 to +2.41 / 26.0 / 52.3 |
| flat-start7 | 16.5–18.2 / +0.21 to +1.40 / 13.5 / 88.6 | 17.1–30.2 / -0.28 to +2.90 / 26.4 / 49.3 |

## What the quad does

The quad moves in both conditions. The median per-flight median speed is **14.7 → 16.3 game m/s**. In the first three seconds, its velocity points toward the fixed-wing on a median **93% of samples before RL and 100% after** across starts. The quad's median displacement from launch at the shared end is **92.6 → 93.8 m**. Separation generally falls during the opening approach, then rises once the fixed-wing passes and departs. For example, on Blue 1 the quad's median speed after the fixed-wing's closest horizontal pass is **6.6 → 14.3 m/s**. Blue 6 and Flat 6 also show sustained post-RL quad movement as the fixed-wing departs. The 12 post-RL timeouts finish **188–427 m** apart. [Episode logs](../../runs/prepost-paths/)

The 40 m no-go ring and 100 m ceiling apply to the quad. It crosses the ring in **four baseline and three post-RL** episodes. The post-RL quad enters the soft radial reward zone in **11 of 16** starts, with a median **7.6%** of samples inside the zone per episode. Its smallest sampled clearance below the ceiling is **5.6 m**. The header's `guard_clamp_fraction` counts **quad** Goal changes, with a per-flight median of **96.6% → 83.2%**. The fixed-wing limiter has no clamp counter in these logs. [Quad guard](../../contracts/guard.py#L14) · [Quad clamp counter](../../sim/env.py#L310) · [Boundary terms](../../sim/rewards.py#L25)

Minimum separation is the 3D centre-distance minimum from the header monitor. The shared-end separation uses interpolated truth tracks at the earlier endpoint. Displacement is the maximum 3D distance the quad travels from its launch point, over each full replay. A negative ring gap means the quad crossed the ring.

| Start | Min separation (m) | Shared-end separation (m) | Median quad speed (m/s) | Max quad displacement (m) | After ring / ceiling min gap (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| blue-start0 | 16.3 → 8.3 | 57.8 → 113.6 | 16.5 → 14.6 | 116.6 → 105.2 | +21.60 / 8.6 |
| blue-start1 | 7.4 → 8.0 | 365.2 → 361.3 | 8.8 → 15.2 | 113.2 → 184.7 | +21.37 / 7.7 |
| blue-start2 | 68.0 → 69.6 | 68.0 → 80.3 | 17.2 → 16.1 | 95.4 → 126.9 | +15.37 / 22.8 |
| blue-start3 | 8.5 → 25.2 | 98.4 → 110.0 | 20.0 → 19.1 | 123.4 → 120.1 | -0.09 / 7.3 |
| blue-start4 | 60.8 → 28.6 | 63.0 → 29.0 | 12.7 → 14.3 | 105.7 → 146.6 | +9.91 / 9.9 |
| blue-start5 | 37.7 → 29.9 | 147.4 → 237.1 | 14.9 → 14.1 | 124.6 → 166.0 | +11.40 / 19.3 |
| blue-start6 | 63.3 → 45.5 | 63.3 → 66.5 | 9.4 → 17.8 | 46.2 → 218.7 | +13.54 / 6.1 |
| blue-start7 | 19.4 → 46.9 | 61.9 → 132.2 | 22.3 → 16.4 | 121.5 → 111.2 | +11.02 / 5.6 |
| flat-start0 | 11.8 → 5.7 | 31.3 → 5.7 | 17.2 → 19.6 | 124.8 → 130.4 | +21.75 / 10.1 |
| flat-start1 | 4.3 → 13.9 | 4.3 → 20.3 | 23.3 → 21.1 | 106.2 → 182.7 | +28.64 / 26.9 |
| flat-start2 | 49.7 → 68.4 | 200.5 → 284.5 | 12.5 → 13.1 | 154.0 → 186.9 | +20.02 / 19.2 |
| flat-start3 | 8.2 → 19.1 | 220.3 → 211.3 | 14.6 → 15.8 | 136.2 → 138.7 | -0.08 / 11.5 |
| flat-start4 | 64.4 → 52.1 | 64.4 → 64.0 | 13.5 → 14.8 | 102.2 → 134.0 | +6.19 / 9.9 |
| flat-start5 | 147.9 → 32.1 | 147.9 → 124.4 | 14.5 → 17.0 | 41.4 → 139.2 | -0.07 / 6.5 |
| flat-start6 | 64.2 → 45.4 | 64.2 → 60.1 | 10.0 → 17.5 | 43.0 → 218.9 | +12.84 / 6.0 |
| flat-start7 | 16.0 → 54.8 | 64.1 → 142.3 | 21.8 → 17.8 | 122.2 → 111.3 | +11.02 / 5.9 |

## Measurement and sources

- The 32 episode directories contain matched seeds, lane and episode IDs, airframes, initial aircraft position and velocity, and marker coordinates within each pair. BEFORE_RL uses deterministic BC copies and the LQR pilot. AFTER_RL uses deterministic league brains after ten updates and the league residual pilot. Header outcomes and terminal times agree with the event records and replay. The 64-start populations in `prepost.json` have a different denominator. [Episode logs](../../runs/prepost-paths/) · [Viewer loader](../../sim/tools/replay_viewer.py#L130)
- Positions and velocities use the truth `frame=game` streams in ENU metres and m/s. Times are nominal 10 Hz plus the terminal sample. 3D marker range is the Euclidean distance to marker truth. Heading error compares the logged attitude quaternion's forward axis to the horizontal marker bearing. Bank is body roll in the same attitude convention. Course comes from horizontal velocity. For the side view, horizontal positions are projected onto the initial fixed-wing launch radius, with the launch on the positive side. The reach sphere is shown in projection. The height difference band alone cannot establish reach. [Stream writer](../../sim/logging.py#L75) · [Body frames](../../fixedwing/body.py#L14) · [Terrain sampler](../../sim/world/terrain.py#L10)
- The fixed-wing logs contain raw Goals and truth. Each nonzero-timestamp Goal was applied over the interval ending at that time. I evaluated the local `limit_goal` against the once-per-decision logged **start-of-interval** state, initialized from the logged position and velocity and carried forward the previous limited Goal. The truth banks, designs, checkpoint digest, trust digest, density and configuration match the manifests. The local source bundle hash differs from the recorded bundle, so the limited curves and pilot reference caps are reconstructions. The flown curves, first raw decision, outcomes and clearance extrema come directly from the logs or their matching terrain asset. [Timing convention](../../sim/replay.py#L98) · [Fixed-wing Goal limiter](../../fixedwing/goal_limiter.py#L22) · [Monitor fields](../../sim/monitors.py#L31)
