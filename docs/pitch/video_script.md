# KITE: 3-minute video script (screen recording of `pitch/slides.html` + live views)

Record: serve the repo (`python3 -m http.server 8770` in the repo root), open `localhost:8770/pitch/slides.html`,
fullscreen (F), arrow keys to advance. Cut-ins: `sim/replays/paths_live.html` (filter Tagged / hit, play one),
`sim/replays/morph/index.html` or `sim/replays/codesign/index.html`, and the real Crazyflie + Tello footage.
Target ≈ 430 words spoken at ~150 wpm ≈ 2:50.

| Time | Screen | Voice-over |
|---|---|---|
| 0:00–0:15 | Slide 1 (KITE) | "Robots are designed body first, brain second. The hardware is frozen before any policy ever trains. KITE is a harness where AI evolves the aircraft's design and learns its control policy together." |
| 0:15–0:35 | Slides 2–5 | "Our testbed: a quad that catches a fixed-wing in flight, a recovery system so a plane needs no runway. The plane wants to reach a marker; the drone wants to touch it. A catch is real 3D contact, judged from simulator truth." |
| 0:35–1:05 | Slide 8: the core loop (let the animation run one cycle) | "Here's the loop. An airframe policy samples 47 geometry parameters. A learned aerodynamic surrogate turns each design into a full flight model in milliseconds, and flight gates reject anything unflyable. Then a PyTorch GPU sim plays twenty-four thousand games per map in parallel: a 6-DOF plane on its own aero deck against a quad modelled on the real Crazyflie controller. The outcomes train both brains with PPO, and push the airframe distribution with a policy gradient. Winners are re-checked against the reference aerodynamics." |
| 1:05–1:20 | Slides "AI model of aerodynamics" + "Thousands of games at once" | "The surrogate is about a hundred-thousand times faster than the physics solver, and on Antioch the sim runs around a hundred thousand flight decisions a second." |
| 1:20–1:55 | Slide "The bug that stopped learning" | "And it broke. Learning collapsed: the plane's success fell from fifty percent to almost zero. We traced it: PPO's KL guard only checked before the *next* step, so the first step was never checked, and it moved the policy three hundred times past its budget. We made every step provisional: measure it, roll it back and halve it if it's over. Now it holds and climbs." |
| 1:55–2:10 | Slide "Each side pushes the other" | "With that fixed, the league works: the plane learns to reach more, then the drone answers and its catch rate climbs to forty-three percent." |
| 2:10–2:35 | Slides "The airframe evolves", "Start vs evolved" + morph cut-in | "Inside the same loop the airframe evolves: new designs beat the starting ones. Honestly, with today's brains the differences between good tailless shapes are within noise. The flight envelope matters more than the exact shape, and that's exactly the kind of answer this harness is built to find." |
| 2:35–2:55 | DEMO slide + real drones footage | "Then we fly it. A chosen game is scaled down fifty times and flown on a real Crazyflie and Tello, with a half-metre safety guard, and the logs come back to the sim." |
| 2:55–3:00 | "What's next" | "Bodies and brains, trained together. Next: bumpers for robot soccer, fingers for grasping." |

Honesty notes for Q&A: counters on the core-loop slide are illustrative; designs inside RL are surrogate-screened
(truth-confirmed only after the check); the Tello replays the sim path open-loop; no physical contact on stage.
