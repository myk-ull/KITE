# KITE: 3-minute video script (matches the 10-slide deck, `pitch/slides.html`)

Record: in the repo root run `python3 -m http.server 8770`, open `localhost:8770/pitch/slides.html`, press F,
→ to advance. Let each animation play before speaking over the next slide. ≈ 420 words ≈ 2:50 at 150 wpm.
Optional cut-ins: `sim/replays/paths_live.html` (filter Tagged / hit, play one) on slide 6 or 10.

| Time | Slide | Voice-over |
|---|---|---|
| 0:00–0:12 | 1 · KITE | "This is KITE: a harness where AI evolves an aircraft's design and learns its flight policy at the same time." |
| 0:12–0:30 | 2 · The stack is fragmented | "Robotics is built in sequence. Hardware freezes the body, then ML trains a brain for whatever body it got. Each side is optimised assuming the other is fixed, so the pair is never optimised together." |
| 0:30–0:55 | 3 · Why doesn't this exist already? | "Three things block it. One: hardware isn't parameterised. A CAD file isn't something you can search. Two: there's no data for new geometry. You can't build ten thousand airframes, and a physics solver takes about four seconds per design. Three: policies need millions of flights with a checkable outcome, and a way back to real hardware." |
| 0:55–1:25 | 4 · The missing piece: one loop (let it cycle once) | "So we built the loop. An airframe policy samples forty-seven geometry numbers. A learned surrogate turns each into a full aerodynamic model, and flight gates reject anything unflyable. A GPU sim plays tens of thousands of games: a plane on its own aero model against a drone modelled on the real Crazyflie controller. The outcomes train both brains with PPO and push the airframe with a policy gradient. Winners get checked against the reference aerodynamics, and chosen games fly on real drones." |
| 1:25–1:40 | 5 · Ingredient 1: surrogate | "Ingredient one: the surrogate. Forty-seven numbers become a flight model in milliseconds, about a hundred-thousand times faster than the solver." |
| 1:40–1:55 | 6 · Ingredient 2: GPU sim + self-play | "Ingredient two: a GPU sim with self-play. It makes its own data: around a hundred thousand flight decisions a second, every scenario new, every win judged from simulator truth, either real 3D contact or reaching the target." |
| 1:55–2:15 | 7 · It broke, and how we fixed it | "And it broke. Learning collapsed to almost zero. One unchecked PPO step moved the policy three hundred and thirty times past its budget. We made every step provisional: measure it, roll it back, halve it. Now it holds." |
| 2:15–2:25 | 8a · Both co-adapt | "Then the league works: the plane learns, and the drone answers back." |
| 2:25–2:38 | 8b · The airframe evolves | "And the airframe evolves inside the same loop. Honestly, today the shape differences are near noise. The flight envelope matters more, and that's the kind of answer this harness finds." |
| 2:38–2:52 | 9 · Ingredient 3: sim-to-real | "Ingredient three: sim to real. The same brain interface flies a real Crazyflie and Tello at one-fiftieth scale. Here's the real flight overlaid on the sim." |
| 2:52–3:00 | 10 · Live demo · what's next | "Bodies and brains, trained together. Next, the same loop for robot-soccer bumpers and gripper fingers." |

Honesty notes for Q&A: the core-loop counters are illustrative; in-RL airframes are surrogate-screened until the truth
check; the Tello replays a sim path open-loop; there is no physical contact on stage (0.5 m guard).
