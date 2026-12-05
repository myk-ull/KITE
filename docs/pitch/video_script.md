# KITE: 3-minute video script (matches the deck order, `pitch/slides.html`)

Record: in the repo root run `python3 -m http.server 8770`, open `localhost:8770/pitch/slides.html`, press F,
→ to advance. Let each animation play before speaking over the next slide. ≈ 420 words ≈ 2:50 at 150 wpm.
Optional cut-ins: `sim/replays/paths_live.html` (filter Tagged / hit, play one) on slide 6 or 10.

| Time | Slide | Voice-over |
|---|---|---|
| 0:00–0:10 | 1 · KITE | "This is KITE: a harness where AI evolves an aircraft's design and learns its flight policy at the same time." |
| 0:10–0:25 | 2 · The stack is fragmented | "Robotics is built in sequence. Hardware freezes the body, then ML trains a brain for whatever body it got. The pair is never optimised together." |
| 0:25–0:32 | 3 · Coshaping each other (the single loop) | "It should be one loop: software shapes the hardware, and the hardware shapes the software, at the same time. So why doesn't that exist?" |
| 0:32–0:52 | 4 · Why doesn't this exist already? | "Three things block it. Hardware isn't parameterised, so you can't search a CAD file. There's no data for new geometry: a physics solver takes about four seconds per design. And policies need millions of flights with a checkable outcome, plus a way back to real hardware." |
| 0:52–1:08 | 5 · What we built (let one Caught + one Reached play) | "So here's what we built. Two AIs: a plane trying to reach a target, and a drone trying to catch it. They train against each other over millions of games on a GPU, and the plane's body, its wings, is learned along with its brain. Then the drone's brain flies on a real Crazyflie." |
| 1:08–1:30 | 6 · The real loop (let it cycle once) | "Here's that loop for real. An airframe policy samples forty-seven geometry numbers. A learned surrogate turns each into a flight model, and gates reject unflyable designs. A GPU sim plays tens of thousands of games. The outcomes train both brains with PPO and push the airframe with a policy gradient. Winners are checked against the reference aerodynamics, and chosen games fly on real drones." |
| 1:30–1:42 | 7 · Ingredient 1: surrogate | "Ingredient one: the surrogate. Forty-seven numbers become a flight model in milliseconds, about a hundred-thousand times faster than the solver." |
| 1:42–1:57 | 8 · Ingredient 2: GPU sim + self-play | "Ingredient two: a GPU sim with self-play. It makes its own data: around a hundred thousand flight decisions a second, every scenario new, every win judged from simulator truth." |
| 1:57–2:15 | 9 · It broke — and how we fixed it | "And it broke. Learning collapsed to almost zero. One unchecked PPO step moved the policy three hundred and thirty times past its budget. We made every step provisional: measure it, roll it back, halve it. Now it holds." |
| 2:15–2:23 | 10 · Both co-adapt | "Then the league works: the plane learns, and the drone answers back." |
| 2:23–2:37 | 11 · The airframe evolves (tailless, round by round) | "And the tailless airframe evolves round by round inside the same loop. Honestly, today the shape differences are near noise. The flight envelope matters more, and that's the kind of answer this harness finds." |
| 2:37–2:52 | 12 · Ingredient 3: sim-to-real | "Ingredient three: sim to real. The same brain interface flies a real Crazyflie and Tello at one-fiftieth scale. Here's the real flight overlaid on the sim." |
| 2:52–3:00 | 13 · Live demo · what's next | "Bodies and brains, trained together. Next, the same loop for robot-soccer bumpers and gripper fingers." |

Honesty notes for Q&A: the core-loop counters are illustrative; in-RL airframes are surrogate-screened until the truth
check; the Tello replays a sim path open-loop; there is no physical contact on stage (0.5 m guard).
