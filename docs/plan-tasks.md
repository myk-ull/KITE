# plan-tasks.md: the full ordered task list (Sat 5 Dec, build 10:30–18:30)

The master list: every task, in order, with who owns it, what it depends on, what was agreed, and what "done" means.
Detail lives in the specs it links to; this page is the order and the agreements.

Repo layout and owners: [README](../README.md) · Specs: [plan-aerodeck.md](plan-aerodeck.md) (airframe surrogate) · [plan-tello.md](plan-tello.md) (Tello) ·
[plan-architecture.md](plan-architecture.md) (data flow, contracts; parts superseded, see section 2) ·
[aerodeck/REPORT.md](../aerodeck/REPORT.md) (overnight results) · `docs/intercept.md` on `origin/intercept/stage0`
(Ethan's Crazyflie-vs-Crazyflie game).

Status: **DONE** · **IN PROGRESS** · **TODO** · **DECIDE** (needs a decision before the task can start).

## 1. Ground rules (agreed)
1. **Claude orchestrates, Codex writes all code.** Claude writes specs and briefs, reviews every diff, runs the tests
   and judges the gates. Nobody hand-writes module code.
2. **No arbitrary caps.** Performance (speed, climb, turn, stall) emerges from the physics. Every bound names its
   source: physics, a real part's datasheet, a published standard, the aircraft class, or a real hardware limit.
3. **One owner per folder; lanes meet only through the shared contracts** (`contracts/`: messages, frames,
   `goal_guard()`). If a contract changes, it changes in the spec first.
4. **Sim and real build observations with the same code.** Sim-to-real lives only in the Crazyflie low level.
5. **Every run is logged in one schema** (sim and real), so Alloy can compare them.

## 2. Decision log

### Agreed
| # | Decision | Notes |
|---|---|---|
| A1 | **Full 6-DOF fixed-wing sim** | Supersedes `plan-architecture.md` D1 (3-DOF). The aerodeck runtime already has a reference 6-DOF (`aerodeck/runtime/dynamics.py`, `sim.py`) |
| A2 | **Airframes come from the aerodeck surrogate** | Design vector → full deck (static, rate, control tables + exact mass, inertia, powertrain) → trim, linearisation, LQR gains, flyability labels, on the GPU. Built overnight (v0, see section 3) |
| A3 | **RL samples airframes only inside the trust region** | `deck.trusted` (spec §8.4): untrusted designs are resampled at reset |
| A4 | **The fixed-wing policy flies control surfaces + throttle** | The per-design LQR gains in the deck are its teacher's inner loop |
| A5 | **The Crazyflie low level stays MLP #2, unchanged** | A brain on top outputs Goals (position + velocity); `goal_guard()` clamps them. Goal velocity ≤ 0.5 m/s room: MLP #2's trained limit, a real-hardware bound |
| A6 | **The Tello flies a scripted path from the sim, open loop, and reports `TelloTrack`** | Translation layer on the laptop, one direction only (Tello → room frame → Crazyflie's target). `plan-tello.md` |
| A7 | **Training on GPU in PyTorch**: Antioch RTX Pro (without Isaac Sim) and aether's 3090 | numpy never in the training loop; skysim is reference only |
| A8 | **Teacher first, then RL with a verifiable outcome, then evals run asynchronously** | Checkpoints and eval results synced back to the laptop |
| A9 | **Alloy is the sim-to-real tool** | Sim and real runs uploaded in the same schema |
| A10 | **No attacker speed cap** | `plan-architecture.md` D6 dropped (rule 2) |
| A11 | **Self-play is the plan of record, not a stretch: it is the edge** | Supersedes `plan-architecture.md` D7. Section 4a |

### Agreed Sat morning (P1–P5)
| # | Decision | Agreed |
|---|---|---|
| P1 | Engagement scale | Train the full engagement at real scale; in the sim, the quad is the Crazyflie + MLP #2 response scaled ×50 in length, ×1 in time (25 m/s). On stage, the room shows the final ~170 m at 1:50 |
| P2 | Framing and game rules | You want away from defence framing. Neutral roles: **fixed-wing** (reaches a marker) and **quad** (tags the fixed-wing first). Rules from the review stay as proposals: tag = 25 m horizontal (0.5 m room); reach = 7.5 m horizontal; a no-go zone round the marker for the quad (stops it parking there); height bands Tello ≥ 1.3 m, Crazyflie ≤ 1.0 m room |
| P3 | Brain | Same architecture both sides; 10 Hz; context 32 ticks; GRU first, transformer if the GRU learns. Ablate memory, context, rate |
| P4 | Team split | Ethan: Crazyflie · Teammate A: Tello + choreography + first-pass market research · Teammate B: sim + training (critical path) · Michael: structure, aerodeck follow-ups, pitch |
| P5 | Co-design loop | Outer loop (CMA-ES or MAP-Elites) over design vectors inside the trust region; fitness from the game; shortlist confirmed with truth decks |

### Proposed, needs a yes
| # | Decision | Proposal |
|---|---|---|
| P6 | **Self-play happens at the brain level; the low levels are frozen** | Both sides are two-tier and match: brain at 10 Hz outputs Goals; low level turns Goals into actuation. Quad low level = MLP #2 (sim: `cf_model`). Fixed-wing low level = a surface + throttle MLP trained separately to track Goals (imitating each airframe's LQR, then RL on tracking), then frozen. Self-play then searches strategy, not flying skill, which is what makes it fit in an afternoon |

## 3. What already exists (start of day)
| Piece | Status | Where |
|---|---|---|
| aerodeck v0: grammar, analytic mass + powertrain, real-parts catalogue, AeroBuildup generator, 3 anchors | **DONE** | `aerodeck/`, branch `aerodeck/v0` (local only) |
| Dataset `bulk1`: 90,112 designs | **DONE** | aether `~/cfsim-aerodeck/data/bulk1` |
| Surrogate: 5-member ensemble, log-drag head (v2) | **DONE** | aether `production-drag.pt` |
| Runtime: `DeckBuilder.build` (138 ms for 4,096 on the 3090; target 100 ms), trim, LQR, labels | **DONE, close to target** | `aerodeck/runtime` |
| Profiles of 190k designs (labels, descriptors, uncertainty); top designs checked with truth | **DONE** | aether `~/cfsim-aerodeck/data/profiles` |
| Trust region (spec §8.4) | **IN PROGRESS** (uncommitted `aerodeck/runtime/trust.py`) | |
| Crazyflie-vs-Crazyflie game, observations, replay viewer (Ethan) | **DONE** | `origin/intercept/stage0` |
| Crazyflie drift tests: 0.7 m moves landed up to 164 cm | **Open problem** | commits `f805de2`…`64a6fd7` |
| Airframe canary (prototype) | **Superseded** by aerodeck | `intercept/airframe/` |

Known aerodeck limits that matter for RL (REPORT.md): accuracy fails some pre-registered bars (Cmα sign 98.4 % vs
99 %, neutral point p95 25.7 % MAC on all designs, 6.5 % on trimmable ones); canards extrapolate badly; generator
vs reality: control power 2–4× high, CD0 2–3× low, Clβ of swept flying wings far too small; speed grid tops at
32 m/s (max level speed censored for 26 %). Only 3 % of random designs pass tier 1, almost all conventional.

## 4. Tasks, in order

### Phase 0: setup and contracts (by 11:30). Everything else waits on 0.2.
| ID | Task | Owner | Depends on | Done when | Status |
|---|---|---|---|---|---|
| 0.1 | **Repo hygiene**: commit or park the in-flight aerodeck changes; put the plan docs on one branch; decide whether to push `aerodeck/v0` | Michael (Claude) | | every lane pulls one branch | **DECIDE** |
| 0.2 | **Freeze contracts v0**: `Track`, `Goal`, `Static` (with the design vector), `Token`, `Outcome`; `frames.py` (room ↔ game ×50, each drone's takeoff frame); `goal_guard()`; `CONTRACT_VERSION`. Neutral role names | Michael → Codex | P1, P2 | stubs import and run in every lane | **TODO** |
| 0.3 | **Room**: measure it, set `RoomConfig`, tape origin + axes + both takeoff marks, lay the mat | Ethan + Teammate A | | positions written into `frames.py` config | **TODO** |
| 0.4 | **Compute**: Antioch login, `antioch init`, GPU smoke test once unlocked; check files come back; aether reachable | Teammate B | | a PyTorch job runs on each GPU and its output reaches the laptop | **TODO** |
| 0.5 | **Kit**: Tello bought, all batteries charged, prop guards on | Teammate A | | | **TODO** |

### Lane E: Crazyflie (Ethan)
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| E0 | **Fix the Flow-deck scale error** (drone travelled ~2.2× what it measured) | 0.3 | taped moves match the estimate; error reported | **TODO, first** |
| E1 | **First real MLP #2 flight**: follow a scripted moving target | E0 | flight log + error vs target | **TODO** |
| E2 | **Fit `cf_model`**: Goal → response, outputs truth and the drone's estimate; from cfsim rollouts, then checked on real logs | E1, E4 | model file + sim-vs-real error report | **TODO** |
| E3 | **Bridge, Crazyflie side**: self Track from the runner's logs; non-blocking target function with extrapolation; `goal_guard()`; takeoff-frame transform; brain in its own thread | 0.2 | runs against a fake `TelloTrack` | **TODO** |
| E4 | **Datalog**: `flight.npz` → Parquet, uploads to Alloy, sim and real in one schema | | one real and one sim run compared in Alloy | **TODO** |
| E5 | **Integration with the Tello** (test T9): Crazyflie follows `TelloTrack` in its height band | E1, E3, T-lane T7 | gate **G2** | **TODO** |
| E6 | **Live run** with the trained brain; kill switches rehearsed | E5, S8 | gate **G5** | **TODO** |

### Lane T: Tello (Teammate A), spec `plan-tello.md`
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| T0 | Network (Tello Wi-Fi + internet route), one laptop process for both drones | 0.5 | both links up together | **TODO** |
| T1–T4 | State stream, hover drift, velocity units, axis signs | T0, 0.3 | numbers reported in `plan-tello.md` | **TODO** |
| T5–T6 | Fly a line and a curved path from a real sim flight, two methods; pick one | T4 | error vs plan, video | **TODO** |
| T7 | `TelloTrack` published live and logged | 0.2, T5 | consumer plots it; lag measured | **TODO** |
| T8 | Command-loss behaviour | T1 | observed and written down | **TODO** |
| T9 | = E5, with Ethan | T7, E3 | gate **G2** | **TODO** |
| T10 | First pass of market research (while waiting for S8) | | notes for 9.1 | **TODO** |
| T11 | **Choreograph the chosen scenario**: scale ÷50, lead-in, rehearse | S8 | 3 clean rehearsals | **TODO** |

### Lane S: sim + training (Teammate B), the critical path
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| S1 | **Game environment on GPU**: batched PyTorch; fixed-wing = aerodeck `DeckBuilder` + 6-DOF, designs sampled inside the trust region; quad = `cf_model` stub (first-order lag + estimate error) until E2; outcome from truth only; Ethan's stage-0 game rules reused where they fit | 0.2, 0.4, aerodeck runtime | episodes run end to end; throughput measured on both GPUs | **TODO** |
| S2 | **Observation builder** (`policy/`): game state or real tracks → brain tokens; no radar corruption (dropped Sat morning); the same function runs in sim and on stage | 0.2 | same function used in sim and in E3 | **TODO** |
| S3 | **Teachers**: fixed-wing = guidance outer loop + per-design LQR inner loop (new code, not skysim's autopilot); quad = lead pursuit on Goals. Both read observations through S2 | S1, S2 | each side wins 30–70 % (balance from start geometry only, rule 2) → gate **G1** | **TODO** |
| S4 | **Rewards and anti-exploit checks**: outcome from truth; no-go zone; height bands; random start side; fixed-wing foul = stall near the ground or leaving the box; truth-vs-estimate disagreement logged | S1 | written in the env, tested | **TODO** |
| S5 | **Async eval worker + checkpoint sync**: frozen suite (fixed seeds, held-out designs) → `evals.jsonl`; best checkpoint promoted by a pre-registered metric; copied to the laptop | S1 | runs beside training without blocking it | **TODO** |
| S3b | **Fixed-wing low level** (P6): surface + throttle MLP that tracks Goals across the trusted, tier-1 airframes; imitate each airframe's LQR, then RL on tracking error; frozen afterwards | S1 | tracks Goals on held-out airframes about as well as the LQR | **TODO** |
| S6 | **Imitation (BC only; DAgger if time)** of both brains from the teachers: the self-play warm start | S3, M2 | within a few % of each teacher's win rate (bar written before training) → gate **G3** by ~13:15 | **TODO** |
| S7 | **Self-play league (the edge, section 4a)**: runs on the Antioch GPU from G3 to ~17:00 | S5, S6, S7a, S7b | anchor-panel curves rise (section 4a) | **TODO** |
| S7a | **League infrastructure**: checkpoint snapshots into an opponent pool; prioritised opponent sampling (favour opponents the learner loses to); teachers and BC brains kept in the pool permanently | S5 | a learner trains against a mixed pool without blocking | **TODO** |
| S7b | **Anchor panel**: fixed evaluation opponents (both teachers, both BC brains, early checkpoints), held-out airframes; rating across all checkpoints; this is the nines chart | S5 | panel runs automatically on every promoted checkpoint | **TODO** |
| S8 | **Pick the scenario**: best episode from the league exported as a trajectory file (game frame) for T11 and the screen | S7 | file + replay → gate **G4** | **TODO** |

### Lane M: structure, airframes, pitch (Michael, with Claude + Codex)
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| M1 | Contracts = task 0.2 | P1, P2 | | **TODO** |
| M2 | **Brain structure**: tokens (self Track, other Track, marker, time left, last Goal, design vector for the fixed-wing), context, rate, heads; ablation plan (memory, context, rate) | 0.2 | spec handed to Teammate B by 11:30 | **TODO** |
| M3 | **aerodeck follow-ups for RL**: finish and commit the trust region; add battery fit and balance to tier 1 (REPORT recommendation); decide whether to extend the 32 m/s speed grid; build time (138 → 100 ms) only if it limits training | | `deck.trusted` calibrated and committed | **IN PROGRESS** |
| M4 | **Co-design inside the league** (P5): the fixed-wing side is a (brain, design distribution) pair; the outer loop moves the distribution toward airframes that win against the current pool; winners confirmed with truth decks (≈ 35 s per 150 designs on aether) | S7a, M3 | design distribution moves during self-play; winners confirmed | **TODO** |
| M5 | **Gallery for the screen**: evolved airframes vs seeds (the geometry gallery exists) | M4 | | **TODO** |

### 4a. Self-play: how it stays the edge and does not collapse
1. **Strategy only.** Self-play trains the two brains (10 Hz Goals). Both low levels are frozen (P6), so the league
   searches tactics, not how to fly.
2. **Start competent.** Both brains start from their BC copies of the teachers; random brains against random brains
   would spend the afternoon learning to fly at each other.
3. **A league, not a mirror.** Opponents are drawn from a pool of past checkpoints plus the teachers and BC brains,
   favouring those the learner still loses to. This prevents forgetting and strategy cycling.
4. **Progress is measured against fixed anchors, never against the current opponent.** Self-play win rate hovers
   near 50 % by construction and proves nothing; the anchor panel (S7b) is the evidence.
5. **The airframe co-evolves inside the league** (M4): the fixed-wing side adapts its design to the current quad.
   That joins the two edges: an airframe and policy shaped together by an adapting opponent.
6. **Guard against exploits harder than usual**: a league finds simulator bugs fast. Outcome from truth only;
   airframes only from the trusted, tier-1 region (the surrogate is optimistic outside it, and the generator's
   control power is already 2–4× above published data); quad Goals through `goal_guard()` so it cannot use
   speeds the real drone never trained on; replays spot-checked every eval round; league winners re-flown on truth
   decks.
7. **Reward**: terminal win/loss judged from truth (the verifiable part), plus bounded potential-based shaping that
   fades out (reward table: `plan-intercept.md` steps 7–9).

**Compute budget.** The aerodeck reference 6-DOF RK4 step takes 7.5 ms for 4,096 airframes on the 3090
(`aerodeck/validate/reports/production_v2/perf.md`): about 550k fixed-wing steps per second, or about 90 sixty-second
episodes per second before brain inference and learning updates. A rough estimate of 100–300k episodes per hour
leaves a few hundred thousand to a million league episodes if self-play starts by ~13:15. Measure it in S1. Two
facts from the same report shape sampling: only 427 of 12,288 trim points in a random global batch met tolerance, so
airframes must come from the tier-1, trusted bank (2,468 tier-1 passes among 190k profiled designs), not uniform
samples. Antioch's GPU runs the league; aether runs the anchor panel and truth confirmations.

### Phase 9: pitch (from mid-afternoon)
| ID | Task | Owner | Depends on | Status |
|---|---|---|---|---|
| 9.1 | Decide the framing (P2) and the claim; market research with sources for every number | Michael, using T10 | | **DECIDE** |
| 9.2 | Deck: the airframe surrogate (design → flight model in milliseconds), the learning loop, the live demo, honest limits | Michael | 9.1 | **TODO** |
| 9.3 | Backup video of a successful live run; code freeze 17:30 | all | G5 | **TODO** |

## 5. Gates (where the lanes meet)
| Gate | Time | Must be true |
|---|---|---|
| G0 | 11:30 | contracts frozen; every lane runs against stubs |
| G1 | ~12:30 | both teachers play full games on the GPU; each side wins 30–70 % |
| G2 | ~13:30 | the real Crazyflie follows the real Tello in its height band |
| G3 | ~13:15 | BC brains match their teachers; fixed-wing low level frozen; **self-play starts** (fitted `cf_model` swapped in when E2 lands) |
| G3b | ~15:00 | anchor-panel curves rising; first co-design moves |
| G4 | ~16:30 | scenario picked from the league; nines chart; co-designed airframes on screen |
| G5 | ~17:00 | the live run works; freeze 17:30; backup video recorded |

## 6. Fallbacks, in order
Self-play is protected, not dropped: cut these first.
1. No transformer: the league runs GRU brains.
2. No co-design inside the league: the league runs on a fixed set of hand-picked tier-1 airframes (confirmed with
   truth); co-design scores airframes against the final league brains afterwards.
3. No fixed-wing RL low level: the per-airframe LQR tracks Goals directly.
4. No live Tello: the fixed-wing on screen against the real Crazyflie.
5. Last resort, if the anchor panel shows no gain by 16:00: the BC brains fly the demo and the league curves are
   shown honestly.
