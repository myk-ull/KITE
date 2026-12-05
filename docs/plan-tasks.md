# plan-tasks.md: decisions, status and the ordered task list (Sat 5 Dec, build 10:30–18:30)

The master page: what was decided, what exists, and every remaining task in order. Detail lives in the specs; this
page is the order and the agreements. Index of all docs: [README.md](README.md). How agents work: [AGENTS.md](../AGENTS.md).

Status: **DONE** · **IN PROGRESS** · **TODO** · **DECIDE** (needs a decision first) · **DEFERRED**.

## 1. Ground rules (agreed; full text in AGENTS.md)
1. **Claude orchestrates, Codex writes all code.** Claude writes specs and briefs, reviews, commits and judges gates.
2. **No arbitrary caps.** Performance emerges from the physics; every bound names its source (physics, a datasheet,
   a published standard, the aircraft class, a real hardware limit, or a decision recorded here). No source → `OPEN`.
3. **Neutral framing.** "The fixed-wing" reaches the marker; "the quad" tags the fixed-wing.
4. **One owner per folder; folders meet only through `contracts/` and each other's `api.py`.**
5. **Sim and real build observations with the same code.** Sim-to-real lives only in the quad's low level.
6. **GPU training stack is PyTorch** (Antioch RTX Pro 6000, aether RTX 3090). No numpy, numba or per-env Python loops in
   `reset`/`step`.
7. **No tests during the hackathon** (user); running code end to end once to show it works is fine.
8. **Everything needed to reproduce goes in git** (terrain, deployed surrogate checkpoint, design banks).

## 2. Decision log

### Agreed
| # | Decision | Where |
|---|---|---|
| A1 | Full 6-DOF fixed-wing | plan-sim §6 |
| A2 | Airframes come from the aerodeck surrogate (design vector → full flight model on the GPU) | plan-aerodeck |
| A3 | Only trusted, flyable (tier-1) airframes are flown | plan-aerodeck §8.4, plan-sim §6.1 |
| A5 | The real quad's low level stays MLP #2, unchanged; Goals pass `goal_guard()` (0.5 m/s room: MLP #2's trained limit) | plan-quad |
| A6 | The Tello flies a scripted path from the sim, open loop, and reports `TelloTrack`; translation on the laptop, one direction | plan-tello |
| A7 | Training in PyTorch on Antioch's RTX Pro 6000 and aether's 3090; no Isaac Sim | AGENTS.md |
| A8 | Teacher first, then RL with an outcome judged on truth, evals run asynchronously | §5 |
| A9 | Alloy is the sim-to-real comparison tool; sim and real logs share one schema | `contracts/log_schema.py` |
| A10 | No fixed-wing speed cap | rule 2 |
| A11 | **Self-play is the plan of record: it is the edge** | §5 |
| A12 | No radar or sensor corruption | plan-sim §10.5 |
| P1 | Full engagement at real scale; room ↔ game ×50 in length, ×1 in time | plan-sim §8 |
| P2 | Rules: tag 25 m horizontal (0.5 m room), reach 7.5 m horizontal, no-go zone round the marker for the quad, height bands (Tello ≥ 1.3 m, Crazyflie ≤ 1.0 m room) | plan-sim §10 |
| P3 | Same brain architecture both sides, 10 Hz; GRU first, transformer if the GRU learns; ablate memory, context, rate | §4 policy lane |
| P5 | Co-design: outer loop over design vectors inside the trust region; fitness from the game; winners confirmed with truth decks | §4 train lane |
| P6 | **Both sides are two-tier: a 10 Hz brain outputs Goals (position + velocity); a frozen low level flies them.** Self-play trains the brains only | plan-sim §9 (the sim is built on it) **Amended (user, 13:00): the fixed-wing low level is LQR + a learned residual δ (plan-sim §6.7), trained by the adversarial reward after G3; δ = 0 falls back to the LQR.** |
| S1–S19 | Simulator decisions; user-decided: S2 terrain = Blue Mountains (GLO-30), S6 episode ends on leaving the model's grid, S7 crash at limit load +3.8 g / −1.52 g, S12 reproducible data in git | plan-sim §0, §15 |
| Q1 | Quad model = hybrid: MLP #2 ported exactly to PyTorch + reduced 100 Hz plant fitted from cfsim + ported Flow-deck estimate model with the real scale error | plan-quad §5 (other calls Q2–Q10: plan-quad §8) |

### Proposed, needs a yes
| # | Decision | Proposal |
|---|---|---|
| P7 | Fixed-wing pilot that flies every airframe | Pilot = that airframe's own LQR (exact, from its deck) + an MLP correction conditioned on the airframe (design vector + deck numbers: mass, inertia, control power, trim speed). Trained across the whole trusted bank, never one airframe; judged on held-out airframes against plain LQR. Zero correction = plain LQR, the fallback |

### Superseded
P4 (four-person split): the team is six; lanes are assigned later. `plan-architecture.md` (3-DOF, old framing) is
kept for history only; what still holds from it is listed at its top.

## 3. Status (Sat midday)
| Piece | Status | Where |
|---|---|---|
| aerodeck: surrogate, GPU runtime (trim, LQR, labels), trust region, all-layout checkpoint | **DONE** | `aerodeck/`, `aerodeck/checkpoints/` |
| Design bank v0: 32,714 airframes at site density, 41,517 at sea level, all six layouts | **DONE** | `fixedwing/bank/` |
| Bank checked against full aerodynamics (truth-confirmed bank) | **IN PROGRESS** | `fixedwing/bank/truth.py` |
| Airframe gallery: 16 airframes, PNG + 3D viewer | **DONE** | `aerodeck/validate/reports/bank_gallery/` |
| Terrain: Blue Mountains (GLO-30, 30 m) + flat fallback, GPU heightmap | **DONE** | `sim/terrain/` |
| **Sim core v0**: `GameEnv`, 100 Hz physics, 10 Hz Goals, fixed-wing 6-DOF + LQR pilot + limits, quad stub, auto-reset, logs, replays | **DONE** | `sim/`, `fixedwing/`, `quadcopter/stub.py` |
| Sim speed on the 3090: 2,761 sim-seconds per wall-second at 4,096 envs; 11,001 at 16,384 (110k brain decisions/s) | **Measured** | `sim/README.md` |
| Contracts: draft messages, frames, `goal_guard()`, log schema | **Draft** | `contracts/` |
| Sim rewards and play-restricting rules (bands, no-go zone, fouls) | **DEFERRED** from v0 | plan-sim §0, §10 |
| Antioch: CLI, sign-in, setup notes | **DONE**; first GPU run **IN PROGRESS** (sim session) | `AGENTS.md` |
| Quad model: MLP #1/#2 in PyTorch (exact match to cfsim, max diff 0.0007°) | **DONE** | branch `michael/quad-plan` |
| Quad model: data generator, plant + estimate model, fit, validation | **IN PROGRESS** (jobs J2, J4; then J5, J6) | plan-quad §7 |
| Flight card for MLP #2 on the real drone | **DONE**; Ethan flying, logs not pushed yet | `docs/flight-card-mlp2.md` |
| Policy: observations, brains, teachers | **TODO: next** | §4 policy lane |
| Training: league, evals, co-design | **TODO** | §4 train lane |
| Tello | **TODO** | plan-tello |

Known aerodeck limits that matter for RL (`aerodeck/REPORT.md`): some pre-registered accuracy bars missed; canards
extrapolate badly; generator vs published data: control power 2–4× high, CD0 2–3× low, Clβ of swept flying wings far
too small; only ~3 % of random designs pass tier 1, so airframes come from the bank, not uniform samples.

## 4. Remaining tasks, in order

### Lane: contracts (first; everything codes against them)
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| C1 | **Freeze contracts v0** from the draft: `Goal`, `Track`, `Static` (with the design vector), `Outcome`, frames (room ↔ game ×50; each drone's takeoff frame), `goal_guard()`, log schema, `CONTRACT_VERSION` | policy lane PL1 (the Goal and observation needs) | the sim, quad model and bridge all import it | **TODO** |

### Lane: low levels (frozen before any brain is trained)
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| L1 | **Fixed-wing pilot** (P7): LQR baseline exists in the sim; add the airframe-conditioned MLP correction, trained across the bank | P7 | follows Goals on held-out airframes at least as well as LQR; frozen | **DECIDE** (P7) |
| L2 | **Quad model** (Q1, plan-quad J1–J9): plant + estimate model, fit, assembled `FittedQuad`, validation against cfsim then real logs | J2, J4, real logs | passes plan-quad §6 bars; swapped in for the stub; frozen | **IN PROGRESS** |

### Lane: simulator
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| SM1 | Rewards + play-restricting rules as config (plan-sim §10.2, §10.4): bands, no-go zone, fouls, terminal + fading shaping | C1 | episodes return rewards; rules switchable in config | **TODO** |
| SM2 | Swap in L1 and L2 behind the existing interfaces | L1, L2 | same API, new low levels | **TODO** |
| SM3 | **Freeze**: `SIM_VERSION` tag; recorded golden episodes later (plan-sim §13; no tests during the hackathon) | SM1, SM2 | training pins this version | **TODO** |

### Lane: policy (the next design job)
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| PL1 | **Policy and architecture spec** (`docs/plan-policy.md`): what each side sees (plan-sim §10.5 views → tokens), Goal parameterisation and how it meets `goal_guard()`, brain architecture (GRU, transformer: P3), memory and context, conditioning the fixed-wing brain on its airframe, teachers, checkpoint format, stage inference (10 Hz, own thread), ablation plan | this page §2, §5; plan-sim §5, §9–§11; `contracts/`; `quadcopter/api.py`; `fixedwing/pilot.py` | spec agreed | **TODO: next** |
| PL2 | Observation builder (one function, sim and stage) | PL1, C1 | used by the sim side and the real bridge | **TODO** |
| PL3 | Teachers: quad lead pursuit; fixed-wing guidance to the marker with evasion. Both fly through the frozen low levels | PL1, SM2 | each side wins 30–70 %, balanced by start geometry only (gate G1) | **TODO** |
| PL4 | Brains: GRU and transformer behind one interface | PL1 | both run in the sim at 10 Hz | **TODO** |

### Lane: training
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| TR1 | Antioch GPU run of the sim + checkpoint and eval sync to the laptops | Antioch setup | a job runs on the RTX Pro 6000 and its outputs come back | **IN PROGRESS** |
| TR2 | Async eval worker + **anchor panel** (fixed opponents: teachers, imitation brains, early checkpoints; held-out airframes): the nines chart | SM3 | runs on every promoted checkpoint without blocking training | **TODO** |
| TR3 | Imitation warm start of both brains from the teachers | PL3, PL4 | within a few % of each teacher's win rate (bar written first) → gate G3 | **TODO** |
| TR4 | **Self-play league** (§5): opponent pool, prioritised opponent sampling, teachers kept permanently | TR2, TR3 | anchor-panel curves rise | **TODO** |
| TR5 | **Co-design inside the league** (P5): airframe population moves toward winners; winners re-confirmed with truth decks | TR4, bank | distribution moves; winners confirmed | **TODO** |
| TR6 | Small ablations: memory, context, rate | TR3 | results table | **TODO** |
| TR7 | Pick the scenario; export it as a trajectory file for the Tello and the screen | TR4 | file + replay → gate G4 | **TODO** |

### Lane: real drones
| ID | Task | Depends on | Done when | Status |
|---|---|---|---|---|
| E0 | Flow-deck scale error (estimate under-reads travel 1.2–2.25×): measure (flight card block A), then fix or model | | scale measured per height | **IN PROGRESS** |
| E1 | First real MLP #2 flights (flight card blocks A–E), logs pushed | | logs in `external/cfsim/flights/` | **IN PROGRESS** |
| E3 | Crazyflie bridge: self Track from the runner's logs, non-blocking target function, `goal_guard()`, takeoff frame, brain thread | C1, PL1 | runs against a fake `TelloTrack` | **TODO** |
| E4 | Logs: sim and real in one schema, Parquet, Alloy upload | C1 | one real and one sim run compared in Alloy | **TODO** |
| T0–T8 | Tello: network, state stream, hover drift, velocity units, axis signs, paths, `TelloTrack`, command loss | kit, room | numbers reported in plan-tello | **TODO** |
| E5/T9 | The real Crazyflie follows the real Tello in its height band | E3, T7 | gate G2 | **TODO** |
| T11 | Choreograph the chosen scenario on the Tello (÷50, lead-in, rehearse) | TR7 | 3 clean rehearsals | **TODO** |
| E6 | Live run with the trained brain; kill switches rehearsed | E5, TR7 | gate G5 | **TODO** |

### Lane: pitch
| ID | Task | Depends on | Status |
|---|---|---|---|
| 9.1 | Framing and the claim; market research with a source for every number | | **DECIDE** |
| 9.2 | Deck: the airframe surrogate, the learning loop, the live demo, honest limits | 9.1 | **TODO** |
| 9.3 | Screen (`viz/`): live view, replays, airframe gallery, nines chart; backup video; code freeze 17:30 | G5 | **TODO** |

## 5. Self-play: how it stays the edge and does not collapse
1. **Strategy only.** Self-play trains the two brains; both low levels are frozen (P6).
2. **Start competent.** Both brains start from imitation copies of the teachers.
3. **A league, not a mirror.** Opponents come from a pool of past checkpoints plus the teachers and imitation brains,
   favouring those the learner still loses to: no forgetting, no strategy cycling.
4. **Progress is measured against fixed anchors**, never against the current opponent (self-play win rate hovers near
   50 % by construction). The anchor panel is the evidence.
5. **The airframe co-evolves inside the league** (P5): the fixed-wing side adapts its design to the current quad.
6. **Guard against exploits**: outcome on truth only; trusted, tier-1 airframes only; quad Goals through `goal_guard()`;
   replays spot-checked every eval round; league winners re-flown on truth decks.
7. **Reward**: terminal outcome judged on truth, plus bounded potential-based shaping that fades (plan-sim §10.4).

**Compute.** Measured sim speed on the 3090: 11,001 sim-seconds per wall-second at 16,384 envs, about 180
sixty-second episodes per second (~650k per hour) before brain inference and learning updates. Antioch's RTX Pro
6000 runs the league; aether runs the anchor panel and truth confirmations.

## 6. Gates (planned times; re-time at each gate)
| Gate | Time | Must be true |
|---|---|---|
| G0 | ~12:30 | contracts frozen; policy spec agreed |
| G1 | ~13:30 | both teachers play full games on the GPU; each side wins 30–70 % |
| G2 | ~13:30 | the real Crazyflie follows the real Tello in its height band |
| G3 | ~14:15 | imitation brains match their teachers; low levels frozen; sim frozen; **self-play starts** |
| G3b | ~15:30 | anchor-panel curves rising; first co-design moves |
| G4 | ~16:30 | scenario picked from the league; nines chart; co-designed airframes on screen |
| G5 | ~17:00 | the live run works; freeze 17:30; backup video recorded |

## 7. Fallbacks, in order (self-play is protected: cut these first)
1. No transformer: the league runs GRU brains.
2. No co-design inside the league: the league flies a fixed set of hand-picked, truth-confirmed airframes; co-design
   scores airframes against the final brains afterwards.
3. No fixed-wing MLP correction: the per-airframe LQR flies the Goals (P7's fallback).
4. No fitted quad model: the stub, with the measured Flow-deck scale added.
5. No live Tello: the fixed-wing on screen against the real Crazyflie.
6. Last resort, if the anchor panel shows no gain by 16:00: the imitation brains fly the demo and the league curves
   are shown honestly.
