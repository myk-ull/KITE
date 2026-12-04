# aerodeck v0: overnight end-to-end run (2026-12-05, 02:00–08:00)

Spec: [plan-aerodeck.md](../docs/plan-aerodeck.md) (decisions O1–O7 resolved in §15, contract in Appendix A).
Branch `aerodeck/v0`, local commits only. Codex (gpt-6.2-sol) wrote all code; Claude resolved the spec decisions,
reviewed every job, ran the pipeline and judged the gates (delegated by the user for this run).

## Gate scoreboard

| Milestone | Gate | Result |
|---|---|---|
| M0 grammar, analytic, generator | anchor report reviewed | **pass, with documented generator limits** ([review](validate/reports/m0_gate_review.md), [anchors](validate/reports/anchors.md)) |
| M1 bulk generation | ≥ 99 % sanity pass, failures understood | **fail, understood**: 94.9 % (attached-flow smoothness); 100 % finite, symmetric, no generator errors ([aether](validate/reports/production_v1/m1_aether.md), [Mac](validate/reports/production_v1/m1_mac.md)) |
| M2 surrogate | section 11 acceptance (O5 bars) | **fail** on derived signs (98.4 % Cmα vs 99 %), neutral point (25.7 % MAC p95 vs 2 %), trim; **pass** on tier-1 agreement after fixes (97.9 %, random split) ([v2 acceptance](validate/reports/production_v2/acceptance.md)) |
| M3 runtime | build 4,096 designs < 100 ms on the 3090; closed-loop report | **fail, close**: 138 ms median (lookup 1.2 ms vs RK4 7.4 ms); closed-loop report produced ([perf](validate/reports/production_v2/perf.md)) |
| M4 active learning | retraining on queued designs reduces held-out error | **pass, weakly**: 2,048 uncertainty-selected designs cut held-out table error ~1 % on all three splits; no "more epochs only" control ([report](validate/reports/production_v1/active_learning.md)) |

## What exists now

- `aerodeck/` package per §13, 59+ tests passing locally and on aether CUDA.
- Dataset `bulk1`: **90,112 designs** (seeds, 30 % local, 70 % global Sobol), generated in 1 h 50 min on aether (32 threads,
  6.75 designs/s) and this Mac (12 workers, ~6 designs/s). On aether: `~/cfsim-aerodeck/data/bulk1` (float32 shards
  + index.parquet); Mac-generated half also kept at full precision on the Mac (`~/aerodeck-runs/snap1/data/bulk1`).
- Production surrogate: 5-member ensemble, `~/cfsim-aerodeck/data/bulk1/production-drag.pt` (aether), 17.5 min to train.
- Profiles (one row per design: labels, descriptors, uncertainty): see "Profiles" below.

## Accuracy, honestly

Random held-out split (7,349 designs), v2 checkpoint:

| Quantity | Result | Bar |
|---|---|---|
| Table NRMSE, mean over channels | 0.262 (attached static CL 0.086, Cm 0.145) | reported |
| Sign agreement Cmα / Cnβ / Clβ | 98.4 / 95.1 / 98.0 % | ≥ 99 % |
| Neutral point p95 | 25.7 % MAC (6.5 % MAC on truth-trimmable designs) | ≤ 2 % MAC |
| Trim α p95 at 8.7 / 20.3 m/s | 1.1° / 0.8° | ≤ 0.5° |
| Trim elevator p95 | 3.3° / 3.1° | ≤ 1° |
| Tier-1 label agreement | 97.9 % over 715 evaluable pairs | ≥ 97 % |
| Max L/D | median abs error 0.44, p95 1.7 (truth median 18.7) | reported |

Held-out canard family is much worse (Cmα sign 56 %, NP p95 231 % MAC): the surrogate does not extrapolate to a
layout family it never saw. Held-out corner of the design space sits between (NP p95 38 % MAC).

Neutral-point error tail ([analysis](validate/reports/np_error_analysis.md)): dominated by global-phase V-tail and
tandem designs with very small MAC, where % MAC magnifies a small absolute error; ill-conditioned truth (CLα ≈ 0) is
only a small part of it. More data and a better-conditioned NP target are the next levers.

## Profiles (the per-design deliverable)

One Parquet row per design: geometry and powertrain summary, tier-1 label with every sub-criterion, tier-2
MIL-F-8785C levels per mode and trim speed, section 9 descriptors, ensemble uncertainty, OOD and validity flags.
Tool: `python -m aerodeck.validate.profiles` ([code](validate/profiles.py)). Files on aether in
`~/cfsim-aerodeck/data/profiles/`, copied to the Mac in `~/aerodeck-runs/profiles/`:

- `bulk1-test-random-paired.{parquet,md}`: truth and surrogate profiles of the 7,349 random held-out designs, side by
  side ([summary](validate/reports/production_v2/profiles/bulk1-test-random-paired.md)).
- `bulk1-plus-100k-fresh-surrogate.{parquet,md}`: surrogate profiles of all 90,112 dataset designs plus 100,000 fresh
  global Sobol designs ([summary](validate/reports/production_v2/profiles/bulk1-plus-100k-fresh-surrogate.md)).

Surrogate vs truth on the same 7,349 held-out designs (the honest test of the profiles):

| Profile field | Agreement / error (surrogate − truth) |
|---|---|
| Tier-1 flyable label | **99.0 %** agreement over 7,106 decidable designs (truth 212 pass, surrogate 209; 175 both) |
| Tier-2 level, short period / Dutch roll / spiral | 81 % / 95 % / 86 % agreement |
| Static margin at 16 m/s | median abs error 0.014 MAC, p95 0.20 |
| Max L/D | median abs error 0.43, p95 1.7 (bias −0.39) |
| Stall speed | median abs error 0.13 m/s, p95 0.75 |
| Max level speed (uncensored pairs) | median abs error 0.13 m/s, p95 1.5 |
| Best climb rate | median abs error 0.06 m/s, p95 0.25 |
| Endurance | median abs error 138 s, p95 910 s |

The 190,112-design surrogate run took 6 min on the 3090. Tier 1 passes: 2,468 designs (1.3 %): 2,217 of the 90,112
dataset designs (seeded and local designs are cleaner) and 251 of the 100,000 fresh global designs; by layout,
conventional 2,103, V-tail 191, tailless 65, tandem 58, twin-fin 37, canard 14. Median max L/D 17.8, median stall
speed 7.6 m/s. The very top of the endurance ranking (up to 14 h) should be treated as suspect until checked against
truth decks: it combines nominal battery energy, a best-endurance speed at the grid floor, and designs the ensemble
may flag as OOD (the `surrogate.ood` column).

Truth check of the top of the ranking ([report](validate/reports/production_v2/top_designs_truth_check.md)): 153 top designs (top 100 by endurance ∪ top 100 by max L/D among tier-1 passes) were regenerated with AeroBuildup. About two thirds keep tier 1 under truth (67/100 by endurance, 69/100 by L/D), but the top-20 order reshuffles (overlap 8/20 and 5/20): use the surrogate to shortlist, then confirm the shortlist with truth decks (35 s for 150 designs on aether). The 14 h endurance figures are real on the truth polar, yet none of those designs keeps tier 1, and the leader's battery fails fit and balance. **Recommendation:** add battery fit and target balance to the tier-1 definition (section 9 omits them today), so oversized-battery designs stop topping the endurance ranking.

What the profiles say about the design space (random held-out, truth): only **3 %** of random designs pass tier 1,
almost all conventional (13 % of conventional designs; tailless 0 %, V-tail 0.5 %). Main blockers: trim across the
whole speed range (16 % manage it) and balance (battery placement reaches the target static margin on 17 %).
Caveats: endurance uses nominal catalogue energy (no reserve, 100 % depth of discharge) and its best speed often sits
at the 8 m/s grid floor; max level speed is right-censored at 32 m/s for 26 % of designs; tailless tier-1 results
inherit AeroBuildup's weak Clβ for swept wings.

## Generator vs reality (anchors)

AeroBuildup is self-consistent with lifting-line and strip theory (flap and aileron effectiveness within 8 %), but
against the published anchors: control power 2–4× higher than published; CD0 2–3× lower (clean airframe);
**Clβ of swept flying wings far too small** (X8 −0.002 vs wind tunnel −0.085, VLM −0.060), so lateral labels of swept
tailless designs inherit a real generator error; mass model takes off light (no payload). Details in the review.

## Fixes made during the run (all committed)

1. Spec 7.3 was wrong: antisymmetric controls keep even longitudinal effects (aileron drag). Fixed in spec and model.
2. Surrogate drag bias: softplus-scaled CD could not reach low drag (median CD at best L/D 0.061 vs truth 0.028,
   max L/D 4.7 too low). Log-drag head with min-drag and max-L/D supervision: CD 0.031, max L/D error 0.44.
3. Tier-1 step test at the 32 m/s grid edge left the table domain and failed every truth design; top test speed is
   now kept 1.6 m/s inside the grid; profiles flag a right-censored envelope.
4. M1 smoothness judged on attached flow (post-stall NeuralFoil polars and finite-difference rate derivatives near
   stall are rough by nature; records kept as computed).

## Known limitations and open items

- O3 speed grid tops at 32 m/s: max level speed is right-censored for many designs (flagged; lower bound kept).
- Mac-generated shards reached aether as float16 (Wi-Fi uplink ~0.5 MB/s): 0.5–0.7 % MAC NP noise floor on those
  training targets. Full-precision originals remain on the Mac.
- Build time 138 ms vs 100 ms target; the reset path (trim + labels) is the cost.
- Active learning: one round; the gain is small and not separated from extra fine-tuning.
- Not done: the neural-field ablation at production scale (only on synthetic/pilot data, where it lost).

## Reproduce

Generation (frozen snapshot of the code that made `bulk1`: `~/aerodeck-runs/snap1` on the Mac, `~/aerodeck-snap1` on
aether): `python -m aerodeck.dataset.generate --run bulk1 --total 90112 --start A --stop B --workers N`.
Everything after generation runs on aether from `~/cfsim-aerodeck` (this branch's code):
`~/prod_pipeline.sh` (v1: stage, M1 report, train, acceptance, runtime, perf, closed loop, active learning) and
`~/prod_pipeline_v2.sh` (v2: retrain with the log-drag head, acceptance, drag report, perf, closed loop, profiles).
Training recipe and individual commands: [README_learning.md](README_learning.md).
