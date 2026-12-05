# Training status, 17:35 AEDT 2026-12-05 (for the slides) — updated 17:50, see §12

All numbers from the run logs named in each section. "Reach" = fixed-wing reaches the marker sphere; "hit" = the quad tags the fixed-wing (S20, truth 3D contact).

## 1. The RL bug we found and fixed (root cause)
- Symptom: with PPO on, the fixed-wing's reach collapsed 48% → 6% after ONE update (Antioch), 51% → 0.4% over 6 updates (aether); logged KL read ~0.
- Root cause (train/league/residual_collapse.md): PPO's KL early stop only checked *before the next* step, so the first Adam step was never checked. One step moved the fixed-wing Goal policy **14.85 nats** against a **0.045** budget (~330x). The fixed-wing's exploration is very narrow (sigma 0.035, inherited from imitation), so a tiny weight change is a huge behaviour change; the quad (sigma 0.21, 6x wider) survived. The residual pilot was innocent (0.003 nats).
- Fix (train/ppo.py, commit 42f83de): every step is provisional: re-scored after the step; over budget -> weights + Adam state restored, step halved, retried. Now **32 in-budget steps per update** instead of 1 overshooting step.
- Broken-RL paths (train/league/paths_before_after.md): after 10 broken updates the fixed-wing reached the marker in 0/16 same-start games (10/16 before RL); 11/16 flew >7.5 m under the marker; 15/16 flew away after the closest pass.

## 2. Fixed RL works (aether 3090 canary, both sides learning, 1,536 lanes/map)
| update | FW reach | FW tagged | FW crash | quad hit |
|---|---|---|---|---|
| 1 | 51.0% | 46.2% | 1.1% | 31.0% |
| 3 | 60.0% | 36.4% | 1.0% | 32.2% |
| 4 | 55.7% | 40.1% | 1.1% | 34.8% |
| 9 | 55.2% | 41.8% | 0.9% | 34.4% |
Fixed-wing learned first (+9 pts reach by u3), then the quad answered (+3–4 pts hits): adversarial back-and-forth, crashes flat at ~1%.

## 3. Main league on Antioch (RTX PRO 6000, fixed PPO, both sides, 24,576 lanes/map)
| update | FW reach | FW tagged | FW crash | quad hit |
|---|---|---|---|---|
| 1 | 47.7% | 49.7% | 0.6% | 39.9% |
| 3 | 51.1% | 46.2% | 0.6% | 40.7% |
| 7 | 50.2% | 47.3% | 0.6% | 41.7% |
| 8 | ~50% | — | ~1% | 42% |
~45,800 transitions/s alone (28–32k/s while sharing the GPU with the airframe runs); ~110M transitions by u7. Rates are vs a mixed opponent pool (teachers, BC copies, past snapshots).

## 4. Throughput (transitions/s)
aether RTX 3090 ~6,400 · Antioch 4,096 lanes 11,864 · 16,384 lanes 51,569 · 32,768 lanes quad-only 92,521–103,195 · 24,576 both sides fixed PPO 45,806.

## 5. Rewards (decision S24, user): only a hit or a reach pays
reach +1/−1, hit −1/+1, timeout 0/0 (was −0.5/+0.5), opponent crash 0 (was +0.5), own crash −5. Ordering check passes (gap 0.55/side).

## 6. Airframe inside RL (decision S25; train/league/airframe.py)
- The fixed-wing's geometry (47 continuous fields of one layout: span, chords, taper, sweep, dihedral, twist, wing/fuselage/fin geometry) is a Gaussian policy trained by natural-evolution-strategies policy gradient on the fixed-wing's own game payoff, inside the league; both sides fly the sampled airframes each update.
- Hard limits: calibrated trust region + 7 gates (trusted, tier1 trim/flight, lqr_ok, valid, battery_fits, balance_ok, rk4_ok). Layout, motor/prop/battery, airfoils fixed.
- Edge found: tailless designs fail mostly on **balance** (CG at target static margin needs battery outside its bay): at 5% variation 41/64 failed balance.
- Balance repair (designer move): move the wing fore/aft to the smallest offset that passes ALL gates; no gate relaxed. Check: 8/25 → **16/25** pass; Antioch tailless run update 1: **22/33** pass (was 11/33 at 3%), payoff pop +0.15, best +0.22.
- Tandem: fragile (2–9/33 pass), payoff ~ −0.24…−0.33 (tandems lose more). Twin-fin (row 198): 0–1/33 pass, stopped (no flyable neighbourhood; only 4 twin-fins in the site bank). Conventional/V-tail/canard: 0 designs pass at the site density.
- Morph GIFs: sim/replays/morph/grid.gif and per-run GIFs/MP4s (auto-refresh page sim/replays/morph/index.html).

## 7. Does the airframe matter? (runs/af_diag.log, 16 tailless designs x 64 games/map, BC brains)
Fitness (reach − crash) spans +0.45…+0.53 (Blue Mountains) and +0.38…+0.56 (flat), about the size of the ±0.06 noise. Row 7 (2.57 m span, AR 7.5, 2.66 kg, Vs 8.0, Vmax 29.4 m/s): +0.52 / +0.50, mid-pack. With today's brains, among tailless designs the flight envelope matters more than exact shape; airframe-in-RL scores each design on ~430 games so it can see smaller effects.

## 8. Co-design (outer loop, train/codesign/)
Population mean beat the starting bank by ~0.04–0.05 in two runs (3090 all-layouts 0.586 → 0.623 by gen 4; Mac tailless 0.631 → 0.672 by gen 5); generation "bests" are inflated by selection noise (48 games/design). Gallery: sim/replays/codesign/index.html.

## 9. Why the fixed-wing doesn't bank to dodge
The teacher it imitated only makes a ~3° last-second sidestep (capped at the quad's apparent angular size) and otherwise climbs away; the narrow exploration (sigma 0.03) rarely tries hard turns. Wide-exploration canary (sigma 0.15, aether): noisy-training reach 30% → 39%, tagged 62% → 51% over 9 updates (learning faster than narrow); noise-free test of its update-10 snapshot is recording on Antioch now.

## 10. Live views
Hits-first path viewer sim/replays/paths_live.html (BC vs RL snapshots, same starts, all hits kept, `HIT-` names); before/after broken RL sim/replays/paths_before_after_rl.html; airframe renders sim/replays/airframes/.

## 11. Infra notes
Ubuntu unattended-upgrade bumped aether's NVIDIA libs at 17:12 (580.178 → 580.196) under a running kernel module: new CUDA jobs fail until reboot; running jobs continue. Antioch kills processes left behind by a remote exec; long runs must stay attached.

## 12. Update 17:50
- **Dodging, measured (noise-free games, same 64 starts per map, wide-exploration snapshot u10 vs BC copies; Antioch recording of aether run league-ex):**

| map | match | quad hit on FW | FW reach | timeout | FW crash |
|---|---|---|---|---|---|
| Blue Mountains | BC vs BC | 37.5% | 50.0% | 9.4% | 0% |
| Blue Mountains | wide-explore u10 | **21.9%** | 50.0% | 20.3% | 6.3% |
| flat | BC vs BC | 37.5% | 39.1% | 21.9% | 0% |
| flat | wide-explore u10 | **31.3%** | 29.7% | 29.7% | 3.1% |

  With wider exploration (sigma 0.15) the fixed-wing learned to break away: hits on it fall 38% → 22% (Blue Mountains), paid for in time (more timeouts) and a few crashes. Under S24 a timeout (0) beats a hit (−1), so evading is the rewarded move.
- **Antioch main league reached update 10** (320 gradient steps/side): FW reach 52%, quad hit 42%, crashes <2%; snapshot league-000010 saved. A wide-exploration continuation from u10 (sigma 0.15, 8,192 lanes/map, snapshots every 2 updates) now runs alongside it on Antioch (replaced the weak tandem airframe run).
- **Tailless airframe-in-RL (Antioch, balance repair, 5% variation)**, per update:

| update | gate pass | mean-design payoff | population payoff | best | span (m) | sweep (deg) |
|---|---|---|---|---|---|---|
| 0 | — | — | — | — | 2.568 | 30.46 |
| 1 | 22/33 | +0.112 | +0.150 | +0.215 | 2.559 | 30.49 |
| 2 | 21/33 | +0.135 | +0.169 | +0.228 | 2.520 | 30.49 |
| 3 | 17/33 | +0.233 | +0.179 | +0.237 | 2.482 | 30.81 |
| 4 | 22/33 | +0.208 | +0.146 | +0.262 | 2.436 | 30.89 |

  The policy is shrinking the span (−5%) and adding sweep; mean-design payoff roughly doubled. Payoff = fixed-wing game payoff per game (reach +1, tagged −1, own crash −5, timeout 0), ~430 games per airframe.
- Tandem airframe-in-RL: 11–12/33 pass at 2% variation, population payoff ≈ −0.46 (tandems lose more); stopped to free the GPU.
- Live path viewer now ~570 episodes (BC, 3090 canaries, explore-u10, Antioch main u1/u10, airframe runs): sim/replays/paths_live.html. Morph GIFs refreshed: sim/replays/morph/grid.gif, sim/replays/morph/antioch-league-af.gif (+ .mp4).
