# plan-aerodeck.md: aero-deck surrogate for small electric fixed-wing aircraft (design spec, v0)

High-level spec. Claude writes and reviews specs; Codex writes all code. Every bound in this document names its
source; where no source exists yet, it is listed as an open decision rather than invented.

## 1. Purpose

Turn a **design vector** (the full description of a small electric fixed-wing aircraft) into a complete **aero
deck**: everything a 6-DOF flight simulator needs to fly that aircraft. Do it fast enough, and in batches, to run
inside a GPU reinforcement-learning environment or a design optimiser.

The expensive part is aerodynamics. Computing it from geometry costs about 1 s of CPU per design (estimate,
extrapolated from a measured 0.11 s for one angle-of-attack sweep plus stability derivatives, 2026-12-04 canary).
A learned **surrogate** predicts it in about a millisecond per batch on a GPU. Everything else in the deck is cheap
and is computed exactly.

### What the surrogate replaces

| Deck part | Cost from geometry (per design, estimate) | Produced by |
|---|---|---|
| Static aero tables | ~0.1–0.3 s | **Surrogate** |
| Rate-derivative tables | ~0.1–0.2 s | **Surrogate** |
| Control-effect tables | ~0.5–0.8 s (each deflection is a separate geometry) | **Surrogate** |
| Mass, centre of gravity, inertia | microseconds | Analytic, exact, on GPU |
| Powertrain map | ~1 ms | Analytic, exact, on GPU |
| Trim, linearisation, flyability labels, LQR gains | ~50 ms | Derived on GPU from the deck |

For scale: computing decks at every environment reset (4,096 environments, 1,000 rounds of episodes) would cost
about 4M designs ≈ 47 core-days of CPU; aerodynamics from geometry at every simulation step is impossible
(~10,000 CPU-seconds per simulated second).

### Non-goals (v0)
- The 6-DOF integrator, environments, policies and rewards: they consume the deck; this spec only defines what
  they receive.
- Higher fidelity than the ground-truth generator: the surrogate's job is to match the generator. How far the
  generator is from reality is measured separately (validation anchors, section 5.3).
- Propeller slipstream over the airframe, aeroelasticity, ground effect, icing, unsteady aerodynamics
  (section 10).

## 2. System overview

```mermaid
flowchart LR
  DV["design vector"] --> SPLIT{"split"}
  SPLIT -->|"external geometry"| SUR["surrogate<br/>(GPU)"]
  SPLIT -->|"structure, parts, payload"| MASS["mass, CG, inertia<br/>(analytic)"]
  SPLIT -->|"motor, prop, battery"| PWR["powertrain map<br/>(analytic)"]
  SUR --> TAB["aero tables about the<br/>geometric reference point"]
  TAB --> XFER["transfer moments to CG"]
  MASS --> XFER
  XFER --> DECK["aero deck"]
  MASS --> DECK
  PWR --> DECK
  DECK --> DER["trim, linearise, labels, LQR<br/>(batched, GPU)"]
  DER --> DECK
  DECK --> SIM["6-DOF sim: per step<br/>table lookup + integrate"]
  SUR -.->|"high uncertainty"| TRUTH["ground-truth generator<br/>(CPU, async)"]
  TRUTH -.->|"new training data"| SUR
```

Two separations make this robust:
1. **The surrogate sees only external geometry.** Aerodynamic tables depend on shape, not on mass, battery or motor.
   Mass properties and the powertrain are exact closed-form models, so changing a battery never needs retraining.
2. **The surrogate predicts moments about a fixed geometric reference point, not the CG.** The CG comes from the
   analytic mass model and moments are transferred exactly (`M_cg = M_ref + r × F`). Moving the battery changes
   stability correctly with no aerodynamic error.

## 3. Design vector

A grammar that contains established layouts as points in one continuous space: conventional, tailless (flying
wing), tandem, canard, V-tail and twin-fin are all reachable without separate code paths.

### 3.1 Groups

| Group | Variables | Notes |
|---|---|---|
| Main wing | span, root chord, taper, leading-edge sweep, dihedral, tip twist (washout), incidence, x position, root and tip airfoil | |
| Second lifting surface | area ratio to main wing, aspect ratio, taper, sweep, dihedral, incidence, x position, airfoil | Area ratio 0 = tailless; small and aft = tail; ~1 = tandem; forward = canard. High dihedral = V-tail |
| Vertical surfaces | count (0, 1, 2), area, aspect ratio, sweep, mounting (fuselage aft or wingtips), cant | |
| Control surfaces | for each surface: chord fraction, spanwise start and end, deflection range | Function (elevator, aileron, rudder, elevon, ruddervator, flaperon) follows from the layout; mixing lives outside the deck |
| Fuselage | length, maximum diameter, nose and tail fineness | |
| Powertrain | motor (catalogue item), propeller (catalogue item), battery cell type, series count, parallel count, tractor or pusher, thrust-line offset and angle | Real parts only (section 4.2) |
| Balance | target static margin | Battery x position is solved to meet it; designs where no position works are labelled, not dropped. May be negative: an active controller can fly a relaxed-stability design, and the flyability labels decide |
| Mission input (fixed per study, not optimised) | payload mass and its bay location | |

### 3.2 Airfoils
Airfoils are continuous: **Kulfan (CST) parameters**, the representation NeuralFoil uses (upper and lower shape
weights, leading-edge weight, trailing-edge thickness). Seeds come from the UIUC airfoil database bundled with
AeroSandbox (2,175 airfoils), fitted to Kulfan parameters, then perturbed. An airfoil ID would not let the surrogate
generalise; shape parameters do.

### 3.3 Bounds and their sources
No caps on performance. Top speed, climb rate, turn rate and stall speed emerge from the deck and the powertrain.

| Bound | Source |
|---|---|
| Maximum take-off mass and span | The chosen aircraft class (open decision O1; candidate: CASA Part 101 RPA weight categories, confirm) |
| Payload mass and bay | Mission input |
| Motors, propellers, cells | Real catalogue items and their datasheets |
| Control-surface deflection range | Design variable, within the mechanical range of the hinge geometry |
| Geometric validity | No surface intersections, positive dimensions, control surfaces inside their parent surface, everything inside the class span. This is the only pre-filter; flyability is a label, never a filter |

### 3.4 Encoding
- Continuous variables normalised to [0, 1] over their bounds.
- Counts and choices one-hot.
- The surrogate's input is the **aero-relevant subset** only (main wing, second surface, vertical surfaces, control
  surfaces, fuselage, airfoils). Powertrain, balance and payload go to the analytic modules.
- Every design has a stable hash; records are keyed by it.

## 4. Analytic models (exact, not learned)

### 4.1 Mass, CG, inertia
Component build-up: lifting surfaces and fin by area with a structural model in which wing mass grows with span
and load factor; fuselage by wetted area; motor, propeller, battery, avionics and payload as point masses at their
locations. Battery x is solved for the target static margin (the neutral point comes from the surrogate's tables).
Output: mass, CG position, full 3 × 3 inertia tensor. Structural density constants must come from a cited source
(open decision O2).

### 4.2 Powertrain
A catalogue of real parts, each with datasheet values:
- **Motors**: Kv, winding resistance, no-load current, mass, maximum current.
- **Propellers**: measured thrust and power coefficients against advance ratio (APC published performance data;
  UIUC propeller database), diameter, pitch, mass.
- **Cells**: capacity, internal resistance, mass, maximum discharge current.

The standard DC-motor model (back-EMF from Kv, losses from resistance and no-load current) is matched to the
propeller curves at each airspeed and throttle. Output tables: thrust, shaft torque, battery current and
electrical power against airspeed × throttle, with the current limits of each part applied. These limits come from
the datasheets, so they are physical, not caps.

## 5. Ground-truth generator

The CPU pipeline the surrogate learns to imitate. Also callable on demand, asynchronously, to confirm any design.

### 5.1 Method
AeroSandbox `AeroBuildup` with NeuralFoil section data (including NeuralFoil's 360° extension for post-stall),
evaluated with moments about the geometric reference point:
- **Static tables**: one vectorised call over the flattened α × β × V grid.
- **Rate derivatives**: `run_with_stability_derivatives` (p, q, r) at each α and V.
- **Control effects**: AeroBuildup supports control surfaces (AeroSandbox's vortex-lattice solver does not). Each
  deflection is a separate geometry; each is vectorised over α × V. The δ = 0 case is shared with the static table.

A spot-check subset is also run through AeroSandbox's vortex-lattice solver to compare the linear derivatives
(lift slope, neutral point, Cnβ, Clβ) from two independent methods.

### 5.2 Per-record sanity checks
Stored as flags on every record:
- No NaNs or infinities.
- Symmetric designs: zero side force, roll and yaw moment at β = 0.
- Control signs: trailing-edge-down elevator gives nose-down moment; aileron gives roll of the expected sign.
- Lift slope within physical bounds for the aspect ratio.
- Smoothness across the α grid (no isolated spikes).
- Wall-clock time per design.

### 5.3 Validation anchors (gate before any bulk generation)
Rebuild three aircraft with published coefficients in the grammar and compare our generator's deck with the
published values:
- **Aerosonde** (Beard & McLain, *Small Unmanned Aircraft*).
- **Skywalker X8** flying wing (Gryte et al., ICUAS 2018).
- **Zagi** flying wing (Beard & McLain).

Disagreements are documented, not tuned away. The published values come from different methods (wind tunnel,
CFD, flight identification), so the comparison measures the generator-to-reality gap; it is the honest error bar
on everything downstream.

## 6. Deck format

### 6.1 Conventions
- Body axes: x forward, y right, z down. Coefficients non-dimensional with the deck's reference area S, span b and
  mean aerodynamic chord c.
- Rates non-dimensional: p̂ = p·b / 2V, q̂ = q·c / 2V, r̂ = r·b / 2V.
- α and β in radians internally; V in m/s.
- Moments in the surrogate's tables are about the **geometric reference point**; the runtime transfers them to the
  CG.

### 6.2 Contents

| Part | Axes (proposed grid, open decision O3) | Values |
|---|---|---|
| Static tables | α: dense in attached flow, coarse post-stall extension to large angles; β: ±20° (proposed); V: 3 speeds across the class's speed range (Reynolds effects matter at these sizes) | CL, CD, CY, Cl, Cm, Cn |
| Rate tables | α × V | Derivatives of CL, CD, Cm with q̂; of CY, Cl, Cn with p̂ and r̂ |
| Control tables | per surface: δ (about 9 points over its range) × α × V | ΔCL, ΔCD, ΔCY, ΔCl, ΔCm, ΔCn |
| Mass properties | | mass, CG, inertia tensor |
| Powertrain tables | V × throttle | thrust, torque, current, power; part limits |
| Actuators | per surface | deflection range, servo rate and lag (from the servo catalogue item) |
| Derived (section 8) | per trim speed | trim state and inputs, A and B matrices, eigenvalues, LQR gains, flyability labels |
| Provenance | | design hash, generator or surrogate version, code hash, uncertainty, validity flags |

**Modelling assumptions, stated:** control effects superpose across surfaces and do not depend on β; rate effects
add linearly. α̇ effects (lift and pitching moment from the rate of change of α) are not produced by AeroBuildup;
v0 sets them to zero or estimates them analytically from tail downwash lag (open decision O4).

**Size:** about 26k floats per design with the proposed grid (static 6 × 31 × 9 × 3, rates 9 × 31 × 3, controls
6 × 6 × 9 × 31 × 3; superseded by Appendix A.4) ≈ 37k floats ≈ 150 KB at float32. 100k designs ≈ 15 GB; float16 storage halves it.

## 7. The surrogate

### 7.1 Input and output
- Input: the normalised aero-relevant geometry vector (section 3.4).
- Output: the three aero tables of section 6.2 on the deck grid, plus an uncertainty estimate.

### 7.2 Architecture (v0 recommendation, with one ablation)
- **v0, fixed-grid heads**: a residual MLP encoder maps geometry to a latent vector; one head per table outputs the
  whole table on the fixed grid. One forward pass per design at reset; the simulator interpolates the tables every
  step. Simplest and fastest.
- **Ablation, neural field**: f(geometry, α, β, V, δ, surface) → coefficients, queried at arbitrary points.
  Grid-free and possibly better near stall, but heavier. Adopt only if it wins on the acceptance metrics.

### 7.3 Physics built in by construction
Cheaper and more reliable than hoping the network learns it:
- **Symmetry in sideslip**: CL, CD, Cm are even in β; CY, Cl, Cn are odd. Predict on |β| and apply the sign.
- **Zero deflection, zero effect**: control heads output ΔC(δ) − ΔC(0).
- **Channel symmetry** (corrected v0.1.1): a symmetric channel (both sides deflect the same way) produces exactly zero ΔCY, ΔCl, ΔCn at β = 0 (mirror symmetry). An antisymmetric channel (ailerons, the antisymmetric part of elevons and ruddervators) produces lateral effects ΔCY, ΔCl, ΔCn that are **odd** in δ and longitudinal effects ΔCL, ΔCD, ΔCm that are **even** in δ (aileron drag, stall asymmetry): both are kept. The vertical channel keeps all six (rudder drag is even in δ). The v0 text that dropped longitudinal effects of antisymmetric channels was wrong. Mixed surfaces (elevons,
  ruddervators) are split into their symmetric and antisymmetric parts.
- Coefficients normalised per output channel before the loss.

### 7.4 Loss
- Table error per channel, weighted toward attached flow (where the aircraft spends its time and where stability
  is decided).
- **Auxiliary losses on derived quantities**, computed differentiably from the predicted tables: lift slope,
  neutral point (from Cmα / CLα), Cnβ, Clβ, control powers, CLmax, maximum lift-to-drag ratio. A small error in
  Cmα can flip static stability, so these are weighted directly.

### 7.5 Uncertainty and out-of-distribution handling
- Deep ensemble (proposed: 5 members); the spread is the uncertainty.
- Out-of-distribution flag: ensemble spread plus distance from the training set in input space.
- Runtime returns both. The consumer decides what to do: resample the design, accept it, or send it to the
  ground-truth queue. Designs sent to the queue become new training data (active learning).

### 7.6 Training compute
Small: a deck-head network of this kind trains on a single GPU (the 3090) in well under a night at the dataset
sizes below (estimate; measure on the first run).

## 8. Runtime: slotting into an RL environment

### 8.1 Interface (PyTorch, batched, device-agnostic)
```
builder = DeckBuilder(surrogate_ckpt, catalogue, device="cuda")
deck = builder.build(designs)                  # designs: (N, D) raw design vectors -> Deck (tensors, batch N)
F, M = deck.forces_moments(state, controls)    # body-frame force and moment about the CG, (N, 3) each
deck.trim, deck.A, deck.B, deck.K, deck.labels, deck.uncertainty, deck.valid
```
- `state`: airspeed vector in body axes (or V, α, β), body rates, air density. `controls`: per-surface deflections,
  throttle.
- `forces_moments` interpolates the static, rate and control tables, adds the powertrain thrust and torque at the
  current airspeed and throttle, and transfers moments to the CG.
- Out-of-grid queries clamp to the table edge and raise a per-environment flag; they never extrapolate silently.

### 8.2 What runs when
| When | Work |
|---|---|
| Reset (per new design) | surrogate forward pass, mass model, powertrain tables, moment transfer, batched trim + linearisation + eigenvalues + labels; LQR only if requested (`with_controller=True`) |
| Every step | table interpolation and powertrain lookup: a few hundred floating-point operations per environment |
| Asynchronous | ground-truth confirmation of designs the optimiser or the consumer selects |

### 8.3 Performance targets (proposed, measured in M3)
- `build` for 4,096 designs: under 100 ms on the 3090, including trim and labels.
- `forces_moments` for 4,096 environments: small compared with the 6-DOF integration step.

### 8.4 Trust region for RL (v0.2, 2026-12-05)
RL and optimisers sample airframes only where the surrogate is known to be accurate. A design is **trusted** when all
of these hold; the environment resamples any untrusted design at reset (`deck.trusted`, computed in `build`):
1. **Box**: every design variable inside a calibrated sub-range of its section 3.3 bounds.
2. **Layout family**: one the deployed checkpoint was trained on.
3. **Control-authority floor**: every present pitch and yaw channel has predicted control power above a floor
   (near-zero surfaces are where control signs fail: 46 % rudder and 53 % elevator sign misses below 10 % of the
   median power, vs ≤ 1.5 % above half the median; control_sign_breakdown.md).
4. **Ensemble confidence**: not OOD and ensemble spread below a threshold.
Thresholds are not chosen by hand: they are calibrated on held-out ground truth so that, inside the region, the
section 11 bars hold where achievable (derived signs and control-power signs ≥ 99 %, tier-1 agreement ≥ 97 %), with
neutral-point and trim error reported at the chosen operating point. The calibration report gives the coverage
(fraction of the full design space and of tier-1-flyable designs that stays trusted) against those accuracies, so the
trade-off is visible. The deployed checkpoint for RL is trained on all layout families (canards included); a
random held-out set across all families is kept for calibration.

### 8.5 RL gate (v0.3, 2026-12-05, supersedes §8.4 as the gate for training)
A design enters RL or co-design training only if **all** hold:
1. **Trust pre-filter** (§8.4) and **layout allow-list** `allowed_layouts` in `trust_region.json`: conventional,
   tandem, twin-fin, tailless. Excluded on measured precision among surrogate passes (sea level, 50 per family,
   `fixedwing/bank/truth_check.md`): canard 0/50, v-tail 4/50 (≈ 12.5 truth evaluations per accepted design).
   Canard is re-measured with `deploy-all.pt`, which trained on canards, before it is written off.
2. **Truth confirmation** (`aerodeck/validate/confirm.py`): the design's ground-truth deck passes tier 1 with the
   step test, LQR, validity, battery fit, balance and the RK4 margin. The env then flies the **truth deck**, not the
   surrogate's.
3. **At its map's own density** (amended, user): each map has its own bank, gated at the ISA density of that map's
   datum (Blue Mountains 471 m: 1.1705 kg/m³; flat map: 1.225 kg/m³). No multi-density requirement: the sim applies
   ρ(h) every tick, so how a design copes with altitude shows up in play. Density margin is recorded as a
   diagnostic (measured: 50 designs passing at 1.1117 kg/m³ fell to 38 at 1.1705 and 7 at 1.225).
4. **Geometric validity** also rejects a second surface enclosed by the fuselage and surfaces overlapping the main
   wing (defect found in the geometry gallery).
Next (needs aether): recalibrate the trust pre-filter per family to maximise R_f subject to P_f ≥ 0.5 on
search-selected candidates (0.5 = at most two truth evaluations per accepted design: an efficiency choice, not a
correctness bar), and append every confirmed deck, pass or fail, to the active-learning pool.

## 9. Flyability labels

Labels, never filters. Computed from the trimmed, linearised deck at each trim speed.

**Tier 1, "an autopilot can fly it":**
- Trims across the speed range from stall margin to the powertrain's maximum level speed, with every control
  inside its deflection range.
- The linearised system is controllable.
- Any unstable mode diverges slowly compared with what the actuators can correct (time to double versus servo
  bandwidth).
- A closed-loop step test passes in the reference 6-DOF using the design's own LQR controller.

**Tier 2, "how well it flies on its own":** handling-qualities level from MIL-F-8785C for the class and flight
phase chosen in O1: short-period frequency and damping, Dutch-roll frequency and damping, roll-mode time constant,
spiral time to double. Thresholds are taken directly from the standard's tables, not set here.

Plus continuous descriptors for optimisers and dashboards: static margin, maximum lift-to-drag ratio, stall speed,
maximum level speed, best climb rate, sustained turn rate at a reference speed, endurance at best-endurance speed.

### 9.1 Tier-1 envelope (v0.3, 2026-12-05; replaces the trim and step-test parts of Tier 1)
Written with the aerodeck spec session after `validate/reports/step_test_density.md` showed site rejections came
from an upper trim probe placed at a polar-estimated zero-excess-thrust speed (a numerical knife edge). All
quantities come from the design's own deck at **its map's density** (§8.5); no polar estimates.
1. **Trim continuation.** From a low speed, trim 1-g wings-level flight (α, pitch control, throttle; β = 0) by
   continuation upward in V, warm-starting each step. Stop at the first of: (a) throttle reaches 1.0 (thrust-limited);
   (b) a pitch control reaches its deflection limit (control-limited); (c) α leaves the deck's attached-flow range;
   (d) no equilibrium. Continue downward from the start the same way.
2. **Stall speed V_S** = lowest speed reached downward, stopped by α at CLmax, a pitch-control limit or no
   equilibrium; record which.
3. **Operational envelope** (MIL-F-8785C §3.1.8.1 and Table I, Flight Phase Category B; the factor is quoted from
   the standard's text in the commit that implements it, not assumed): V_omin = factor × V_S; V_omax = maximum level
   speed at maximum thrust = where upward continuation stops at (a).
4. **Tier-1 trim criterion:** upward continuation from V_omin reaches V_omax by stop (a), every control within range
   along the way, V_omin < V_omax. Stops (b), (c), (d) first = control- or aero-limited: fail, reason recorded.
5. **Probe speeds** for linearisation, controllability, the actuator check, LQR and the closed-loop check: V_omin, the
   geometric mean of V_omin and V_omax, and V_omax itself (the continuation endpoint, throttle = 1, trimmed by
   construction). The 30 s closed-loop check at V_omax runs with the throttle saturated (speed unregulated, phugoid
   free): whether the aircraft stays flyable at its own top speed. Source: MIL-F-8785C Table I, V_omax = V_MAT is the
   edge of the Category B operational envelope. No free parameter. (If the sim later defines fixed-wing command limits
   and a sensor model, the diagnostic step test may move to V_omax − ΔV_step without changing the tier-1 label.)

### 9.2 Trim residual limits
Probes are interior equilibria, so the residual is numerical: Newton converges to force ≤ 1e-5 of weight and moments
≤ 1e-5 of W·c (W·b lateral) in float32; non-convergence is a solver failure, reported, never a pass. The fixed
0.50 % / 0.30 % limits are removed. (Optional physical bound later: servo deadband × control power and ESC throttle
resolution × dT/dthrottle, from catalogue datasheets.)

### 9.3 Closed-loop check
Tier 1 keeps only the sourced part: a 30 s nonlinear closed-loop flight (reference RK4, the design's own LQR) from each
probe stays inside the trusted table domain and below α at CLmax. The six step-test tolerances (no published source,
`step_test_density.md`) are reported as diagnostics only. A step test with a sourced step size and settling bound
returns when the sim defines the fixed-wing's command interface limits and a sensor model (it has neither today: A10,
and the fixed-wing sees exact state). Handling quality stays Tier 2 (MIL-F-8785C modal requirements).

## 10. Validity domain and known limitations
- **Reynolds number**: NeuralFoil and XFoil become less reliable below about 50k; small tails and slow flight
  approach this. Records flag surfaces below it.
- **Mach**: about 0.05 or less; compressibility is negligible.
- **Not modelled in v0**: propeller slipstream over wing and tail (tractor and pusher differ only in mass, CG and
  thrust line), wing–fuselage interference beyond AeroBuildup's model, deep-stall and spin aerodynamics beyond the
  360° extension, α̇ effects (O4), aeroelasticity, ground effect, icing, rain.
- **Error stack**: surrogate error (section 11) sits on top of generator error (anchors, section 5.3). Report both.

## 11. Acceptance (pre-registered: agree the numbers before training; all proposals, open decision O5)

Measured against the generator on three held-out sets: random in-distribution designs; a held-out layout family
(for example, all canards removed from training); a held-out corner of the design space.

| Level | Metric | Proposed bar |
|---|---|---|
| Tables | normalised RMSE per channel, attached flow and post-stall reported separately | reported, no bar |
| Derived | sign agreement of Cmα, Cnβ, Clβ and every control power | ≥ 99 % |
| Derived | neutral-point error | ≤ 2 % of mean aerodynamic chord at the 95th percentile |
| Trim | trim α and elevator error at each trim speed | ≤ 0.5° and ≤ 1° at the 95th percentile |
| Labels | tier-1 label agreement | ≥ 97 % |
| Closed loop | the same LQR and a scripted manoeuvre flown on the true deck and the predicted deck | trajectory divergence reported over 30 s |

## 12. Dataset generation

### 12.1 Sampling
| Phase | Share (proposed) | What |
|---|---|---|
| Seeds | small | The three anchors plus representative conventional, tailless, tandem and canard designs |
| Local | ~30 % | Dense perturbations around each seed: clean, mostly flyable designs |
| Global | ~70 % | Sobol quasi-random over the full bounds: coverage, so the surrogate and an optimiser can leave the seeds |
| Active learning (later) | rolling | Designs the surrogate is uncertain about, or that an optimiser selects |

Only geometric validity filters a sample. Unflyable designs are kept with their labels: the surrogate must
predict their tables correctly too.

### 12.2 Throughput
About 1 s per design per CPU core (estimate; measured in M0). One 12-core machine running for 9 h gives roughly
3.9 × 10⁵ designs; additional machines add linearly. Generation is sharded, resumable and safe to run on several
machines at once (shards keyed by seed range).

### 12.3 Storage
Shards of decks (zarr or npz) plus a Parquet index holding the design vector, hash, labels, descriptors, sanity
flags, versions and timing for every record. Each record carries the generator version and code hash, so a bug fix
identifies exactly which records to regenerate.

## 13. Package layout
A new top-level package with no imports from the rest of the repo; anything else consumes it.

```
aerodeck/
  grammar/     design vector, bounds, encoding, geometric validity, seeds
  analytic/    mass and inertia, powertrain, part catalogue (data files with sources)
  truth/       AeroSandbox deck generator, sanity checks, anchors
  dataset/     sampling, sharded generation, index
  surrogate/   model, physics structure, losses, training, ensemble
  runtime/     DeckBuilder, forces_moments, batched trim / linearise / LQR / labels
  validate/    anchor report, acceptance report, reference 6-DOF for closed-loop checks
  tests/
```
The existing canary (`intercept/airframe/canary.py`) is a throwaway prototype; its useful pieces move into
`grammar/` and `truth/`.

## 14. Milestones and gates
| Milestone | Delivers | Gate |
|---|---|---|
| M0 | grammar, geometric validity, analytic mass and powertrain, generator for one design, measured cost per design | Anchor report reviewed: generator vs published coefficients for all three aircraft |
| M1 | sharded bulk generation on all available machines, sanity flags, index | ≥ 99 % of records pass sanity checks; failures understood |
| M2 | surrogate v0 (fixed-grid heads, ensemble) trained on the 3090 | Acceptance report (section 11) |
| M3 | GPU runtime: `DeckBuilder`, `forces_moments`, batched trim / labels / LQR, reference 6-DOF closed-loop test | Performance targets (section 8.3) and closed-loop report |
| M4 | uncertainty-driven ground-truth queue (active learning) | Retraining on queued designs reduces held-out error |

## 15. Decisions (resolved 2026-12-05, v0.1)
Each decision names its source. "Project choice" marks a choice with no external source; each such choice is
stated with its reason so it can be revisited.

| # | Decision | Source / reason |
|---|---|---|
| O1 | **Class: maximum take-off mass 25 kg** (CASA "very small" and "small" RPA, > 0.25 kg to 25 kg). **No span cap from regulation**; the sampling range for span is 0.4–6.0 m (covers the anchors, 1.42–2.90 m, and 25 kg-class large-scale gliders). Tier-2 labels: **MIL-F-8785C Class I** (small, light airplanes), **Flight Phase Category B** (climb, cruise, loiter); levels 1/2/3 all reported. | CASA Part 101 / CASR Dictionary RPA weight categories; MIL-F-8785C §1.3, §1.5. Span range: project choice (anchors + margin), not a validity filter. |
| O2 | **Physics build-up, not empirical areal density.** Wing and second surface: foam core (solid section, area of section ≈ 0.68·t·c²) + composite skin (areal density × wetted area) + spar sized for the ultimate root bending moment of an elliptic lift distribution at n_ult = 1.5 × 3.8 g × MTOW, with spar cap allowable stress and density from a carbon-fibre datasheet. Fins: core + skin, no spar. Fuselage: shell areal density × wetted area plus a bulkhead/longeron allowance proportional to wetted area. Point masses: motor, propeller, ESC, battery, servos, avionics, payload, wiring (catalogue items). Every constant cites a datasheet; the anchor report compares the model's empty mass with the published masses (report only, no tuning). | Limit load factor 3.8: 14 CFR 23.337(a) (normal category, pre-Amendment 23-64); ultimate factor 1.5: 14 CFR 23.303. Material constants: manufacturer datasheets (foam: EPP/EPS/XPS; skin: glass/carbon cloth areal weight + resin; spar: pultruded carbon). |
| O3 | **Grids** (Appendix A.2): α 31 points (dense −10°…+20° every 1.5°, coarse to ±90°); β 9 points (0, ±2.5, ±5, ±10, ±20°); V 3 points (8, 16, 32 m/s); δ 9 points evenly over each channel's own range. **6 control channels** (Appendix A.3). | Speeds bracket the anchors' published operating speeds (Zagi ~10 m/s, X8 ~18 m/s, Aerosonde 25–35 m/s). β ±20° and the α split follow section 6.2. |
| O4 | **α̇ analytic**, computed exactly on the runtime side from geometry: for whichever lifting surface is aft, CLα̇ = 2 η V_H a_t dε/dα and Cmα̇ = −2 η V_H (l_t/c) a_t dε/dα, with dε/dα = 2 a_w /(π A_w), η = 0.9, a from the Helmbold/DATCOM lift-slope formula. Zero for a single lifting surface. | Etkin & Reid, *Dynamics of Flight*, 3rd ed., §5.2–5.3; Nelson, *Flight Stability and Automatic Control*, 2nd ed., §2.4 and §3.3; DATCOM lift slope. |
| O5 | **Acceptance bars as proposed in section 11**, adopted unchanged and pre-registered here before training. **Amended 2026-12-05 (user + sim session): these bars have no external source** ("Source: Section 11" was circular). They remain as diagnostics only. For RL the correctness requirement is *no false passes among designs RL flies*, met by truth confirmation (§8.4); surrogate quality is then judged by per-family precision P_f (truth passes / surrogate passes) and recall R_f (truth-flyable designs the gate keeps), which set its efficiency, not its correctness. | None external; see amendment. |
| O6 | **Catalogue** (Appendix A.4): ≥ 10 motors (Scorpion SII, T-Motor AT: Kv, Rm, I0 at 10 V, mass, current limit), every APC electric/thin-electric/sport propeller in the 2026-02 performance-data release with diameter 5–22 in (Ct, Cp vs J at each RPM; mass from APC's prop data file), ≥ 5 cell types (Li-ion 21700/18650 and LiPo per-cell), ≥ 5 servos, ESC and avionics items. Every row carries its URL. | Manufacturer pages/datasheets; APC PERFILES_WEB-202602 and PROP-DATA-FILE_202602 (refs/apc_perfiles_202602). APC data are computed, not measured: noted in provenance. |
| O7 | **npz shards** (one file per shard of 256 designs, float32, written atomically by rename) **plus a Parquet index**. | Simplest format that is resumable and safe across machines (a shard either exists whole or not). Training loads all shards into host memory. |

**Dataset budget** (user, 2026-12-05): the whole programme must finish in about 6 hours, so bulk generation gets about 2.5 h
of wall clock on aether (32 cores) plus this Mac (14 cores). The number of designs is whatever that buys at the
measured cost per design; it is recorded in the M1 report.

## Appendix A. Implementation contract (v0.1)

### A.1 Package and environments
- Package `aerodeck/` at the repo root (section 13). It imports nothing from the rest of the repo.
- Local: `.venv` (Python 3.12, aerosandbox 4.2.10, neuralfoil 0.3.3, torch, scipy, pyarrow, zarr, pytest; managed by uv).
- GPU host: `ssh aether` (RTX 3090, 32 cores), venv `~/aerodeck-venv`, repo synced to `~/cfsim-aerodeck` by rsync.
- Everything runs as modules: `python -m aerodeck.<sub>.<tool>`. All tools take `--device` where torch is involved.

### A.2 Grids (radians internally; degrees below)
```
ALPHA_DEG = [-90, -60, -40, -25, -15] + linspace(-10, 20, 21) + [25, 30, 40, 60, 90]     # 31
BETA_DEG  = [-20, -10, -5, -2.5, 0, 2.5, 5, 10, 20]                                         # 9
V_MS      = [8, 16, 32]                                                                     # 3
DELTA_NORM = linspace(-1, 1, 9)    # times the channel's own max deflection                   # 9
```
Rate tables are on α × V. Control tables are on δ × α × V (β = 0, rates zero; section 6.2 assumptions).

### A.3 Control channels (fixed order; absent channels are masked, never dropped)
| # | Channel | Geometry | Typical function |
|---|---|---|---|
| 0 | main-wing outboard, symmetric | `ControlSurface(symmetric=True)` on the main wing | elevon pitch / flaperon |
| 1 | main-wing outboard, antisymmetric | `ControlSurface(symmetric=False)` same surface | aileron / elevon roll |
| 2 | second-surface, symmetric | on the second lifting surface | elevator / ruddervator pitch / canard |
| 3 | second-surface, antisymmetric | same | ruddervator yaw-roll / tailerons |
| 4 | vertical surfaces, together | rudder on each fin, same sense | rudder |
| 5 | main-wing inboard, symmetric | inboard flap if present | flap |
A design's control-surface variables give each channel's chord fraction, span start/end and max deflection
(10–30°, the mechanical range of a horn-and-pushrod hinge; project choice). Values at δ = 0 are exactly zero (section 7.3).

### A.4 Deck arrays (per design, float32)
```
static   [6, 31, 9, 3]       CL CD CY Cl Cm Cn         (α, β, V), moments about the geometric reference point
rates    [9, 31, 3]          CLq CDq Cmq CYp Clp Cnp CYr Clr Cnr   (α, V)
controls [6, 6, 9, 31, 3]    channel, coeff, δ, α, V   (Δ from δ = 0)
mask     [6]                 channel present
refs     S, b, c, x_ref (geometric reference point = main-wing root quarter-chord, body x)
```
≈ 37k floats per design. Generator and surrogate both produce exactly this; `aerodeck/schema.py` owns the
constants and shapes and is the only place they are defined.

### A.5 What "done" means at each gate
Gate reports are markdown files in `aerodeck/validate/reports/`, each with the commit hash, the command that made
it and its numbers. A failed gate is fixed and re-run, or recorded honestly and carried forward; never hidden.

### A.6 Module interfaces (both sides code to these; change here first)
All torch functions are batched over N, device-agnostic, differentiable where cheap, and never loop over designs in Python.
```
aerodeck/schema.py            grids, CHANNELS, COEFFS, array shapes, RAW_FIELDS order (from grammar), versions
aerodeck/grammar
  DESIGN_SPEC                 ordered variables: name, group, kind (continuous/count/choice), bounds, unit, source
  sample(n, seed, phase)      -> np.ndarray (n, D) raw design vectors (phases: seed, local, global)
  aero_features(raw)          torch (N, D) -> (N, F) normalised aero-relevant subset (section 3.4)
  geometric_validity(raw)     -> (ok (N,), reasons list[str])
  layout_family(raw)          -> list[str]  (conventional, tailless, tandem, canard, v-tail, ...)
  design_hash(raw)            -> list[str]  (stable, 16 hex chars)
  build_airplane(raw_row)     -> aerosandbox.Airplane at control deflections given per channel
aerodeck/analytic
  catalogue.load()            -> Catalogue (motors, props, cells, servos, escs, avionics; each row has source URL)
  mass.mass_properties(raw, x_np, cat) -> dict(mass (N,), cg (N,3), inertia (N,3,3), battery_x (N,), balance_ok (N,))
  powertrain.tables(raw, cat) -> dict(V (nV,), throttle (nT,), thrust, torque, current, power (N,nV,nT), limits)
  alpha_dot(raw, refs)        -> dict(CLad (N,), Cmad (N,))   (O4)
aerodeck/truth
  generator.generate(raw_row) -> dict(static, rates, controls, mask, refs, flags, seconds)   (A.4 shapes)
aerodeck/dataset
  shards: data/<run>/shard_<start:09d>.npz with keys raw, hash, static, rates, controls, mask, refs, flags, seconds
  index:  data/<run>/index.parquet (one row per design: hash, raw columns, layout, flags, seconds, generator version)
aerodeck/surrogate
  load_ensemble(ckpt, device) -> Ensemble;  Ensemble(features) -> dict(static, rates, controls, mask, refs, std)
aerodeck/runtime
  DeckBuilder(ckpt, catalogue, device).build(raw, with_controller=False) -> Deck   (section 8.1)
```
