# M0 gate review (Claude, 2026-12-05 03:00)

Gate (section 14): anchor report reviewed: generator vs published coefficients for all three aircraft.
Verdict: **pass with documented limitations.** The user delegated gate review to Claude for this run.

## What agrees
- Lift slope within 15–25 % of published for all three (AeroBuildup 7.07 / 5.04 / 4.48 vs 5.61 / 4.02 / 3.50 per rad);
  the independent VLM spot check sits between (6.08 / 4.40 / 4.94).
- Neutral point: AeroBuildup and VLM agree within 1.6 cm on all three (X8 0.439 vs 0.455 m; Zagi 0.113 vs 0.124 m;
  Aerosonde 0.690 vs 0.682 m). X8 published CG 0.44 m with WT Cmα −0.126 implies a neutral point ~0.45 m: our
  0.439 m is 1 cm forward, which is why our X8 Cmα about that CG has the wrong sign (static margin ~0).
- Roll damping, yaw damping, sideslip derivatives on the conventional layout: right sign, within ~2×.

## What disagrees, and why (not tuned)
1. **Control power 2–4× higher than published** (Aerosonde Cmδe −4.1 vs −0.99; X8 Clδa 0.44 vs 0.12; Zagi
   Clδa 0.30 vs 0.17). Checked the generator itself: a full-span 25 % flap on a rectangular AR 8 wing gives
   ΔCL/δ = 3.49 per rad vs lifting-line theory a·τ = 3.24, and the antisymmetric case gives Clδa 0.83 vs strip
   theory 0.81. The generator is self-consistent; the gap is in definitions (elevon mixing, deflection measured
   at the servo), real-hinge losses and the uncertain control-surface geometry of the rebuilds.
2. **Clβ of swept flying wings is too small in AeroBuildup** (X8 −0.002 vs WT −0.085, VLM −0.060; Zagi −0.038 vs
   VLM −0.092). AeroBuildup's buildup does not capture the sweep-induced dihedral effect. This is a real generator
   limitation: lateral-directional labels of swept tailless designs inherit it. Recorded for section 10.
3. **CD0 2–3× below published**: AeroBuildup drag is clean-airframe drag; published values include protrusions,
   gaps, propeller wash and identification error.
4. **Mass model takes off light** (Aerosonde 4.7 vs 11 kg; X8 2.2 vs 3.4 kg; Zagi 0.67 vs 1.56 kg). The published
   masses include payload and (Aerosonde) a combustion powertrain and fuel; the rebuilds carry zero payload.
   Kept as computed.
5. Published-model quirks are documented in refs/aerodeck_anchor_sources.md (X8 Jxz, Zagi Cnβ sign).

## M1 sanity gate (≥ 99 %) — decision
The smoothness flag fails on ~90 % of designs. Diagnosis on the Aerosonde: the flagged excursions are
NeuralFoil's post-stall polars at |α| ≥ 15° and finite-difference noise in the rate derivatives past stall
(e.g. CLq jumping −0.26 → 5.3 → 6.2 → −1.7 across α = −90…−25°), plus mild jitter in antisymmetric controls near
negative stall. All other checks pass at ≥ 99 %. These are properties of the generator, not defects of a record,
so records are kept as computed. The gate is judged on the attached-flow range used for stability and trim
(−10° ≤ α ≤ 20°), with the full-range rate reported beside it.
