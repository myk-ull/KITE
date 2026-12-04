# Neutral-point error analysis

The tune2 production pilot scores **33.60% MAC at p95** across all 2,292 random-holdout designs and 6,876 design-speed points. The O5 bar is **2% MAC**. The previous **31.06% MAC** result covered the first 128 designs by hash. All truth and predicted neutral points in the full random holdout were finite.

- **The tail concentrates in small-chord, globally sampled designs.** All 344 tail points, from 204 distinct designs, came from the native float32 global shards. V-tails contributed 169 points and tandems contributed 70, together 69.5% of the tail and 39.4% of the holdout points. The smallest MAC decile, at or below 0.1275 m, supplied 174 points and scored 150.47% MAC p95. Tail MAC was 0.125 m at the median versus 0.243 m overall. In metres, the median error was 0.084 m in the tail and 0.0076 m overall.
- **Small denominators explain extreme cases.** Only 28 of 344 tail points had absolute truth lift slope at or below 1/rad. Requiring truth lift slope above 1/rad leaves p95 at 31.47% MAC. The median tail truth lift slope was 4.59/rad. Median absolute pitch and lift contributions to the signed ratio error were 67.29% and 24.17% MAC, respectively. At the worst point, the predicted slope fell to 0.074/rad from a truth slope of 3.03/rad, giving 5,293% MAC error. At the worst 32 m/s point the truth slope was −0.059/rad, giving 2,581% MAC error.
- **The tail usually has a long lever relative to MAC.** The truth neutral point lay a median 1.83 MAC from the reference in the tail versus 0.63 MAC overall. Only 15 tail points lay outside the projected airframe. Another 11 lay outside the fuselage and inside that projection. A requested static margin within ±2% MAC accounted for 21 tail points. An achieved truth margin within ±2% MAC accounted for one.
- **Transfer precision and the angle grid have distinct effects.** The native global subset scored 48.60% MAC p95 and the Mac-transferred local subset scored 4.47% MAC. Sampling phase, generator code hash and transfer precision coincide in tune2. Re-quantizing the same fresh polar coefficients changed NP by 0.50% MAC p95 overall and 2.63% MAC on the original tail. The direct α = 0 derivative differed from the 1.5° secant by 5.95% MAC p95 overall and 129.59% MAC on the tail. With direct-derivative truth, the unchanged model scored 34.60% MAC p95.
- **A truth-trimmable cohort is useful alongside O5.** At the same O3 speed, 1,350 points had positive truth lift slope, in-grid attached truth trim and mass within the O1 limit. Their p95 was **6.54% MAC**, and 32.3% exceeded 2% MAC. Requiring the battery to achieve the requested margin at 16 m/s as well leaves 382 points and 7.41% MAC p95. These populations cover 19.6% and 5.6% of the full holdout, respectively.

## Training trials

The warm trials used the same five-member pilot, frozen split, seed 0, 24 additional epochs, batch size 256 and AdamW at 0.0003 with cosine decay. Every member completed all 24 epochs. These were diagnostic project choices that allow direct comparisons within the time budget.

- Ordinary continuation moved validation p95 from 30.09% to 29.63% MAC.
- The slope-ratio trial added a weight-two Huber penalty. With truth slopes L and M and slope errors ΔL and ΔM, its input was `(L ΔM − M ΔL) L² / [0.2 (L² + 1)²]`. The 1/rad attenuation scale and the existing legacy loss scale of 0.2 MAC are project choices. Validation p95 reached 30.40% MAC.
- The replay trial gave each bottom-decile training MAC design three extra tickets in the per-epoch shuffle while holding steps constant. The cutoff came from the training split. Validation p95 reached 30.45% MAC.

On the random holdout, the continuation, ratio-loss and replay runs scored 33.76%, 32.74% and 34.16% MAC p95, respectively. The ratio loss improved by 1.02 percentage points over matched continuation on this split, with a paired 95% interval from −2.16 to +0.63 points. Validation moved in the opposite direction. The two experimental flags were removed after validation.

A separate width check trained one width-384 member from scratch at seed 0 for all 112 production epochs, with the existing `--width 384 --members 1` options. The control was member 0 of the width-256 pilot. Validation p95 increased from 35.60% to 38.57% MAC, and random-holdout p95 increased from 36.60% to 39.81% MAC. Mean random-holdout table NRMSE fell from 0.3498 to 0.3382. This comparison covers one member per width. The production recipe stays as specified.

## Scope and spec issues

- Section 11 gives the neutral-point acceptance bar. It leaves the angle derivative estimator and speed pooling implicit. The implementation pools the three A.2 speeds and takes the secant over −1° to +0.5° at β = 0. The dataset index uses a wider least-squares fit near zero at 16 m/s, so its balance indicator can differ from runtime balance. The analysis uses the acceptance calculation for O5 and the truth runtime for balance and trim.
- O7 and A.4 specify float32 arrays. The Mac upload quantizes before staging promotes the arrays, so the staged dtype loses the transfer-precision history. For tune2, shard links and index provenance distinguish the two sources, and fresh matched-precision polars agree with both staged cohorts to the displayed precision.
- The projected-airframe boundary is a planform diagnostic. Envelope-wide flyability and generator-to-flight accuracy require their own validation.

## Reproduction

Run from `~/cfsim-aerodeck` on aether. Omit `--regenerate-workers` to skip the fresh CPU polar checks. Add repeatable `--compare PATH` arguments for additional checkpoints with the same frozen splits.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  AERODECK_GIT_COMMIT=2ee1f82064b77b123434d7dff17afb1dfcd2d1e5 \
  TRITON_CACHE_DIR="$PWD/aerodeck/validate/np_experiments/triton" \
  ~/aerodeck-venv/bin/python -m aerodeck.validate.np_error_analysis \
  --data data/tune2 --checkpoint data/tune2/production-pilot.pt \
  --device cuda --trim --regenerate-workers 4
```

The aero-deck pytest suite passed all 47 tests locally and all 47 on aether with `AERODECK_TEST_DEVICE=cuda`. The CUDA run emitted Triton's default FP fusion warning. No packages were added.

## Measurement provenance

Analysis base commit `2ee1f82064b77b123434d7dff17afb1dfcd2d1e5`. Baseline checkpoint base commit `81d7d63d7bf8c6cba23931bd498ca10f83e15393`.

Analysis module SHA-256 `f5f5d75326c94eb2a85d6905010e9995d8632134ca68a91f252a26ed08cd87c6`.

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.np_error_analysis --data data/tune2 --checkpoint data/tune2/production-pilot.pt --compare aerodeck/validate/np_experiments/warm-control.pt --compare aerodeck/validate/np_experiments/warm-weight2.pt --compare aerodeck/validate/np_experiments/warm-smallmac3.pt --device cuda --trim --regenerate-workers 4 --output aerodeck/validate/np_experiments/final-measurements.md`

O5 pools the three A.2 speeds at α = β = δ = 0. The deck uses the secant across -1° and 0.5°. The bar is 2% MAC at p95. Undefined truth is omitted. An undefined prediction with defined truth has infinite error.
The corpus contains 28,416 finite unique designs after 0 skips.

## Acceptance and comparison

| Split | Checkpoint | Designs | Finite / defined | p50 (% MAC) | O5 p95 (% MAC) | Cmα sign | Mean table NRMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| val | production-pilot.pt | 2,279 | 6,837/6,837 | 2.597 | 30.093 | 98.27% | 0.3271 |
| val | warm-control.pt | 2,279 | 6,837/6,837 | 2.505 | 29.634 | 98.22% | 0.3224 |
| val | warm-weight2.pt | 2,279 | 6,837/6,837 | 2.528 | 30.402 | 98.24% | 0.3253 |
| val | warm-smallmac3.pt | 2,279 | 6,837/6,837 | 2.650 | 30.448 | 98.19% | 0.3257 |
| test_random | production-pilot.pt | 2,292 | 6,876/6,876 | 2.590 | 33.603 | 97.91% | 0.3262 |
| test_random | warm-control.pt | 2,292 | 6,876/6,876 | 2.507 | 33.761 | 97.83% | 0.3213 |
| test_random | warm-weight2.pt | 2,292 | 6,876/6,876 | 2.489 | 32.737 | 97.88% | 0.3243 |
| test_random | warm-smallmac3.pt | 2,292 | 6,876/6,876 | 2.646 | 34.156 | 97.80% | 0.3250 |
| test_canard | production-pilot.pt | 3,688 | 11,064/11,064 | 42.781 | 230.826 | 61.33% | 0.5765 |
| test_canard | warm-control.pt | 3,688 | 11,064/11,064 | 42.185 | 229.803 | 61.96% | 0.5708 |
| test_canard | warm-weight2.pt | 3,688 | 11,064/11,064 | 43.029 | 230.352 | 60.86% | 0.5741 |
| test_canard | warm-smallmac3.pt | 3,688 | 11,064/11,064 | 42.312 | 231.046 | 61.88% | 0.5739 |
| test_corner | production-pilot.pt | 1,543 | 4,629/4,629 | 9.077 | 54.099 | 97.84% | 0.3566 |
| test_corner | warm-control.pt | 1,543 | 4,629/4,629 | 8.924 | 53.370 | 97.86% | 0.3510 |
| test_corner | warm-weight2.pt | 1,543 | 4,629/4,629 | 8.736 | 52.962 | 97.80% | 0.3544 |
| test_corner | warm-smallmac3.pt | 1,543 | 4,629/4,629 | 9.165 | 54.090 | 97.86% | 0.3549 |

## Random-holdout tail

344 points on 204 distinct designs are at or above the pooled baseline p95. Layouts and groups below overlap where indicated.
The airframe bound is the projected fuselage and root/tip planform chord envelope. The 1-MAC outside category and empirical bottom-decile MAC are descriptive project choices. The near-neutral static-margin cut uses the scale of the O5 error bar as a project choice.

| Cohort | Defined points | Tail points | Share of tail | p95 (% MAC) | > 2% MAC |
|---|---:|---:|---:|---:|---:|
| Layout conventional | 1,515 | 56 | 16.3% | 26.247 | 56.5% |
| Layout tailless | 2,070 | 38 | 11.0% | 16.830 | 43.2% |
| Layout tandem | 840 | 70 | 20.3% | 48.694 | 73.3% |
| Layout twin-fin | 579 | 11 | 3.2% | 15.271 | 40.4% |
| Layout v-tail | 1,872 | 169 | 49.1% | 55.079 | 70.0% |
| native link, global, `e663551947b9` | 4,236 | 344 | 100.0% | 48.599 | 77.7% |
| staged regular file, local, `1f70a7e2b1d9` | 2,640 | 0 | 0.0% | 4.467 | 23.5% |
| 8 m/s | 2,292 | 154 | 44.8% | 41.916 | 59.9% |
| 16 m/s | 2,292 | 104 | 30.2% | 30.390 | 57.9% |
| 32 m/s | 2,292 | 86 | 25.0% | 26.618 | 52.8% |
| Truth CLα ≤ 0 | 11 | 11 | 3.2% | 1891.273 | 100.0% |
| Absolute truth CLα ≤ 1/rad | 30 | 28 | 8.1% | 2219.380 | 100.0% |
| Absolute predicted CLα ≤ 1/rad | 30 | 26 | 7.6% | 2134.781 | 96.7% |
| NP outside fuselage nose-to-tail | 224 | 26 | 7.6% | 478.583 | 35.7% |
| NP outside projected airframe | 16 | 15 | 4.4% | 2660.467 | 100.0% |
| NP more than 1 MAC outside projected airframe | 13 | 13 | 3.8% | 2708.063 | 100.0% |
| Smallest MAC decile (≤ 0.1275 m) | 690 | 174 | 50.6% | 150.465 | 91.9% |
| Other MACs | 6,186 | 170 | 49.4% | 21.410 | 53.0% |
| Global · smallest MAC decile | 690 | 174 | 50.6% | 150.465 | 91.9% |
| Global · other MACs | 3,546 | 170 | 49.4% | 32.298 | 74.9% |
| Absolute requested static margin ≤ 2% MAC | 348 | 21 | 6.1% | 46.383 | 74.4% |
| Generator sanity gate passes | 744 | 20 | 5.8% | 20.779 | 39.8% |
| Absolute achieved truth static margin ≤ 2% MAC | 283 | 1 | 0.3% | 12.432 | 45.2% |
| Truth battery can achieve target margin at 16 m/s | 1,167 | 43 | 12.5% | 27.605 | 58.2% |
| Truth attached trim at same O3 speed and within O1 MTOW | 1,350 | 2 | 0.6% | 6.542 | 32.3% |

### Truth-only alternative cohorts

Each row applies the same O5 error to a stated cohort. Coverage counts are design-speed points. Trim is the runtime's constrained equilibrium test inside the A.2 dense α segment. The trim cohorts permit negative static margin as in §3.1. These are diagnostic cohorts.

| Cohort | Defined points | Tail points | Share of tail | p95 (% MAC) | > 2% MAC |
|---|---:|---:|---:|---:|---:|
| All points (spec) | 6,876 | 344 | 100.0% | 33.603 | 56.9% |
| Truth CLα > 1/rad | 6,842 | 312 | 90.7% | 31.469 | 56.7% |
| Positive truth CLα and NP inside projected airframe | 6,853 | 322 | 93.6% | 32.048 | 56.7% |
| Positive truth CLα, O1 MTOW, same-speed attached truth trim | 1,350 | 2 | 0.6% | 6.542 | 32.3% |
| Above plus truth battery balance at 16 m/s | 382 | 0 | 0.0% | 7.414 | 38.2% |

### Conditioning and slope attribution

With truth slopes L and M and fitted slopes L̂ and M̂, the signed error is (M̂ − M)/L̂ − (M/L)(L̂ − L)/L̂. The terms can cancel. For perturbations of truth, the sensitivity magnitudes are 1/|L| and |M|/L² per unit of pitch and lift slope respectively.

| Quantity | All median | Tail median | All p95 | Tail p95 |
|---|---:|---:|---:|---:|
| Absolute truth CLα (1/rad) | 5.507 | 4.586 | 9.718 | 9.881 |
| Absolute predicted CLα (1/rad) | 5.434 | 4.642 | 9.513 | 9.127 |
| Absolute truth NP − reference (% MAC) | 63.44 | 183 | 275.8 | 673.8 |
| MAC (m) | 0.2427 | 0.1248 | 0.9812 | 0.489 |
| Absolute requested static margin (% MAC) | 10.5 | 12.19 | 25.84 | 27.12 |
| Absolute NP error (m) | 0.00755 | 0.08376 | 0.08569 | 0.6141 |
| Truth pitch sensitivity magnitude | 0.1816 | 0.218 | 0.2904 | 1.668 |
| Truth lift sensitivity magnitude | 0.1125 | 0.4096 | 0.5238 | 7.254 |
| Absolute CLα error (1/rad) | 0.1958 | 0.6829 | 1.03 | 2.462 |
| Absolute Cmα error (1/rad) | 0.1802 | 3.068 | 2.412 | 12.39 |
| Absolute pitch term (% MAC) | 3.273 | 67.29 | 46.65 | 386.4 |
| Absolute lift term (% MAC) | 1.819 | 24.17 | 26.44 | 564.1 |
| Absolute achieved truth static margin (% MAC) | 31.64 | 128.7 | 202.7 | 627.1 |

Worst point per speed

| Speed (m/s) | Design hash | Layout | Truth CLα | Predicted CLα | Truth NP (% MAC from ref) | Error (% MAC) |
|---|---|---|---:|---:|---:|---:|
| 8 | `964bf908e199d5b3` | tandem | 3.031 | 0.07365 | -353 | 5293 |
| 16 | `63ac52afeb33ddd7` | conventional | 0.5361 | 1.147 | -858.5 | 575.4 |
| 32 | `0ee7f4dbc1064e5f` | v-tail | -0.05862 | 2.293 | 2504 | 2581 |

### Fresh truth

All 2,292 random-holdout designs were regenerated with neutral controls and β = 0. The direct α = 0 derivative uses a centered ±0.015° difference. The fp16 check casts the same freshly computed coefficients to half and promotes them before taking slopes. It isolates quantization with system, design and angle held fixed.

| Paired absolute difference | Finite / total | p50 (% MAC) | p95 (% MAC) |
|---|---:|---:|---:|
| Fresh fp32 secant vs staged native target | 4,236/4,236 | 0.000 | 0.000 |
| Fresh fp16 secant vs staged regular target | 2,640/2,640 | 0.000 | 0.000 |
| Controlled fp16 round-trip vs fresh fp32 secant | 6,876/6,876 | 0.033 | 0.495 |
| Controlled fp16 round-trip, original top 5% | 344/344 | 0.233 | 2.627 |
| Direct α = 0 vs fresh fp32 secant | 6,876/6,876 | 0.657 | 5.945 |
| Direct α = 0 vs fresh fp32 secant, original top 5% | 344/344 | 4.776 | 129.587 |
| Direct α = 0 step-halving check | 6,876/6,876 | 0.000 | 0.004 |
| Unchanged model vs direct α = 0 truth | 6,876/6,876 | 2.853 | 34.601 |

### Random-holdout paired comparisons

The 95% percentile intervals use 512 paired resamples of whole designs and quantify finite-cohort variation for these checkpoints.

| Change | Difference in p95 (percentage points MAC) | 95% interval |
|---|---:|---:|
| production-pilot → warm-control | +0.158 | [-1.018, +0.916] |
| production-pilot → warm-weight2 | -0.866 | [-1.956, +0.416] |
| production-pilot → warm-smallmac3 | +0.553 | [-0.987, +2.038] |
| warm-control → warm-weight2 | -1.024 | [-2.164, +0.633] |
| warm-control → warm-smallmac3 | +0.395 | [-0.812, +1.758] |
| warm-weight2 → warm-smallmac3 | +1.419 | [-0.689, +2.925] |

### Comparison on the same truth-only trim cohort

| Checkpoint | Points | p95 (% MAC) |
|---|---:|---:|
| production-pilot.pt | 1,350 | 6.542 |
| warm-control.pt | 1,350 | 6.328 |
| warm-weight2.pt | 1,350 | 6.353 |
| warm-smallmac3.pt | 1,350 | 6.842 |

