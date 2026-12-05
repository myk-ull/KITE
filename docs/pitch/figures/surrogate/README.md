# Aerodeck figures

Each figure has a 1920 × 1080 PNG and a vector SVG.

| Figure | Takeaway | Data sources |
| --- | --- | --- |
| [Design to deck](01-design-to-deck.png) · [SVG](01-design-to-deck.svg) | The ensemble trains on 71,961 of the 90,112 reference-generated designs, and the runtime combines the learned coefficient tables with mass and propulsion to simulate a fixed-wing at 100 Hz. | [Bulk1 dataset](../../../../aerodeck/REPORT.md#what-exists-now), [deployment ensemble](../../../../aerodeck/checkpoints/README.md), [training recipe](../../../../aerodeck/README_learning.md#rl-trust-region), [training count](../../../../aerodeck/validate/reports/production_v2/trust_region.md#coverage-by-layout), [deck architecture and truth generator](../../../plan-aerodeck.md), [physics tick decision](../../../plan-sim.md#5-clock-requirement-4) |
| [Accuracy vs reference](02-accuracy-vs-reference.png) · [SVG](02-accuracy-vs-reference.svg) | On 7,106 finite random-holdout pairs, the production model's maximum lift-to-drag error was 0.43 at the median and 1.70 at the 95th percentile. | [Paired profile report](../../../../aerodeck/validate/reports/production_v2/profiles/bulk1-test-random-paired.md#paired-maximum-ld-error-distribution), [paired values](max-ld-pairs.csv.gz), [coefficient and stability acceptance report](../../../../aerodeck/validate/reports/production_v2/acceptance.md) |
| [Calibrated trust region](03-trust-region.png) · [SVG](03-trust-region.svg) | The calibrated filter retained 3.58% of fresh geometrically valid Sobol designs, and three sign checks fell short of the diagnostic agreement threshold in the independent audit. | [Calibration report](../../../../aerodeck/validate/reports/production_v2/trust_region.md), [calibration counts and current allow-list](../../../../aerodeck/validate/reports/production_v2/trust_region.json), [pre-filter and training gate](../../../plan-aerodeck.md#84-trust-region-for-rl-v02-2026-12-05) |
| [Truth confirmation](04-truth-confirmation.png) · [SVG](04-truth-confirmation.svg) | Candidates are regenerated and checked at their map's density, with 233 of 512 checked designs confirmed for the Blue Mountains snapshot and 190 of 512 for sea level. | [Published bank snapshots](../../../../fixedwing/bank/truth_check.md#bank-snapshots), [bank densities and runtime gate](../../../../fixedwing/bank/README.md), [truth confirmation spec](../../../plan-aerodeck.md#85-rl-gate-v03-2026-12-05-supersedes-84-as-the-gate-for-training) |
| [Build and lookup speed](05-build-and-lookup-speed.png) · [SVG](05-build-and-lookup-speed.svg) | The RTX 3090 processed a 4,096-design batch in 138 ms, and one force and moment evaluation across that batch took 1.18 ms. | [CPU reference generation budget](../../../../aerodeck/validate/reports/production_v1/m1_aether.md#generation-budget), [GPU aero-deck benchmark](../../../../aerodeck/validate/reports/production_v2/perf.md), [simulator lookup profiling](../../../../sim/perf.md) |

The historical production checkpoint `production-drag.pt` is the source for the accuracy and GPU timing slides. The all-layouts `deploy-all.pt` checkpoint is the source for the trust calibration. The coverage percentages come from the original calibration across all trained layouts. The active bank uses the narrower allow-list. The bank snapshots show joint passes among the rows checked at each site and use separate candidate cohorts. “Truth” refers to AeroBuildup with NeuralFoil. The [generator anchor review](../../../../aerodeck/validate/reports/m0_gate_review.md) records differences from published aircraft data.

The GPU throughput is batch size divided by the median full-build time, including trim and labels, with the controller disabled. The CPU result measures reference table generation with 32 workers. The GPU and CPU results are separate benchmark workloads. A single force and moment evaluation and a full reference RK4 step are timed separately on the same GPU batch.

## Regenerate

From the repository root, using the existing `aero` extras for Matplotlib:

```sh
uv run --no-sync python -m docs.pitch.figures.surrogate.make
```

The module reads the current Markdown and JSON reports. Source values refresh when those reports are updated in place. The takeaways above describe the original figure set. For a newer paired-profile Parquet export, use the existing `data` extras for PyArrow and pass the export explicitly.

```sh
uv run --no-sync python -m docs.pitch.figures.surrogate.make \
  --profiles "$HOME/aerodeck-runs/profiles/bulk1-test-random-paired.parquet" \
  --refresh-pair-snapshot
```

The refresh flag saves the paired values for future default runs. The bundled gzip contains a metadata line and two columns, reference and surrogate maximum L/D, copied from finite paired rows in the source Parquet. The original Mac export above has SHA-256 `fb94dff429f801b00d022f62a0d1b0da6ed4650cbccd4d8780fd85c581cedc62`. The sibling cfsim copy records the same [Bulk1 generation](../../../../../cfsim/aerodeck/REPORT.md) and [all-layout training and calibration recipe](../../../../../cfsim/aerodeck/README_learning.md#rl-trust-region).
