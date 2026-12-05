# Airframe morphing figures

Regenerate from the repository root with `uv run --no-sync python -m sim.tools.airframe_morph`. The script uses the locally saved run data, AeroDeck geometry dependencies and vendored three.js. It exports MP4 with ffmpeg or GIF when ffmpeg is unavailable. The 3D players open offline in a WebGL browser.

## Default pitch figure

Use the [tailless hero PNG](tailless/hero.png) or [SVG](tailless/hero.svg) for the pitch.

Co-design scores are from the matched search starts used to select the designs. The main-wing parameters come from the raw design vectors. Area is trapezoidal planform area, aspect ratio is span squared divided by area, and sweep is the main-wing leading-edge angle. Mass is the AeroDeck all-up estimate. [Search scores](../../../../train/codesign/evaluation.py) · [Geometry](../../../../aerodeck/grammar/geometry.py) · [Mass model](../../../../aerodeck/analytic/mass.py) · [Mesh renderer](../../../../sim/tools/airframe_render.py)

## Tailless only · Mac

| Figure | Takeaway | Data sources |
| --- | --- | --- |
| [Video](tailless/morph.mp4) · [3D player](tailless/morph.html) | The running-best airframe goes from 0.646 to 0.688 fitness across generations 1–13. | [Generation ledger](../../../../runs/codesign-mps-tailless/generations.jsonl) · [Search state](../../../../runs/codesign-mps-tailless/state.pt) · [Best-design checkpoint](../../../../runs/codesign-mps-tailless/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-mps-tailless/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |
| [Hero PNG](tailless/hero.png) · [SVG](tailless/hero.svg) | The evolved design reached in 75.0% of matched search games versus 72.9% for the best bank baseline. | [Generation ledger](../../../../runs/codesign-mps-tailless/generations.jsonl) · [Search state](../../../../runs/codesign-mps-tailless/state.pt) · [Best-design checkpoint](../../../../runs/codesign-mps-tailless/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-mps-tailless/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |
| [Generations 1–12 PNG](tailless/generations.png) · [SVG](tailless/generations.svg) | The highest new fitness on this slide was 0.688, first recorded at generation 3. | [Generation ledger](../../../../runs/codesign-mps-tailless/generations.jsonl) · [Search state](../../../../runs/codesign-mps-tailless/state.pt) · [Best-design checkpoint](../../../../runs/codesign-mps-tailless/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-mps-tailless/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |
| [Generation 13 PNG](tailless/generations-02.png) · [SVG](tailless/generations-02.svg) | The generation 13 winner scored 0.688 fitness with 75.0% reach. | [Generation ledger](../../../../runs/codesign-mps-tailless/generations.jsonl) · [Search state](../../../../runs/codesign-mps-tailless/state.pt) · [Best-design checkpoint](../../../../runs/codesign-mps-tailless/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-mps-tailless/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |

## All layouts · Mac

| Figure | Takeaway | Data sources |
| --- | --- | --- |
| [Video](all-layouts/morph.mp4) · [3D player](all-layouts/morph.html) | The running-best airframe goes from 0.833 to 0.896 fitness across generations 1–13. | [Generation ledger](../../../../runs/codesign-mps-all/generations.jsonl) · [Search state](../../../../runs/codesign-mps-all/state.pt) · [Best-design checkpoint](../../../../runs/codesign-mps-all/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-mps-all/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |
| [Hero PNG](all-layouts/hero.png) · [SVG](all-layouts/hero.svg) | The evolved design reached in 89.6% of matched search games versus 81.2% for the best bank baseline. | [Generation ledger](../../../../runs/codesign-mps-all/generations.jsonl) · [Search state](../../../../runs/codesign-mps-all/state.pt) · [Best-design checkpoint](../../../../runs/codesign-mps-all/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-mps-all/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |
| [Generations 1–12 PNG](all-layouts/generations.png) · [SVG](all-layouts/generations.svg) | The highest new fitness on this slide was 0.875, first recorded at generation 6. | [Generation ledger](../../../../runs/codesign-mps-all/generations.jsonl) · [Search state](../../../../runs/codesign-mps-all/state.pt) · [Best-design checkpoint](../../../../runs/codesign-mps-all/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-mps-all/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |
| [Generation 13 PNG](all-layouts/generations-02.png) · [SVG](all-layouts/generations-02.svg) | The generation 13 winner scored 0.896 fitness with 89.6% reach. | [Generation ledger](../../../../runs/codesign-mps-all/generations.jsonl) · [Search state](../../../../runs/codesign-mps-all/state.pt) · [Best-design checkpoint](../../../../runs/codesign-mps-all/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-mps-all/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |

## All layouts · Aether

| Figure | Takeaway | Data sources |
| --- | --- | --- |
| [Video](aether/morph.mp4) · [3D player](aether/morph.html) | The running-best airframe goes from 0.641 to 0.672 fitness across generations 1–6. | [Generation ledger](../../../../runs/codesign-a/generations.jsonl) · [Search state](../../../../runs/codesign-a/state.pt) · [Best-design checkpoint](../../../../runs/codesign-a/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-a/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |
| [Hero PNG](aether/hero.png) · [SVG](aether/hero.svg) | The evolved design reached in 71.9% of matched search games versus 71.9% for the best bank baseline. | [Generation ledger](../../../../runs/codesign-a/generations.jsonl) · [Search state](../../../../runs/codesign-a/state.pt) · [Best-design checkpoint](../../../../runs/codesign-a/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-a/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |
| [Generations 1–6 PNG](aether/generations.png) · [SVG](aether/generations.svg) | The highest new fitness on this slide was 0.672, first recorded at generation 2. | [Generation ledger](../../../../runs/codesign-a/generations.jsonl) · [Search state](../../../../runs/codesign-a/state.pt) · [Best-design checkpoint](../../../../runs/codesign-a/best.pt) · [Per-generation candidate checkpoints](../../../../runs/codesign-a/truth) · [Input bank](../../../../fixedwing/bank/bank_v0_truth.pt) |

## League airframe policy · Aether

| Figure | Takeaway | Data sources |
| --- | --- | --- |
| [Video](league/morph.mp4) · [3D player](league/morph.html) | The mean airframe is shown from logged update 0 through 1. | [Airframe policy log](league/airframe.jsonl) · [Fitness fields](../../../../train/league/airframe.py) · [Aether training log](../../../../runs/pres-data/aether-league-af/training.log) |
| [Hero PNG](league/hero.png) · [SVG](league/hero.svg) | The shared-scale pair compares recorded mean geometry at updates 0 and 1. | [Airframe policy log](league/airframe.jsonl) · [Fitness fields](../../../../train/league/airframe.py) · [Aether training log](../../../../runs/pres-data/aether-league-af/training.log) |
| [Updates 0–1 PNG](league/generations.png) · [SVG](league/generations.svg) | Each small multiple shows the logged mean design over this part of league training. | [Airframe policy log](league/airframe.jsonl) · [Fitness fields](../../../../train/league/airframe.py) · [Aether training log](../../../../runs/pres-data/aether-league-af/training.log) |

The geometry is the policy mean after each update. Population fitness is logged for the samples drawn before the update. The log has no per-mean reach rate. [Logging order](../../../../train/league/__main__.py)

This snapshot came from `aether:~/airleague-league/runs/league-af/airframe.jsonl`. Regeneration prefers the live local pull when it contains a usable snapshot.

The animations interpolate corresponding vertices between reconstructed airframes and carry the running best forward on tied search scores. The co-design small multiples show the best new eligible proposal per generation. Each visual uses a shared scale across its designs.
