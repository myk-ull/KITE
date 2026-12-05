# Airleague pitch figures

Each PNG is 1920 × 1080 with the slide background color `#f1f1ef`. Use the slide headings below when placing the figures.

- [How often the plane reaches its target](rl_fix.png) compares the final run from the home GPU before the fix with the final cloud run after the fix. Each point is the share of finished games where the plane reached its target, pooled across both maps. [Home run](../../../../runs/pres-data/aether-league-main/metrics.jsonl) · [Cloud runs](../../../../runs/pres-data/antioch.jsonl)
- [Plane reaches its target vs. drone catches the plane](adversarial.png) uses the same fixed cloud run. Each line uses its own side’s finished games across both maps. [Cloud runs](../../../../runs/pres-data/antioch.jsonl)
- [Flight decisions simulated per second](speed.png) uses the median from the home run, the first readings at 4k and 16k parallel games per map, and the average of the first two 32k readings, about 100k. The 32k run trained only the drone. [Speed measurements](../timeline/README.md)
- [Time to build one airframe’s flight model](ai_model_speed.png) compares the physics solver’s 4.246-second median per design with the AI model’s 137.850 ms median for a GPU batch of 4,096 designs. The AI time shown divides the batch time by its size. [Physics solver measurements](../../../../aerodeck/validate/reports/production_v1/m1_aether.md) · [AI model measurements](../../../../aerodeck/validate/reports/production_v2/perf.md)
- [Average success of the airframe designs](airframe_rounds.png) shows how often the plane reaches its target, averaged across new designs in each round. The dashed line shows the average across the starting designs. Both use the same game starts on both maps. [Design rounds](../../../../runs/codesign-mps-tailless/generations.jsonl)
- [Hackathon day](timeline.png) spaces milestones evenly and labels them with Sydney times. Git records the game, safety layer, early collapse, fix and airframes evolving during games. The drone milestone is the recorded solo flight at 15:09. [Build chronology](../timeline/timeline.md) · [Flight log](../../../../real/logs/2026-12-05/README.md)
- [Start and evolved airframes](airframe_before_after.png) shows start bank row 7 (zero-based) and the best saved tailless design with one camera angle and one scale. [Starting designs](../../../../fixedwing/bank/bank_v0_truth.pt) · [Best design](../../../../runs/codesign-mps-tailless/best.pt) · [3D renderer](../../../../sim/tools/airframe_render.py)

## Regenerate

Run from the repository root on macOS with the project’s `aero` dependencies, system Helvetica and Chrome installed.

```sh
uv run --no-sync python -m docs.pitch.figures.simple.make
```
