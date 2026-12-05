"""Render the local Phase A dashboard and paired replay from a run directory."""

import argparse
import json
from pathlib import Path
from shutil import copyfile, copytree

ASSETS = Path(__file__).parent
SIM_REPLAYS = ASSETS.parents[1] / "sim" / "replays"
BEST_PILOT = ASSETS.parents[1] / "runs" / "pilot" / "best"


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def render(template, target, data):
    document = (ASSETS / template).read_text()
    # The payload is inline so the viewer works offline and via file://.
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    target.write_text(document.replace("/* PHASE_A_DATA */", payload))
    return target


def stage_report(evals, stages):
    baseline, *candidates = evals
    lines = ["# Phase A authority evaluations", "",
             ("Values are deterministic LQR → pilot on identical held-out flights. Capture time is the median "
              "among captured point flights. Saturation is the fraction of live 100 Hz ticks at a command limit.")]

    def pair(a, b, read, show):
        return " → ".join(show(read(row)) for row in (a, b))

    def decimal(value):
        return "—" if value is None else f"{value:.2f}"

    def captures(row):
        return f"{row['waypoint_captures']}/{row['waypoint_flights']}" if row["waypoint_flights"] else "—"

    def percent(value):
        return f"{value:.1%}"

    for stage in stages:
        selected_score = stage["accepted_score"]
        stage_evals = [row for row in candidates if row["authority"] == stage["authority"]]
        row = next((row for row in stage_evals if row["passes_lqr"] and row["score"] == selected_score),
                   stage_evals[-1])
        authority = f"{stage['authority']:.0%}"
        decision = "accepted" if selected_score is not None else f"retained {stage['retained_authority']:.0%}"
        lines.extend(["", f"## {authority} authority, update {row['update']}", "",
                      f"Panel score {decimal(baseline['score'])} → {decimal(row['score'])} m. Stage {decision}.", "",
                      ("| Map | Scenario | Flights | Cross-track p95 (m) | Point captures | Capture p50 (s) | "
                       "Physical | Ground | Structural | Model exit | Nonfinite | Saturation |"),
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for terrain, result in row["maps"].items():
            variants = [entry["overall"] for entry in (baseline["maps"][terrain], result)]
            all_flights = [{"All flights": entry["combined"], **entry["scenarios"]} for entry in variants]
            for scenario in all_flights[0]:
                a, b = [entry[scenario] for entry in all_flights]
                cells = [terrain.replace("_", " "), scenario, str(a["flights"]),
                         pair(a, b, lambda x: x["cross_track_m_p50_p95"][1], decimal),
                         pair(a, b, captures, str), pair(a, b, lambda x: x["waypoint_capture_s"][0], decimal),
                         pair(a, b, lambda x: x["physical_termination_rate"], percent)]
                cells.extend(" → ".join(percent(entry["physical_rates_by_reason"][reason]) for entry in (a, b))
                             for reason in ("ground", "structural", "model_exit", "nonfinite"))
                cells.append(pair(a, b, lambda x: x["saturation_rate"], percent))
                lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build(run, publish=None):
    best = run / "best"
    selection = json.loads((best / "selection.json").read_text())
    stage_path = run / "stages.json"
    stages = json.loads(stage_path.read_text()) if stage_path.is_file() else []
    evals = read_jsonl(run / "evals.jsonl")
    dashboard = render("dashboard.html", run / "dashboard.html", {
        "metrics": read_jsonl(run / "metrics.jsonl"),
        "evals": evals,
        "selection": selection,
        "stages": stages,
    })
    replay_data = {
        "maps": json.loads((best / "replays.json").read_text()), "selection": selection,
    }
    rejected = run / "candidate-replay.json"
    if selection["authority"] == 0 and rejected.is_file():
        replay_data = json.loads(rejected.read_text())
    replay = render("replay.html", run / "pilot_phaseA.html", replay_data)
    if stages:
        (run / "stage-evaluations.md").write_text(stage_report(evals, stages))
    if publish is not None:
        publish.mkdir(parents=True, exist_ok=True)
        copyfile(dashboard, publish / "pilot_dashboard.html")
        copyfile(replay, publish / "pilot_phaseA.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--publish", action="store_true", help=f"refresh {SIM_REPLAYS}")
    args = parser.parse_args()
    build(args.run, SIM_REPLAYS if args.publish else None)
    if args.publish and (args.run / "best").resolve() != BEST_PILOT.resolve():
        copytree(args.run / "best", BEST_PILOT, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
