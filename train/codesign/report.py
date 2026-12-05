"""Write the generation ledger, airframe comparison, and fitness chart."""

import json
from pathlib import Path

import torch

from aerodeck.grammar.design import DESIGN_SPEC, RAW_FIELDS


def atomic_text(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def render(out, rows, statuses):
    from aerodeck.validate.gallery import render_aircraft

    for role, row in rows:
        title = "Baseline best" if role == "baseline" else "Evolved best"
        temp = out / f".{role}.tmp.png"
        render_aircraft(
            row["raw"].numpy(),
            temp,
            title=title,
            subtitle=f"Fitness {row['fitness']:+.3f} · {statuses[role]}",
        )
        temp.replace(out / f"{role}.png")


def chart(out, history):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(8.5, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    generations = [row["generation"] for row in history]
    for label, values, style, color in (
        ("Baseline mean", [row["baseline"]["mean"] for row in history], "--", "#5c6470"),
        ("Baseline best", [row["baseline"]["best"] for row in history], ":", "#293f54"),
        ("Candidate mean", [row["mean"] for row in history], "--", "#188074"),
        ("Evolved best", [row["evolved_best"] for row in history], "-", "#0a5347"),
    ):
        scores = [row["fitness"] if row else float("nan") for row in values]
        ax.plot(generations, scores, style, color=color, marker="o", label=label)
    ax.set(xlabel="Generation", ylabel="Reach rate − own-crash rate", title="Fixed-wing airframe fitness")
    ax.set_xlim(generations[0] - 0.5, generations[-1] + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    ax.grid(axis="y", alpha=0.24)
    ax.legend(loc="best")
    temp = out / ".fitness.tmp.png"
    fig.savefig(temp, dpi=150)
    temp.replace(out / "fitness.png")


def fitness(row):
    return f"{row['fitness']:+.3f}" if row is not None else "—"


def measurement(value):
    return f"{value:.3f}" if value is not None else "—"


def markdown(state, rows, statuses):
    history = state["history"]
    settings = state["metadata"]["settings"]
    final = history[-1]
    lines = [
        "# Fixed-wing airframe co-design",
        "",
        (
            "Fitness is reach rate minus fixed-wing own-crash rate. Every scored airframe passed the "
            "league pool's surrogate gates at both map densities. Both brains use deterministic mode "
            "actions. Each map reuses the same start IDs across airframes and generations. "
            "The league timeout derives from the baseline bank, and the simulator derives the shared "
            "marker-height band from the registered geometry for each batch."
        ),
        "",
        (
            f"The baseline used {final['baseline_gates']['passed_both']} site-bank designs that passed "
            f"at both densities. Each airframe flew {settings['games']} starts per map. "
            "Selection and reporting use the same start panel."
        ),
        "",
        "[Fitness chart](fitness.png)",
        "",
        "## Generations",
        "",
        (
            "| Gen | New passed / proposed | Baseline mean | Baseline best | Candidate mean | Candidate best | "
            "Evolved best | Evaluation (s) | Generation (s) |"
        ),
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in history:
        lines.append(
            f"| {row['generation']} | {row['new_passed_both']} / {row['proposals']} | "
            f"{fitness(row['baseline']['mean'])} | {fitness(row['baseline']['best'])} | "
            f"{fitness(row['mean'])} | {fitness(row['best'])} | {fitness(row['evolved_best'])} | "
            f"{row['evaluation_seconds']:.2f} | {row['seconds']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Final head-to-head",
            "",
            "| Airframe | Design hash | Fitness | Reach | Quad hit | Own crash | Timeout | Quad crash | Truth status |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for role, row in rows:
        lines.append(
            f"| [{role.capitalize()}]({role}.png) | `{row['hash']}` | {fitness(row)} | "
            f"{row['reach']:.1%} | {row['quad_hit']:.1%} | {row['crash']:.1%} | {row['timeout']:.1%} | "
            f"{row['quad_crash']:.1%} | {statuses[role]} |"
        )
    if len(rows) == 1:
        lines.extend(["", "No evolved proposal passed the gates on both maps."])
    lines.extend(
        [
            "",
            "## Airframe measurements",
            "",
            (
                "| Map | Airframe | Layout | Span (m) | Area (m²) | Aspect ratio | Mass (kg) | "
                "V_S (m/s) | V_omax (m/s) | Peak observed load (g) |"
            ),
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    dimensions = ("span_m", "area_m2", "aspect_ratio", "mass_kg", "v_s_m_s", "v_omax_m_s", "max_load_g")
    row_lookup = dict(rows)
    for name in row_lookup["baseline"]["by_map"]:
        for role, row in rows:
            data = row["by_map"][name]
            values = " | ".join(measurement(data[key]) for key in dimensions)
            lines.append(f"| {name} | {role.capitalize()} | {data['layout']} | {values} |")
        if "evolved" in row_lookup:
            base = row_lookup["baseline"]["by_map"][name]
            evolved = row_lookup["evolved"]["by_map"][name]
            changes = " | ".join(
                f"{evolved[key] - base[key]:+.3f}" if evolved[key] is not None and base[key] is not None else "—"
                for key in dimensions
            )
            layout = (
                evolved["layout"] if evolved["layout"] == base["layout"] else f"{base['layout']} → {evolved['layout']}"
            )
            lines.append(f"| {name} | Evolved − baseline | {layout} | {changes} |")

    lines.extend(
        [
            "",
            "Peak load is the maximum measured in the games. Speed and mass come from the surrogate decks.",
            "",
            "## Distribution movement",
            "",
        ]
    )
    if "distribution_layout_mix" in final:
        lines.extend(["| Layout | Initial share | Final share |", "| --- | ---: | ---: |"])
        for layout, share in state["initial_distribution_layout_mix"].items():
            final_share = final["distribution_layout_mix"][layout]
            if share or final_share:
                lines.append(f"| {layout} | {share:.1%} | {final_share:.1%} |")
        lines.append("")
    lines.extend(["| Raw field | Unit | Initial mean | Final mean | Change |", "| --- | --- | ---: | ---: | ---: |"])
    for field in DESIGN_SPEC:
        initial = state["initial_distribution_mean"][field.name]
        value = final["distribution_mean"][field.name]
        if value != initial:
            lines.append(f"| {field.name} | {field.unit} | {initial:.6g} | {value:.6g} | {value - initial:+.6g} |")
    lines.extend(
        [
            "",
            "## OPEN settings",
            "",
            (
                f"Population {settings['population']}, games per map {settings['games']}, baseline sample "
                f"{'full' if settings['all_baseline'] else settings['baseline_size']}, "
                f"mutation scale {settings['mutation_scale']:g}, elite fraction {settings['elite_fraction']:g}, "
                f"truth top-k {settings['top_k']}, and the generation or wall-time budget."
            ),
            "",
        ]
    )
    if state["truth"]:
        lines.extend(["## Truth checks", ""])
        for record in history:
            for key, status in record["truth"].items():
                lines.append(f"- Generation {record['generation']}, `{key}` · {status}")
        lines.append("")
    return "\n".join(lines)


def publish(out: Path, state):
    history = state["history"]
    atomic_text(out / "generations.jsonl", "".join(json.dumps(row, allow_nan=False) + "\n" for row in history))
    rows = [("baseline", state["baseline_best"])]
    if state["evolved_best"] is not None:
        rows.append(("evolved", state["evolved_best"]))
    statuses = {role: state["truth"].get(row["hash"], "unchecked at both densities") for role, row in rows}
    best = {
        "raw": torch.stack([row["raw"] for _, row in rows]),
        "raw_fields": list(RAW_FIELDS),
        "design_hash": [row["hash"] for _, row in rows],
        "score": torch.tensor([row["fitness"] for _, row in rows]),
        "roles": [role for role, _ in rows],
        "truth_status": statuses,
        "details": {role: {key: val for key, val in row.items() if key != "raw"} for role, row in rows},
        "metadata": state["metadata"],
    }
    temporary = out / ".best.tmp.pt"
    torch.save(best, temporary)
    temporary.replace(out / "best.pt")
    atomic_text(out / "report.md", markdown(state, rows, statuses))
    chart(out, history)
    render(out, rows, statuses)
