"""Render the Airleague deck figures from the current local run logs."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from html import escape
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
RUNS = ROOT / "runs"
PULL = RUNS / "pres-data"
ARCHIVE = ROOT / "train/results/2026-12-05"
LEAGUE = ROOT / "train/league"
DIAGNOSIS = LEAGUE / "residual_collapse.md"
ANTIOCH_CONFIG = RUNS / "league-antioch8/run_config.json"

BG, INK = "#0f1115", "#e8e6e1"
BLUE, ORANGE = "#4aa3ff", "#ff8a3d"
GREEN, RED, GRAY = "#3ccf91", "#ff5c5c", "#8a8f98"
GRID, ROW = "#2b2e35", "#171a20"
BODY = 21  # Matplotlib points at 100 dpi, or just over 29 slide pixels.
SIDES = ("fixedwing", "quad")
SIDE_NAMES = ("Fixed-wing", "Quad")
SIDE_COLORS = (BLUE, ORANGE)
SOLID, DASH, DOT = "-", (0, (4, 2)), (0, (1, 1.5))


@dataclass(frozen=True)
class Run:
    name: str
    path: Path
    rows: list[dict]
    color: str
    marker: str
    linestyle: object


@dataclass(frozen=True)
class Search:
    path: Path
    rows: list[dict]
    starts: int

    @property
    def label(self):
        return self.path.parent.name.removeprefix("codesign-")


def read_rows(path):
    lines = path.read_text().splitlines(keepends=True)
    rows = []
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            if index == len(lines) and not line.endswith("\n"):
                print(f"Skipping a partial final record in {path.relative_to(ROOT)}")
                break
            raise ValueError(f"{path.relative_to(ROOT)}:{index}: {error}") from error
    return rows


def blocks(path, phase):
    runs = []
    for row in read_rows(path):
        if row.get("phase") != phase:
            continue
        if not runs or row["update"] == 1:
            runs.append([])
        runs[-1].append(row)
    return runs


def outcomes(row, side):
    counts = Counter()
    for summary in row["sides"][side].get("maps", {}).values():
        by_outcome = summary.get("outcomes", {})
        completed = sum(count for outcome, count in by_outcome.items() if outcome != "ongoing")
        if completed != summary.get("episodes", completed):
            raise ValueError(f"Update {row['update']}, {side}: outcome counts disagree with episodes")
        counts.update({outcome: count for outcome, count in by_outcome.items() if outcome != "ongoing"})
    return counts


def completed(row, side):
    return sum(outcomes(row, side).values())


def rate(row, side, keys):
    counts = outcomes(row, side)
    n = sum(counts.values())
    return (sum(counts[key] for key in keys) / n if n else math.nan), n


def both_sides_guarded(rows):
    return all(not row["sides"][side].get("frozen") for row in rows for side in SIDES) and all(
        any(row["sides"][side].get("optimizer_steps", 0) > 1 for row in rows) for side in SIDES
    )


def antioch_run(pulled):
    pulled_path = PULL / "antioch.jsonl"
    local_path = ANTIOCH_CONFIG.with_name("metrics.jsonl")
    latest = pulled[-1]
    if both_sides_guarded(latest):
        # A local mirror can be ahead of the pull. Only extend a matching run.
        if local_path.exists():
            local = blocks(local_path, "league")[-1]
            same_run = all(outcomes(local[0], side) == outcomes(latest[0], side) for side in SIDES)
            if same_run and both_sides_guarded(local) and len(local) > len(latest):
                return local_path, local
        return pulled_path, latest
    local = blocks(local_path, "league")[-1]
    if not both_sides_guarded(local):
        raise ValueError("The Antioch pull and its 24,576-lane local mirror lack a guarded both-sides block")
    print("Antioch pull ends with a different run. Using runs/league-antioch8/metrics.jsonl.")
    return local_path, local


def load_runs(pulled):
    antioch_path, antioch_rows = antioch_run(pulled)
    main = PULL / "aether-league-main/metrics.jsonl"
    nores = PULL / "aether-league-nores/metrics.jsonl"
    fixed = PULL / "aether-league-kl/metrics.jsonl"
    return [
        Run("Old aether · residual on", main, blocks(main, "league")[-1], RED, "o", DASH),
        Run("Old aether · residual off", nores, blocks(nores, "league")[-1], GRAY, "^", DOT),
        Run("Fixed aether", fixed, blocks(fixed, "league")[-1], GREEN, "o", SOLID),
        Run("Fixed Antioch", antioch_path, antioch_rows, INK, "D", DASH),
    ]


def load_searches():
    searches = []
    for path in sorted(RUNS.glob("codesign-*/generations.jsonl")):
        rows = read_rows(path)
        if not rows:
            continue
        report = path.with_name("report.md")
        starts = re.search(r"Each airframe flew ([\d,]+) starts per map", report.read_text())
        if starts is None:
            raise ValueError(f"Missing starts per map in {report.relative_to(ROOT)}")
        searches.append(Search(path, rows, int(starts[1].replace(",", ""))))
    if not searches:
        raise ValueError("No co-design generation records found")
    return sorted(searches, key=lambda search: (-len(search.rows), search.label))


def canvas(headline, subtitle):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    fig.text(.052, .951, headline, fontsize=39, weight="bold", va="top")
    fig.text(.053, .878, subtitle, fontsize=BODY, color=INK, va="top")
    return fig, {}


def axes(fig, bounds, title, color=INK):
    ax = fig.add_axes(bounds, facecolor=BG)
    ax.set_title(title, loc="left", fontsize=24, weight="bold", color=color, pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.tick_params(axis="both", colors=INK, labelsize=BODY, length=0, pad=9)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(GRID)
    return ax


def handle(label, color, marker="o", linestyle=SOLID):
    return Line2D([], [], label=label, color=color, marker=marker, linestyle=linestyle,
                  linewidth=2.6, markersize=7)


def legend(fig, handles, y=.829, x=.053, columns=None):
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y), borderaxespad=0,
               frameon=False, ncol=columns or len(handles), fontsize=BODY, handlelength=2,
               columnspacing=1.25, handletextpad=.55, labelcolor="linecolor")


def footer(fig, message):
    fig.text(.053, .025, message, fontsize=BODY, color=GRAY, va="bottom")


def plot(ax, tips, xs, ys, labels, *, color, marker="o", linestyle=SOLID):
    ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=2.6, zorder=3)
    for x, y, label in zip(xs, ys, labels, strict=True):
        if not math.isfinite(y):
            continue
        point, = ax.plot(x, y, color=color, marker=marker, markersize=7,
                         linestyle="none", clip_on=False, zorder=4)
        point.set_gid(f"point-{len(tips)}")
        tips[point.get_gid()] = label


def save(fig, tips, name):
    png = OUT / f"{name}.png"
    fig.savefig(png, dpi=100)
    svg = OUT / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    source = svg.read_text()
    source = re.sub(r'width="1382\.4pt" height="777\.6pt"', 'width="1920" height="1080"', source, count=1)
    source = re.sub(r'<g id="(point-\d+)">', lambda match:
                    f'{match[0]}<title>{escape(tips[match[1]])}</title>', source)
    svg.write_text(source)
    plt.close(fig)
    print(f"Rendered {png.relative_to(ROOT)} and {svg.name}")


def selected(values, limit):
    if len(values) <= limit:
        return values
    return [values[round(i * (len(values) - 1) / (limit - 1))] for i in range(limit)]


def update_axis(ax, updates, limit=8):
    first, last = min(updates), max(updates)
    pad = max(.20, (last - first) * .03)
    ax.set_xlim(first - pad, last + pad)
    if len(updates) <= limit:
        ax.set_xticks(updates)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=limit - 1, integer=True))


def percent_axis(ax, values):
    top = max((value for value in values if math.isfinite(value)), default=0)
    tick = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(0, top or 1)
    ax.set_yticks(tick)
    ax.set_ylim(0, tick[-1] * 1.06)
    decimals = 1 if any(not math.isclose(value * 100, round(value * 100)) for value in tick) else 0
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=decimals))


def rates(ax, tips, runs, side, keys, metric, color=None):
    values = []
    for run in runs:
        updates = [row["update"] for row in run.rows]
        data = [rate(row, side, keys) for row in run.rows]
        series = [value for value, _ in data]
        labels = [f"{run.name} · {metric} · update {update} · {value:.2%} · n={n:,}"
                  for update, (value, n) in zip(updates, data, strict=True)]
        plot(ax, tips, updates, series, labels,
             color=color or run.color, marker=run.marker, linestyle=run.linestyle)
        values.extend(series)
    return values


def all_updates(runs):
    return sorted({row["update"] for run in runs for row in run.rows})


def episode_table(fig, runs, sides, top, label_color=False):
    updates = all_updates(runs)
    shown = selected(updates, 16)
    title = "Completed episodes (n) by update"
    if len(shown) < len(updates):
        title += " · SVG points contain every n"
    fig.text(.053, top, title, fontsize=BODY, weight="bold", va="center")
    left, right = .276, .943
    positions = [.61] if len(shown) == 1 else [
        left + i * (right - left) / (len(shown) - 1) for i in range(len(shown))
    ]
    header = top - .037
    for update, x in zip(shown, positions, strict=True):
        fig.text(x, header, str(update), ha="center", va="center", fontsize=BODY, color=GRAY)
    for i, (run, side) in enumerate((run, side) for run in runs for side in sides):
        y = header - .032 * (i + 1)
        if i % 2 == 0:
            fig.add_artist(plt.Rectangle((.052, y - .015), .912, .030, transform=fig.transFigure,
                                         color=ROW, linewidth=0, zorder=-1))
        side_name = "Fixed-wing" if side == "fixedwing" else "Quad"
        color = SIDE_COLORS[SIDES.index(side)] if label_color else run.color
        name = run.name.replace("Old aether · residual", "Residual").replace("Fixed ", "")
        label = f"{name} / {side_name}" if len(sides) > 1 else run.name
        fig.text(.060, y, label, fontsize=BODY, va="center", color=color)
        by_update = {row["update"]: completed(row, side) for row in run.rows}
        for update, x in zip(shown, positions, strict=True):
            n = by_update.get(update)
            fig.text(x, y, "–" if n is None else f"{n:,}", fontsize=BODY,
                     va="center", ha="center", color=GRAY if n is None else INK)


def imitation():
    paths = (ARCHIVE / "league_aether/metrics.jsonl", PULL / "antioch.jsonl")
    traces = [blocks(path, "bc")[-1] for path in paths]
    hosts = ("aether", "Antioch")
    fig, tips = canvas("Imitation loss fell for both aircraft",
                       "Behavior cloning loss on the teacher’s bounded commands")
    legend(fig, [handle(hosts[0], INK), handle(hosts[1], INK, "D", DASH)])
    for i, (side, name, color) in enumerate(zip(SIDES, SIDE_NAMES, SIDE_COLORS, strict=True)):
        ax = axes(fig, (.087 + .455 * i, .17, .415, .537), name, color)
        for j, rows in enumerate(traces):
            updates = [row["update"] for row in rows]
            losses = [row["sides"][side]["policy_loss"] for row in rows]
            plot(ax, tips, updates, losses, [
                f"{hosts[j]} · {name} · imitation update {x} · loss={y:.6g}"
                for x, y in zip(updates, losses, strict=True)
            ], color=color, marker=("o", "D")[j], linestyle=(SOLID, DASH)[j])
        if side == "quad":
            learner_refresh = [next((row for row in rows if row.get("refresh") and row.get("dagger")), None)
                               for rows in traces]
            if all(learner_refresh) and learner_refresh[0]["update"] == learner_refresh[1]["update"]:
                update = learner_refresh[0]["update"]
                ax.axvline(update, color=GRAY, linestyle=DOT, linewidth=1.3, zorder=1)
                ax.annotate("Learner-collected\nbatch refresh", (update, .89),
                            xycoords=ax.get_xaxis_transform(), xytext=(-22, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=BODY, color=INK)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.set_xlabel("Imitation update", fontsize=BODY, labelpad=11)
    footer(fig, "Each point is a logged training update. BC loss records contain no episode counts.")
    save(fig, tips, "imitation_loss")
    return paths


def league_outcomes(runs):
    fig, tips = canvas("The fixed-wing kept reaching after the PPO fix",
                       "Share of completed training episodes from each learner’s rollout pool")
    legend(fig, [handle(run.name, run.color, run.marker, run.linestyle) for run in runs], y=.847)
    metrics = (
        ("Fixed-wing reaches the marker", BLUE, "fixedwing", ("reached",)),
        ("Quad tags the fixed-wing", ORANGE, "quad", ("tagged",)),
        ("Fixed-wing own crash", BLUE, "fixedwing", ("crash_fw", "crash_both")),
        ("Quad own crash", ORANGE, "quad", ("crash_quad", "crash_both")),
    )
    updates = all_updates(runs)
    for i, (label, color, side, keys) in enumerate(metrics):
        ax = axes(fig, (.089 + .465 * (i % 2), .619 - .221 * (i // 2), .404, .138), label, color)
        values = rates(ax, tips, runs, side, keys, label)
        percent_axis(ax, values)
        update_axis(ax, updates, limit=14)
        if i < 2:
            ax.tick_params(labelbottom=False)
    episode_table(fig, runs, SIDES, top=.322)
    save(fig, tips, "league_before_after")


def trust_region(runs):
    evidence = DIAGNOSIS.read_text()
    measured, cap = map(float, re.search(
        r"after the step was \*\*([\d.]+) nats.*?against a \*\*([\d.]+)\*\* stop threshold", evidence
    ).groups())
    fig, tips = canvas("The KL guard kept PPO updates within budget",
                       "Fixed-wing optimizer readings by league update and a replay of the old first step")
    legend(fig, [handle(run.name, run.color, run.marker, run.linestyle) for run in runs])
    updates = all_updates(runs)
    configs = (("Accepted optimizer steps", "optimizer_steps"), ("Logged KL · nats", "approx_kl"))
    for i, (title, key) in enumerate(configs):
        ax = axes(fig, (.081 + .33 * i, .365, .285, .36), title)
        values = []
        for run in runs:
            xs = [row["update"] for row in run.rows]
            ys = [row["sides"]["fixedwing"][key] for row in run.rows]
            values.extend(ys)
            labels = [
                f"{run.name} · {title} · update {x} · {y:.6g} · n={completed(row, 'fixedwing'):,}"
                for row, x, y in zip(run.rows, xs, ys, strict=True)
            ]
            plot(ax, tips, xs, ys, labels, color=run.color, marker=run.marker, linestyle=run.linestyle)
        update_axis(ax, updates, limit=7)
        if i == 0:
            ax.set_ylim(0, max(values) * 1.14)
            low, high = min(values), max(values)
            interior = MaxNLocator(4, integer=True).tick_values(low, high)
            spacing = (high - low) / 6
            ax.set_yticks(sorted({low, high, *(tick for tick in interior if low + spacing < tick < high - spacing)}))
        else:
            ax.axhline(cap, color=GRAY, linewidth=1.6, linestyle=DOT)
            ax.text(.99, cap, f"{cap:g} cap", transform=ax.get_yaxis_transform(), va="bottom",
                    ha="right", fontsize=BODY, color=GRAY)
            ax.set_ylim(min(-.002, min(values)), max(cap, max(values)) * 1.19)
            ax.set_yticks(MaxNLocator(5).tick_values(0, cap)[:-1])
    fig.add_artist(plt.Rectangle((.728, .365), .232, .36, transform=fig.transFigure,
                                 color=ROW, linewidth=0, zorder=-1))
    fig.text(.746, .693, "Old first step", fontsize=25, weight="bold", va="top")
    fig.text(.744, .602, f"{measured:g}", fontsize=57, weight="bold", color=RED, va="top")
    fig.text(.747, .50, "nats after the update", fontsize=BODY, va="top")
    fig.text(.747, .438, "Saved Antioch replay", fontsize=BODY, va="top", color=GRAY)
    episode_table(fig, runs, SIDES[:1], top=.288)
    footer(fig, "Old KL was measured before each accepted step. The replay measured the old policy shift after the step.")
    save(fig, tips, "trust_region")
    return measured, cap


def fixed_runs(runs):
    fig, tips = canvas("Reach and tag rates moved across league updates",
                       "Fixed PPO · share of completed episodes in each learner’s rollout pool")
    legend(fig, [handle("Fixed-wing reaches", BLUE), handle("Quad tags", ORANGE),
                 handle("aether", INK), handle("Antioch", INK, "D", DASH)])
    ax = axes(fig, (.091, .308, .854, .452), "")
    values = rates(ax, tips, runs, "fixedwing", ("reached",), "Reach", BLUE)
    values += rates(ax, tips, runs, "quad", ("tagged",), "Tag", ORANGE)
    lower = max(0, math.floor(min(values) * 10) / 10 - .05)
    upper = min(1, math.ceil(max(values) * 10) / 10 + .05)
    ax.set_ylim(lower, upper)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    update_axis(ax, all_updates(runs), limit=14)
    episode_table(fig, runs, SIDES, top=.222, label_color=True)
    save(fig, tips, "fixed_league_matchup")


def config_lanes(path):
    return json.loads(path.read_text())["training"]["lanes"]


def throughput(runs, pulled):
    configs = [RUNS / f"league-antioch{number}/run_config.json" for number in (5, 6, 7, 8)]
    lanes = [config_lanes(path) for path in configs]
    # The first two blocks are the archived pre-fix runs. Frozen fixed-wing
    # rows identify the quad-only block even after the latest pull is appended.
    old_small, old_large = pulled[:2]
    quad_only = next(rows for rows in reversed(pulled) if rows[0]["sides"]["fixedwing"].get("frozen"))
    airframe = PULL / "aether-league-af/metrics.jsonl"
    setups = [
        (f"Antioch · {lanes[2]:,} lanes/map · quad only", quad_only, GRAY),
        (f"Antioch · {lanes[1]:,} lanes/map · old PPO", old_large, GRAY),
        (f"Antioch · {lanes[3]:,} lanes/map · fixed PPO", runs[3].rows, GREEN),
        (f"Antioch · {lanes[0]:,} lanes/map · old PPO", old_small, GRAY),
        ("aether · old PPO · residual on", runs[0].rows, GRAY),
        ("aether · old PPO · residual off", runs[1].rows, GRAY),
        ("aether · fixed PPO", runs[2].rows, GREEN),
        ("aether · fixed PPO + airframe policy", blocks(airframe, "league")[-1], GREEN),
    ]
    points = sorted(
        [(median(row["transitions_per_s"] for row in rows), label, color, len(rows))
         for label, rows, color in setups], reverse=True
    )
    fig, tips = canvas("Antioch logged the highest league throughput",
                       "Median transitions per second over the logged updates for each setup")
    ax = axes(fig, (.433, .15, .495, .647), "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.invert_yaxis()
    for i, (value, label, color, n) in enumerate(points):
        bar = ax.barh(i, value / 1000, height=.52, color=color)[0]
        bar.set_gid(f"point-{i}")
        tips[bar.get_gid()] = f"{label} · median {value:,.2f} transitions/s · {n} logged updates"
        ax.text(value / 1000 + points[0][0] / 36_000, i, f"{value / 1000:.1f}k",
                va="center", fontsize=BODY, weight="bold")
    ax.set_yticks(range(len(points)), [label for _, label, _, _ in points])
    ax.tick_params(axis="y", pad=17)
    ax.set_xlim(0, points[0][0] / 1000 * 1.16)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel("Transitions per second (thousands)", fontsize=BODY, labelpad=12)
    footer(fig, "Lane counts and the number of trained sides vary by setup.")
    save(fig, tips, "throughput")
    return configs, airframe


def codesign_n(search, row):
    games_per_design = search.starts * len(row["maps"])
    return games_per_design * row["new_passed_both"], games_per_design * row["baseline_gates"]["passed_both"]


def codesign(searches, page):
    outscored_bank = any(row["mean"] and row["mean"]["fitness"] > row["baseline"]["mean"]["fitness"]
                         for search in searches for row in search.rows)
    title = ("New airframe populations surpassed the bank mean" if outscored_bank
             else "Airframe co-design compared new populations with the bank")
    fig, tips = canvas(title,
                       "Fixed-wing fitness = reach rate minus own-crash rate on the matched search starts")
    legend(fig, [handle("New population mean", BLUE), handle("Bank mean", GRAY, "s", DASH)], y=.847)
    score = [row["mean"]["fitness"] for search in searches for row in search.rows if row["mean"] is not None]
    score.extend(row["baseline"]["mean"]["fitness"] for search in searches for row in search.rows)
    low = math.floor(min(score) * 10) / 10
    high = max(low + .1, math.ceil(max(score) * 10) / 10)
    ticks = MaxNLocator(3).tick_values(low, high)
    for i, search in enumerate(searches):
        col, row_index = i % 4, i // 4
        ax = axes(fig, (.087 + .224 * col, .563 - .365 * row_index, .202, .129), "")
        ax.set_title(search.label, loc="left", fontsize=24, weight="bold", pad=34)
        generations = [row["generation"] for row in search.rows]
        population, baseline = zip(*(codesign_n(search, row) for row in search.rows), strict=True)
        for label, ys, ns, color, marker, style in (
            ("Population mean", [row["mean"]["fitness"] if row["mean"] else math.nan
                                 for row in search.rows], population, BLUE, "o", SOLID),
            ("Bank mean", [row["baseline"]["mean"]["fitness"] for row in search.rows], baseline, GRAY, "s", DASH),
        ):
            plot(ax, tips, generations, ys, [
                f"{search.label} · {label} · generation {x} · fitness={y:.4f} · n={n:,}"
                for x, y, n in zip(generations, ys, ns, strict=True)
            ], color=color, marker=marker, linestyle=style)
        ax.set_yticks(ticks)
        ax.set_ylim(ticks[0] - .01, ticks[-1] + .01)
        if col:
            ax.tick_params(labelleft=False)
        update_axis(ax, generations)
        # Align exact population counts with their markers. Dense runs turn
        # the labels vertically so the body font stays at slide size.
        visible = selected(generations, 12)
        ax.tick_params(labelbottom=False)
        xform = ax.get_xaxis_transform()
        tick_labels = selected(generations, 6)
        for x in tick_labels:
            ax.text(x, -.065, str(x), transform=xform, ha="center", va="top", fontsize=BODY, color=GRAY)
        for x, n in zip(generations, population, strict=True):
            if x not in visible:
                continue
            ax.text(x, -.315, f"{n:,}", transform=xform, ha="center", va="top", fontsize=BODY,
                    color=BLUE, rotation=90 if len(visible) > 5 else 0)
        if len(set(baseline)) == 1:
            label = f"Bank n={baseline[0]:,} per point"
        else:
            label = "Bank n varies · see SVG points"
        ax.text(.0, 1.035, label, transform=ax.transAxes, va="bottom", fontsize=BODY, color=GRAY)
    footer(fig, "Below each plot, generation is gray and population episodes (n) are blue. SVG points give exact values.")
    name = "codesign_fitness" if page == 1 else f"codesign_fitness_{page}"
    save(fig, tips, name)
    return name


def link(path, name=None):
    return f"[{name or path.relative_to(ROOT)}]({os.path.relpath(path, OUT)})"


def write_readme(runs, bc, replay, throughput_inputs, searches, pulled_latest):
    measured, cap = replay
    configs, airframe = throughput_inputs
    main, _, kl, antioch = runs
    pulled = PULL / "antioch.jsonl"
    antioch_sources = [link(antioch.path, "Antioch plotted block"), link(ANTIOCH_CONFIG, "Antioch run configuration")]
    if antioch.path != pulled:
        antioch_sources.append(link(pulled, "Antioch presentation pull"))
    run_sources = [link(run.path, run.name) for run in runs[:3]] + antioch_sources
    last = main.rows[-1]
    old_end, _ = rate(last, "fixedwing", ("reached",))
    fixed_rates = [rate(row, "fixedwing", ("reached",))[0] for row in kl.rows]
    fixed_tags = [rate(row, "quad", ("tagged",))[0] for row in kl.rows]
    entries = [
        ("imitation_loss", "Training loss fell for both aircraft on aether and Antioch, with quad loss "
         "rising at the learner-collected data refresh before declining again.",
         [link(bc[0], "aether BC updates"), link(bc[1], "Antioch BC updates"),
          link(LEAGUE / "imitation.py", "BC objective")]),
        ("league_before_after",
         f"The residual-on run ended at {old_end:.1%} fixed-wing reach, while fixed aether ranged "
         f"from {min(fixed_rates):.1%} to {max(fixed_rates):.1%} reach across its logged updates.",
         run_sources + [link(LEAGUE / "rollout.py", "Rollout accounting")]),
        ("trust_region",
         f"A saved pre-fix step shifted the policy by {measured:g} nats, while fixed-run logs can be read "
         f"against the {cap:g}-nat cap.",
         run_sources + [link(DIAGNOSIS, "Checkpoint replay and KL budget"),
                        link(ROOT / "train/ppo.py", "Optimizer logging")]),
        ("fixed_league_matchup",
         f"Fixed aether’s reach rate ranged from {min(fixed_rates):.1%} to {max(fixed_rates):.1%} and "
         f"its tag rate ranged from {min(fixed_tags):.1%} to {max(fixed_tags):.1%} in separate learner pools.",
         run_sources[2:] + [link(LEAGUE / "rollout.py", "Rollout accounting")]),
        ("throughput", "Antioch logged the highest median league throughput across these setups.",
         run_sources + [link(pulled, "Historical Antioch blocks"), link(airframe, "aether airframe-policy run")]
         + [link(path, path.parent.name + " configuration") for path in configs]),
    ]
    for name, page in searches:
        main_search = page[0]
        last_mean = next((row for row in reversed(main_search.rows) if row["mean"] is not None), None)
        takeaway = (
            f"The {main_search.label} population mean reached {last_mean['mean']['fitness']:.3f} at its latest "
            f"scored generation, against a bank mean of {last_mean['baseline']['mean']['fitness']:.3f}."
            if last_mean else f"The {main_search.label} run has bank scores and no scored new proposals so far."
        )
        entries.append((
            name, takeaway,
            [f"{search.label} ({link(search.path, 'generations')}, "
             f"{link(search.path.with_name('report.md'), 'starts per map')})" for search in page]
            + [link(ROOT / "train/codesign/__main__.py", "Population and bank definitions")],
        ))
    table = "\n".join(
        f"| [{name.replace('_', ' ').capitalize()}]({name}.png) · [SVG]({name}.svg) | "
        f"{takeaway} | {' · '.join(sources)} |" for name, takeaway, sources in entries
    )
    local_updates = len(antioch.rows)
    if antioch.path == pulled:
        source_note = "The final block of the pulled Antioch log supplies the guarded both-sides results."
    elif both_sides_guarded(pulled_latest):
        source_note = f"The local Antioch mirror has the longer matching both-sides block ({local_updates} updates)."
    else:
        source_note = (
            "The pulled Antioch log ends with the quad-only run in this snapshot. The local 24,576-lane run "
            f"supplies the both-sides results ({local_updates} logged update{'s' if local_updates != 1 else ''})."
        )
    (OUT / "README.md").write_text(f"""# Airleague training figures

Run from the repository root after refreshing the input logs.

```sh
uv run --no-sync python -m docs.pitch.figures.curves.make
```

The command refreshes the 1920 × 1080 PNGs, vector SVGs and this source index.

| Figure | Takeaway | Data sources |
| --- | --- | --- |
{table}

## Reading the figures

- League runs split at update 1. The aether residual-on comparison uses the final contiguous block. {source_note}
- League rates pool counts over both maps within each learner and update. Each denominator is the sum of terminal outcomes during collection. Crashes include the simulator’s foul outcomes and count `crash_both` for either learner. The first row describes collection with the starting weights. Rates depend on the rollout window and opponent pool. [Rollout window analysis]({os.path.relpath(LEAGUE / "rollout_gap.md", OUT)})
- The trust-region chart zooms in on logged KL. The old logger reports pre-step KL. The {measured:g}-nat callout is an independent post-step measurement from a saved Antioch checkpoint, shown separately from the per-update series. The {cap:g}-nat line marks the acceptance cap. The post-fix trace shows the logged accepted-step KL statistic.
- Throughput bars take the median of `transitions_per_s` over each selected league block. Throughput counts map × trained side × lanes × rollout length per elapsed update second. It reflects the complete setup.
- Co-design compares the mean of newly scored, gate-passing proposals with the mean of the scored site bank. Each `n` counts design-episode observations on both maps. Designs and generations reuse matched starts, so these counts include repeated starts. The search log records means rather than per-episode outcomes.
- SVG data markers carry exact values and episode counts where available. PNG count tables show the observed denominators and sample columns if a refreshed run is too long to show all of them at slide size. The BC records contain decision-level loss summaries.
""")


def main():
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": BODY, "text.color": INK,
        "axes.labelcolor": INK, "svg.hashsalt": "airleague-curves",
    })
    pulled = blocks(PULL / "antioch.jsonl", "league")
    runs = load_runs(pulled)
    searches = load_searches()
    bc = imitation()
    league_outcomes(runs)
    replay = trust_region(runs)
    fixed_runs(runs[2:])
    throughput_inputs = throughput(runs, pulled)
    pages = []
    for start in range(0, len(searches), 8):
        page = searches[start:start + 8]
        pages.append((codesign(page, start // 8 + 1), page))
    write_readme(runs, bc, replay, throughput_inputs, pages, pulled[-1])


if __name__ == "__main__":
    main()
