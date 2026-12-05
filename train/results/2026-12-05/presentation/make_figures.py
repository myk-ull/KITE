"""Render the December 5 presentation snapshot from the local training records."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import NullLocator, PercentFormatter


OUT = Path(__file__).resolve().parent
RECORDS = OUT.parent
BG = "#F7F8F5"
INK = "#192B38"
MUTED = "#465D6A"
GRID = "#D8E0DE"
FIXED_WING = "#007B68"
QUAD = "#285BB1"
CRASH = "#AC4D22"
TIMEOUT = "#596875"
TEACHER = "#637987"
PALE_BLUE = "#EAF0FA"
PALE_GREEN = "#E3F1EB"
SIDES = {"fixedwing": "Fixed-wing", "quad": "Quad"}
MAPS = {"blue_mountains": "Blue Mountains", "flat": "Flat"}
OUTCOMES = {
    "reached": ("Reached marker", FIXED_WING, "o"),
    "tagged": ("Tagged", QUAD, "s"),
    "crash": ("Crash outcome", CRASH, "^"),
    "timeout": ("Timeout", TIMEOUT, "D"),
}

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 16, "text.color": INK,
    "axes.facecolor": BG, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.9, "legend.frameon": False,
})


def read_jsonl(host, filename):
    return [json.loads(line) for line in (RECORDS / f"league_{host}" / filename).read_text().splitlines()]


def slide(title, subtitle, source):
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    fig.text(0.06, 0.927, title, fontsize=37, fontweight="bold", va="top")
    fig.text(0.061, 0.84, subtitle, fontsize=18, va="top", color=MUTED)
    fig.add_artist(Line2D([0.06, 0.94], [0.075, 0.075], transform=fig.transFigure, color=GRID))
    fig.text(0.061, 0.051, source, fontsize=12, color=MUTED, va="center")
    fig.text(0.939, 0.051, "AIRLEAGUE  /  05 DEC 2026", fontsize=10, color=MUTED, va="center", ha="right")
    return fig


def save(fig, filename):
    fig.savefig(OUT / f"{filename}.png", dpi=120)
    plt.close(fig)


def panel(fig, x, title, *, y=0.20, w=0.385, h=0.47):
    ax = fig.add_axes([x, y, w, h])
    ax.set_title(title, loc="left", fontsize=22, fontweight="bold", pad=14)
    ax.tick_params(axis="both", length=0, pad=9)
    return ax


def legend(fig, entries):
    fig.legend(handles=entries, loc="upper left", bbox_to_anchor=(0.061, 0.791),
               borderaxespad=0, ncol=len(entries), fontsize=15, columnspacing=1.7)


def bc_loss(aether, antioch):
    fig = slide("Both policies learn from their teachers",
                "The fixed-wing loss stayed low on aether while the quad’s rose late in training.",
                "Source  /  Per-update training metrics · bounded-action mean squared error")
    traces = [("aether", aether, "-"), ("Antioch", antioch, "--")]
    legend(fig, [Line2D([], [], color=MUTED, linestyle=style, lw=3, label=host) for host, _, style in traces])
    dagger = next(row["update"] for row in aether if row["dagger"])

    for side, color, x in [("fixedwing", FIXED_WING, 0.115), ("quad", QUAD, 0.56)]:
        ax = panel(fig, x, SIDES[side], y=0.22, h=0.475)
        ax.set_yscale("log")
        ax.set(ylim=(0.0008, 0.18), xlim=(0, 53), xticks=[1, 10, 20, 30, 40, 50])
        ax.set_yticks([0.001, 0.003, 0.01, 0.03, 0.1], ["0.001", "0.003", "0.01", "0.03", "0.1"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y")
        if side == "fixedwing":
            ax.set_ylabel("Imitation loss (log scale)", labelpad=10)
        ax.axvspan(dagger - 0.5, 53, color=PALE_GREEN, zorder=0)
        for _, rows, linestyle in traces:
            updates = [row["update"] for row in rows]
            losses = [row["sides"][side]["policy_loss"] for row in rows]
            ax.plot(updates, losses, color=color, lw=2.7, linestyle=linestyle)
            ax.scatter(updates[-1], losses[-1], s=60, color=color,
                       facecolor=color if linestyle == "-" else BG, linewidth=2, zorder=3)

    fig.text(0.5, 0.143, "Behavior cloning update", ha="center", color=MUTED, fontsize=17)
    fig.text(0.5, 0.104, f"Shading marks aether’s DAgger phase from update {dagger}, when the copies flew the collection rollouts.",
             ha="center", color=MUTED, fontsize=13)
    save(fig, "bc_loss")


def g3_win_rates(aether, antioch):
    fig = slide("The fixed-wing copy came closest",
                "Aether’s fixed-wing met the G3 margin on both maps. Its quad was 12 points below its teacher.",
                "Source  /  G3 validation records and league gate criteria · 192 episodes per matchup and map")
    legend(fig, [
        Line2D([], [], marker="o", ls="", mfc=BG, mec=TEACHER, mew=2.2, ms=10, label="Teacher"),
        Line2D([], [], marker="o", ls="", color=INK, ms=9, label="Behavior-cloned copy"),
    ])
    checks = [("aether", aether), ("Antioch", antioch)]
    labels = [f"{host} · BC {gate['update']}\n{label}" for host, gate in checks for label in MAPS.values()]

    for side_index, (side, color, x) in enumerate([("fixedwing", FIXED_WING, 0.219), ("quad", QUAD, 0.65)]):
        ax = panel(fig, x, f"{SIDES[side]} win rate", y=0.215, w=0.288, h=0.482)
        ax.set(xlim=(0, 0.60), ylim=(3.57, -0.57), xticks=[0, 0.2, 0.4, 0.6])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_yticks(range(len(labels)), labels if side_index == 0 else [""] * len(labels))
        ax.tick_params(axis="y", pad=12)
        ax.grid(axis="x")
        ax.axhline(1.5, color=GRID, lw=1.0)
        side_matches = [(gate["maps"][name][0], gate["maps"][name][side_index + 1])
                        for _, gate in checks for name in MAPS]
        for y, (teacher, copy) in enumerate(side_matches):
            t, c = (row["win_rates"][side] for row in (teacher, copy))
            ax.plot([t, c], [y - 0.10, y + 0.10], color=GRID, lw=2.6, zorder=2)
            ax.scatter(t, y - 0.10, s=98, facecolor=BG, edgecolor=TEACHER, linewidth=2.0, zorder=3)
            ax.scatter(c, y + 0.10, s=88, color=color, zorder=3)
            ax.annotate(f"{t:.1%}", (t, y - 0.10), xytext=(0, 9), textcoords="offset points",
                        ha="center", va="bottom", fontsize=13, color=MUTED)
            ax.annotate(f"{c:.1%}", (c, y + 0.10), xytext=(0, -9), textcoords="offset points",
                        ha="center", va="top", fontsize=13, color=color, fontweight="bold")

    fig.text(0.061, 0.113, "G3 requires both copies to finish within 3 percentage points of their teachers on each map. Both runs missed the gate.",
             fontsize=14, color=MUTED)
    save(fig, "g3_win_rates")


def outcome_shares(matches):
    episodes = sum(match["episodes"] for match in matches)
    counts = {outcome: sum(match["outcomes"][outcome] for match in matches)
              for outcome in ("reached", "tagged", "timeout", "crash_fw", "crash_quad", "crash_both")}
    if sum(counts.values()) != episodes:
        raise ValueError("Terminal outcome counts do not match the episode total")
    return {
        "reached": counts["reached"] / episodes,
        "tagged": counts["tagged"] / episodes,
        "crash": sum(counts[key] for key in ("crash_fw", "crash_quad", "crash_both")) / episodes,
        "timeout": counts["timeout"] / episodes,
    }


def outcome_curves(fig, series, x, xlabel, kinds, *, xticks, labels=None):
    styles = [OUTCOMES[name] for name in kinds]
    legend(fig, [Line2D([], [], color=color, marker=marker, lw=2.6, ms=6, label=label)
                 for label, color, marker in styles])
    for i, (title, points) in enumerate(series):
        ax = panel(fig, (0.115, 0.56)[i], title, h=0.49)
        ax.set(ylim=(-0.025, 1.035), yticks=[0, 0.25, 0.50, 0.75, 1.0],
               xlim=(x[0] - 0.035 * (x[-1] - x[0]), x[-1] + 0.035 * (x[-1] - x[0])))
        ax.set_xticks(xticks, labels)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y")
        if i == 0:
            ax.set_ylabel("Share of episodes", labelpad=10)
        else:
            ax.tick_params(axis="y", labelleft=False)
        for name in kinds:
            _, color, marker = OUTCOMES[name]
            values = [point[name] for point in points]
            ax.plot(x, values, color=color, marker=marker, lw=2.6, ms=6, clip_on=False)
    fig.text(0.5, 0.126, xlabel, ha="center", color=MUTED, fontsize=16)


def league_rollouts(rows):
    updates = [row["update"] for row in rows]
    if updates != list(range(1, 15)) or {row["residual_authority"] for row in rows} != {0.05}:
        raise ValueError("Expected the recorded 14-update aether run with the residual enabled")
    fig = slide("Fixed-wing reach fell during league training",
                "Aether rollouts with the residual enabled · episodes that finished within each collection window.",
                "Source  /  Aether metrics · Blue Mountains and flat counts pooled per learner · crash includes either vehicle")
    series = []
    for side, label in SIDES.items():
        points = [outcome_shares(list(row["sides"][side]["maps"].values())) for row in rows]
        series.append((f"{label} learner", points))
    outcome_curves(fig, series, updates, "League update", ("reached", "tagged", "crash"),
                   xticks=[1, 3, 5, 7, 9, 11, 14])
    save(fig, "league_rollouts")


def league_evaluation(rows):
    checkpoints = ["bc", "league-000001", "league-000010"]
    by_label = {row["label"]: row for row in rows}
    if [by_label[label]["residual"] for label in checkpoints] != [False, True, True]:
        raise ValueError("Expected the BC checkpoint followed by two residual-enabled checkpoints")
    fig = slide("The fixed-wing reach rate fell to 0.8%",
                "Held-out games against teachers · residual enabled at both league checkpoints.",
                "Source  /  Aether anchor panel · 128 episodes per checkpoint and matchup · crash includes either vehicle")
    series = []
    for side, name in SIDES.items():
        opponent = "quad" if side == "fixedwing" else "fixedwing"
        points = [outcome_shares([match for match in by_label[label]["matches"]
                                  if match[side] == "current" and match[opponent] == "teacher"])
                  for label in checkpoints]
        series.append((f"{name} vs. {SIDES[opponent].lower()} teacher", points))
    outcome_curves(fig, series, [0, 1, 10], "Checkpoint · BC before league training", tuple(OUTCOMES),
                   xticks=[0, 1, 10], labels=["BC", "1", "10"])
    save(fig, "league_evaluation")


def throughput():
    fig = slide("Antioch reached 51.6k transitions/s",
                "Reported rates across three GPU and lane configurations.",
                "Source  /  Rates supplied in the presentation brief · aether magnitude corroborated by league metrics")
    ax = fig.add_axes([0.31, 0.22, 0.555, 0.50])
    labels = ["aether · RTX 3090", "Antioch · RTX Pro 6000\n4,096 lanes", "Antioch · RTX Pro 6000\n16,384 lanes"]
    values = [6.4, 11.9, 51.6]
    bars = ax.barh(labels, values, color=[TEACHER, QUAD, QUAD], height=0.48)
    ax.invert_yaxis()
    ax.set(xlim=(0, 57), xticks=[0, 10, 20, 30, 40, 50])
    ax.grid(axis="x")
    ax.tick_params(axis="both", length=0, pad=12, labelsize=19)
    ax.bar_label(bars, labels=[f"{value:.1f}k" for value in values], padding=11,
                 fontsize=27, fontweight="bold", color=INK)
    ax.set_xlabel("Thousands of transitions per second", fontsize=18, labelpad=15)
    save(fig, "throughput")


def safety_layer():
    fig = slide("The safety layer cut fixed-wing failures",
                "Matched simulator flights with 192 starts per map and condition.",
                "Source  /  S23 Goal safety evaluation · paired starts and noise draws")
    legend(fig, [Patch(color=CRASH, label="Before safety layer"), Patch(color=FIXED_WING, label="After safety layer")])

    def draw_counts(ax, labels, before, after, limit, ticks):
        positions = list(range(len(labels)))
        bars_before = ax.barh([y - 0.17 for y in positions], before, height=0.28, color=CRASH)
        bars_after = ax.barh([y + 0.17 for y in positions], after, height=0.28, color=FIXED_WING)
        ax.bar_label(bars_before, padding=7, fontsize=17, fontweight="bold", color=CRASH)
        ax.bar_label(bars_after, padding=7, fontsize=17, fontweight="bold", color=FIXED_WING)
        ax.set_yticks(positions, labels)
        ax.set(xlim=(0, limit), ylim=(len(labels) - 0.45, -0.55), xticks=ticks)
        ax.grid(axis="x")

    fixedwing = panel(fig, 0.222, "Fixed-wing failures", w=0.345, y=0.205, h=0.47)
    draw_counts(fixedwing, ["Blue Mountains\nNoisy fixed-wing", "Flat\nNoisy fixed-wing",
                            "Blue Mountains\nClean teachers", "Flat\nClean teachers"],
                [163, 136, 14, 14], [5, 12, 0, 0], 190, [0, 50, 100, 150])
    quad = panel(fig, 0.722, "Quad crashes", w=0.2, y=0.205, h=0.47)
    draw_counts(quad, ["Blue Mountains\nClean teachers", "Flat\nClean teachers"],
                [3, 3], [1, 4], 5.5, [0, 1, 2, 3, 4, 5])
    fig.text(0.061, 0.108, "Fixed-wing counts in the noisy runs include ground contact, structural events and model exits.",
             color=MUTED, fontsize=14)
    save(fig, "safety_layer")


def system_architecture():
    fig = slide("Dynamic in-flight recovery",
                "Concept for recovering a fixed-wing in flight with a quad, without a runway.",
                "Sources  /  System plan, simulator and stage specs, and Aerodeck validation reports")
    ax = fig.add_axes([0.06, 0.115, 0.88, 0.66])
    ax.set(xlim=(0, 14), ylim=(0, 6.35))
    ax.axis("off")

    def card(x, y, w, h, heading, detail, *, fill="white", color=INK, size=16):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.09",
                                    edgecolor=GRID, linewidth=1.0, facecolor=fill, clip_on=False))
        ax.text(x + 0.18, y + h - 0.21, heading, va="top", fontsize=size, fontweight="bold", color=color)
        ax.text(x + 0.18, y + h - 0.55, detail, va="top", fontsize=13, linespacing=1.34, color=MUTED)

    def arrow(start, end, *, two_way=False, dashed=False, curve=0):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="<|-|>" if two_way else "-|>",
                                     color=TEACHER, linewidth=1.7, mutation_scale=15, shrinkA=2, shrinkB=2,
                                     linestyle="--" if dashed else "-", connectionstyle=f"arc3,rad={curve}"))

    card(0.0, 4.32, 3.82, 1.57, "Fixed-wing control", "10 Hz brain → guarded Goal\n100 Hz LQR + optional residual", fill=PALE_GREEN, color=FIXED_WING)
    card(0.0, 2.55, 3.82, 1.57, "Quad control", "10 Hz brain → guarded Goal\n100 Hz MLP #2 low-level control", fill=PALE_BLUE, color=QUAD)
    card(4.42, 3.23, 4.20, 1.99, "Batched GPU simulator", "6-DOF fixed-wing + fitted quad\nJudges reach, tag and crash\nfrom simulated ground truth")
    card(9.25, 4.74, 4.73, 1.30, "Training league", "Teacher imitation → self-play\nFlies a truth-confirmed design bank")
    card(9.25, 3.19, 4.73, 1.19, "Aerodeck surrogate", "Design vectors → aerodynamic models\nScreens candidate airframes")
    card(9.25, 1.03, 4.73, 1.70, "Co-design loop", "Propose and score airframes\nCheck finalists with full aero tables\nFeed confirmed airframes back into sim")
    card(0.0, 0.0, 8.62, 1.56, "Stage demo design", "Tello replays the simulated fixed-wing path.\nCrazyflie demonstrates tracking with a proximity interlock.")

    arrow((3.83, 4.85), (4.41, 4.85), two_way=True)
    arrow((3.83, 3.61), (4.41, 3.61), two_way=True)
    arrow((8.63, 4.95), (9.24, 5.21), two_way=True)
    arrow((9.24, 3.79), (8.63, 3.79))
    arrow((11.61, 2.74), (11.61, 3.18))
    arrow((7.39, 3.22), (9.24, 2.04), curve=0.08, two_way=True)
    ax.text(6.53, 2.38, "Flight scores and\nconfirmed airframes", fontsize=11, color=MUTED, ha="center")
    arrow((5.47, 3.22), (5.47, 1.57), dashed=True)
    ax.text(5.26, 1.98, "Path export", fontsize=12, color=MUTED, ha="right")
    save(fig, "system_architecture")


def main():
    aether = read_jsonl("aether", "metrics.jsonl")
    antioch = read_jsonl("antioch", "metrics.jsonl")
    # Pin the displayed snapshots because the dated folder is still receiving syncs.
    bc_loss(aether[:50], antioch[:25])
    gates = [next(row for row in read_jsonl(host, "bc_validation.jsonl") if row["update"] == update)
             for host, update in [("aether", 50), ("antioch", 25)]]
    g3_win_rates(*gates)
    league_rollouts(aether[63:77])
    league_evaluation(read_jsonl("aether", "evals.jsonl"))
    throughput()
    safety_layer()
    system_architecture()


if __name__ == "__main__":
    main()
