"""Make the seven plain-language pitch figures from the local project records."""

from datetime import datetime
from pathlib import Path
from statistics import mean, median
from subprocess import run
from tempfile import TemporaryDirectory

import matplotlib as mpl

mpl.use("Agg")

from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image

from docs.pitch.figures.curves.make import PULL, ROOT, RUNS, blocks, rate, read_rows
from docs.pitch.figures.surrogate.make import AERODECK, V2, count, field, row
from docs.pitch.figures.timeline.make import SYDNEY

OUT = Path(__file__).resolve().parent
AIRFRAMES = RUNS / "codesign-mps-tailless"
WIDTH, HEIGHT, DPI = 1920, 1080, 100
BG, INK, GRID = "#f1f1ef", "#111111", "#d3d5d5"
BLUE, ORANGE = "#2a78d6", "#eb6834"
RED, GREEN, GRAY = "#d03b3b", "#1baf7a", "#8a8f98"
HELVETICA = Path("/System/Library/Fonts/Helvetica.ttc")
LABEL = 25  # Matplotlib points at 100 dpi, about 35 screen pixels.
LARGE = 32  # About 44 screen pixels.
STROKE = 3.6  # Five screen pixels.


def configure_font():
    font_manager.fontManager.addfont(HELVETICA)
    family = font_manager.FontProperties(fname=HELVETICA).get_name()
    mpl.rcParams.update({
        "font.family": family,
        "font.size": LABEL,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })


def canvas():
    return plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BG)


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    print(path.relative_to(ROOT), flush=True)


def rate_chart(last_round, round_label, ticks, ylim, right=.70):
    fig = canvas()
    ax = fig.add_axes((.105, .20, right - .105, .65), facecolor=BG)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=1.25)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(GRID)
    ax.set_xlim(.7, last_round + .3)
    ax.set_xticks([1, last_round])
    ax.set_xlabel(round_label, labelpad=22, fontsize=LABEL)
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="both", length=0, pad=13, labelsize=LABEL)
    return fig, ax


def series(ax, rounds, values, label, color, *, reference=False):
    ax.plot(rounds, values, color=color, linewidth=STROKE, clip_on=False,
            linestyle=(0, (5, 4)) if reference else "-",
            marker=None if reference else "o", markersize=9,
            markeredgecolor=BG, markeredgewidth=1.3,
            solid_capstyle="round", zorder=3 if reference else 4)
    ax.annotate(label, (rounds[-1], values[-1]), xytext=(15, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=LABEL, fontweight="bold")


def game_line(ax, records, side, outcome, label, color):
    rounds = [record["update"] for record in records]
    values = [rate(record, side, (outcome,))[0] for record in records]
    series(ax, rounds, values, label, color)


def game_charts(before, after):
    last_round = max(before[-1]["update"], after[-1]["update"])
    fig, ax = rate_chart(last_round, "Training round", [0, .25, .50], (-.018, .58), right=.76)
    game_line(ax, before, "fixedwing", "reached", "Before the fix", RED)
    game_line(ax, after, "fixedwing", "reached", "After the fix", GREEN)
    save(fig, "rl_fix")

    fig, ax = rate_chart(after[-1]["update"], "Training round", [0, .25, .50], (0, .58))
    game_line(ax, after, "fixedwing", "reached", "Plane reaches its target", BLUE)
    game_line(ax, after, "quad", "tagged", "Drone catches the plane", ORANGE)
    save(fig, "adversarial")


def speed(before, cloud):
    rate_key = "transitions_per_s"
    small, large = cloud[:2]
    widest = next(rows for rows in cloud[2:] if rows[0]["sides"]["fixedwing"].get("frozen"))
    speeds = [
        median(record[rate_key] for record in before),
        small[0][rate_key],
        large[0][rate_key],
        mean(record[rate_key] for record in widest[:2]),
    ]
    labels = ["Home GPU (RTX 3090)", "Cloud GPU, 4k games",
              "Cloud GPU, 16k games", "Cloud GPU, 32k games"]
    values = [f"{value / 1000:.1f}k" for value in speeds[:3]]
    values.append(f"≈{round(speeds[-1] / 1000, -1):.0f}k")
    fig = canvas()
    ax = fig.add_axes((.30, .16, .59, .68), facecolor=BG)
    ax.set_axis_off()
    ax.set_xlim(0, max(speeds) * 1.12)
    ax.set_ylim(3.6, -.6)
    ax.barh(range(4), speeds, height=.48, color=[GRAY, BLUE, BLUE, BLUE])
    for i, (label, value, measured) in enumerate(zip(labels, values, speeds, strict=True)):
        ax.annotate(label, (0, i), xytext=(-22, 0), textcoords="offset points",
                    ha="right", va="center")
        ax.annotate(value, (measured, i), xytext=(15, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=LARGE, fontweight="bold")
    save(fig, "speed")


def ai_model_speed():
    physics_report = (AERODECK / "validate/reports/production_v1/m1_aether.md").read_text()
    gpu_report = (V2 / "perf.md").read_text()
    physics_seconds = float(field(physics_report, r"Per-design elapsed time.*?Median ([0-9.]+) s"))
    batch_size = count(field(gpu_report, r", batch ([0-9,]+), Torch"))
    batch_ms = float(row(gpu_report, "Build including trim and labels")[0])
    ai_seconds = batch_ms / (1000 * batch_size)
    multiple = round(physics_seconds / ai_seconds, -3)

    fig = canvas()
    fig.text(.5, .65, f"≈{multiple:,.0f}× faster", ha="center", va="center",
             color=BLUE, fontsize=88, fontweight="bold")
    fig.add_artist(plt.Line2D([.22, .78], [.47, .47], color=GRID, linewidth=1.5))
    for center, name, duration in (
        (.35, "Physics solver", f"{physics_seconds:.2f} s"),
        (.65, "AI model", f"{ai_seconds * 1_000_000:.0f} μs"),
    ):
        fig.text(center, .35, name, ha="center", va="center", fontsize=LABEL)
        fig.text(center, .26, duration, ha="center", va="center", fontsize=LARGE, fontweight="bold")
    save(fig, "ai_model_speed")


def airframe_rounds(records):
    rounds = [record["generation"] for record in records]
    reaches = [record["mean"]["reach"] if record["mean"] else float("nan") for record in records]
    starting = [record["baseline"]["mean"]["reach"] for record in records]
    fig, ax = rate_chart(rounds[-1], "Design round", [.70, .75], (.68, .78), right=.76)
    series(ax, rounds, starting, "Starting designs", GRAY, reference=True)
    last_scored = max(i for i, record in enumerate(records) if record["mean"])
    series(ax, rounds[:last_scored + 1], reaches[:last_scored + 1], "New designs", BLUE)
    save(fig, "airframe_rounds")


def day_timeline():
    milestones = [
        ("06006d1", "Game built", BLUE),
        ("c0ff696", "Safety layer\nadded", GREEN),
        ("2887a61", "Learning\ncollapses", RED),
        (None, "Drone flies\nin real life", ORANGE),
        ("42f83de", "Bug found\nand fixed", GREEN),
        ("7d70180", "Airframes evolve\nduring games", BLUE),
    ]
    shas = [sha for sha, _, _ in milestones if sha is not None]
    git = run(["git", "show", "-s", "--format=%cI", *shas], cwd=ROOT, check=True,
              capture_output=True, text=True)
    times = dict(zip(shas, map(datetime.fromisoformat, git.stdout.splitlines()), strict=True))
    flight_log = ROOT / "real/logs/2026-12-05/README.md"
    flight_clock = field(
        flight_log.read_text(), r"preview_real_plus_sim\.mp4`:\s+the ([\d:]+) figure-8",
    )
    times[None] = datetime.fromisoformat(f"2026-12-05T{flight_clock}").replace(tzinfo=SYDNEY)

    fig = canvas()
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    left, right = .11, .89
    ax.plot([left, right], [.50, .50], color=GRAY, linewidth=STROKE, solid_capstyle="round")
    for i, (sha, name, color) in enumerate(milestones):
        stamp = times[sha].astimezone(SYDNEY)
        x = left + (right - left) * i / (len(milestones) - 1)
        direction = 1 if i % 2 == 0 else -1
        ax.plot([x, x], [.50, .50 + direction * .074], color=GRAY, linewidth=1.5)
        ax.plot(x, .50, "o", color=color, markersize=17, markeredgecolor=BG, markeredgewidth=2)
        ax.text(x, .50 + direction * .108, stamp.strftime("%H:%M"), ha="center", va="center",
                fontsize=LABEL)
        ax.text(x, .50 + direction * .181, name, ha="center", va="center",
                fontsize=LARGE, fontweight="bold", linespacing=1.08)
    save(fig, "timeline")


PAIR_STYLE = """
<style>
  :root { background: #f1f1ef; color: #111; }
  body { width: 100vw; max-width: none; margin: 0; padding: 0 25px; }
  body > header, body > footer, .card-head, .ruler, .caption { display: none; }
  main { border: 0; padding: 53px 0 0; }
  #panes.paired { gap: 26px; }
  .stage { height: 369px; background: transparent; }
  .pane::after {
    display: block; margin-top: -1px; text-align: center;
    font: bold 22px/1.2 Helvetica, sans-serif;
  }
  .pane:first-child::after { content: "Start"; }
  .pane:last-child::after { content: "Evolved"; }
</style>
"""


def airframe_pair(records):
    from sim.tools import airframe_render as studio

    bank = ROOT / "fixedwing/bank/bank_v0_truth.pt"
    evolved = AIRFRAMES / "best.pt"
    best, _ = studio.load_bank(evolved)
    designs = [studio.read_design(bank, 7), studio.read_design(evolved, best["roles"].index("evolved"))]
    expected = records[-1]["evolved_best"]["hash"]
    if designs[1]["hash"] != expected:
        raise ValueError("The airframe checkpoint and design records disagree. Refresh the local copy.")
    if any(design["layout"] != "Tailless" for design in designs):
        raise ValueError("The comparison requires two tailless airframes.")

    with TemporaryDirectory(prefix="airleague-pitch-") as temp:
        work = Path(temp)
        viewer = work / "comparison.html"
        screenshot = work / "comparison.png"
        studio.write_viewer(viewer, designs, compare=True)
        page = viewer.read_text(encoding="utf-8")
        page = page.replace("</head>", PAIR_STYLE + "</head>", 1)
        # Use the viewer's shared fit with less inset for a full-slide image.
        page = page.replace("(shot ? .86 : .76)", ".96", 1)
        page = page.replace("wing: 0xe1d9c6", "wing: 0x427aa9", 1)
        viewer.write_text(page, encoding="utf-8")
        result = run([
            *studio.chrome_command(), "--headless", "--no-first-run", "--no-default-browser-check",
            "--disable-default-apps", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
            f"--user-data-dir={work / 'profile'}", f"--window-size={WIDTH // 2},{HEIGHT // 2}",
            "--force-device-scale-factor=2", "--hide-scrollbars", "--timeout=5500",
            "--dump-dom", f"--screenshot={screenshot}", viewer.as_uri(),
        ], check=True, capture_output=True, text=True, timeout=45)
        if 'data-render="ready"' not in result.stdout or not screenshot.is_file():
            raise RuntimeError("Chrome did not finish the airframe render.")
        with Image.open(screenshot) as image:
            if image.size != (WIDTH, HEIGHT):
                raise ValueError(f"Airframe image size is {image.size}, expected {(WIDTH, HEIGHT)}")
            image.convert("RGB").save(OUT / "airframe_before_after.png")
    print((OUT / "airframe_before_after.png").relative_to(ROOT), flush=True)


def main():
    configure_font()
    before = blocks(PULL / "aether-league-main/metrics.jsonl", "league")[-1]
    cloud = blocks(PULL / "antioch.jsonl", "league")
    after = cloud[-1]
    designs = read_rows(AIRFRAMES / "generations.jsonl")

    game_charts(before, after)
    speed(before, cloud)
    ai_model_speed()
    airframe_rounds(designs)
    day_timeline()
    airframe_pair(designs)


if __name__ == "__main__":
    main()
