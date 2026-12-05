"""Render the December 5 pitch timeline from Git and recorded league metrics."""

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import median
from subprocess import run
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
DATA = ROOT / "runs/pres-data"
ARCHIVE = ROOT / "train/results/2026-12-05"
SYDNEY = ZoneInfo("Australia/Sydney")
DAY = "2026-12-05"

BG, INK, MUTED = "#0f1115", "#e8e6e1", "#8a8f98"
FW, QUAD, GOOD, BAD = "#4aa3ff", "#ff8a3d", "#3ccf91", "#ff5c5c"
PANEL, RULE = "#171a20", "#30353e"
WIDTH, HEIGHT, DPI = 1920, 1080, 100
MARGIN = 80

COMMITS = (
    "ecaf151", "06006d1", "de79736", "af146a5", "4011cec", "a4134c0",
    "036b1eb", "61347db", "57697c6", "cb20e1e", "31d7907", "c0ff696",
    "67529ca", "c5843c5", "bee3118", "3a4b189", "42f83de",
)


@dataclass(frozen=True)
class Commit:
    sha: str
    time: datetime

    @property
    def clock(self):
        return self.time.strftime("%H:%M")

    @property
    def minute(self):
        return self.time.hour * 60 + self.time.minute + self.time.second / 60

    def link(self, label=None):
        return f"[{label or self.sha[:7]}](https://github.com/myk-ull/airleague/commit/{self.sha})"


def commits():
    log = run(
        ["git", "log", "--all", "--since=2026-12-05 00:00:00 +1100",
         "--until=2026-12-05 23:59:59 +1100", "--format=%H%x09%cI"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    records = {}
    for line in log.stdout.splitlines():
        sha, stamp = line.split("\t")
        records[sha[:7]] = Commit(sha, datetime.fromisoformat(stamp).astimezone(SYDNEY))
    return {key: records[key] for key in COMMITS}


@dataclass(frozen=True)
class Row:
    line: int
    data: dict

    @property
    def speed(self):
        return self.data["transitions_per_s"]

    @property
    def reach(self):
        maps = self.data["sides"]["fixedwing"]["maps"].values()
        return 100 * sum(row["outcomes"]["reached"] for row in maps) / sum(row["episodes"] for row in maps)

    @property
    def quad_only(self):
        return self.data["sides"]["fixedwing"].get("frozen", False)


def league_runs(path):
    """Split concatenated history on league update resets; BC has its own counter."""
    blocks = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path}:{line_number}") from error
        if data.get("phase") != "league":
            continue
        if data["update"] == 1:
            blocks.append({})
        if not blocks:
            raise ValueError(f"{path}:{line_number} starts mid-run")
        blocks[-1][data["update"]] = Row(line_number, data)
    return blocks


def link(label, path, anchor=""):
    return f"[{label}](../../../../{path}{anchor})"


def data_link(label, path, first, last):
    span = f"#L{first.line}" if first == last else f"#L{first.line}-L{last.line}"
    return link(label, path.relative_to(ROOT).as_posix(), span)


def k(rate):
    return f"{rate / 1000:.1f}"


def range_k(rows):
    speeds = [row.speed for row in rows]
    return f"{k(min(speeds))}–{k(max(speeds))}k"


def reach_change(block, last):
    after = block[last].reach
    return f"{block[1].reach:.0f}% → {after:.1f}%" if after < 1 else f"{block[1].reach:.0f}% → {after:.0f}%"


def antioch_config(index):
    return json.loads((ROOT / f"runs/league-antioch{index}/run_config.json").read_text())["training"]


def load():
    old_path = ARCHIVE / "league_aether/metrics.jsonl"
    old = next(block for block in league_runs(old_path) if block[1].line == 64)
    old_window = [old[update] for update in range(1, 15)]  # Archived presentation's contiguous trace.

    fixed_path = DATA / "aether-league-kl/metrics.jsonl"
    nores_path = DATA / "aether-league-nores/metrics.jsonl"
    fixed = league_runs(fixed_path)[0]
    nores = league_runs(nores_path)[0]

    antioch_path = DATA / "antioch.jsonl"
    antioch = league_runs(antioch_path)
    both_4k, both_16k = antioch[:2]
    quad = next(block for block in antioch[2:] if block[1].quad_only)
    cfg4k, cfg16k, cfgquad = [antioch_config(i) for i in (5, 6, 7)]
    quad_early = [quad[1], quad[2]]
    quad_later = [row for update, row in sorted(quad.items()) if update > 2]

    codesign_path = ROOT / "runs/codesign-mps-all/report.md"
    search_rates = {}
    for line in codesign_path.read_text().splitlines():
        for design in ("Baseline", "Evolved"):
            if line.startswith(f"| [{design}]"):
                search_rates[design] = line.split("|")[4].strip()

    af_path = DATA / "aether-league-af"
    airframe_updates = af_path / "airframe.jsonl"
    if airframe_updates.exists():
        updates = [json.loads(line) for line in airframe_updates.read_text().splitlines() if line.strip()]
        af_count = max(row["update"] for row in updates)
        af_source = link("airframe records", airframe_updates.relative_to(ROOT).as_posix())
    else:
        airframe_log = af_path / "training.log"
        updates = re.findall(r"^airframe (\d+):", airframe_log.read_text(), re.MULTILINE)
        af_count = max(map(int, updates), default=0)
        af_source = link("airframe run log", airframe_log.relative_to(ROOT).as_posix())

    return {
        "old": old, "fixed": fixed, "nores": nores,
        "old_rate": median(row.speed for row in old_window),
        "both_4k": both_4k[1], "both_16k": both_16k[1],
        "lanes": [cfg4k["lanes"], cfg16k["lanes"], cfgquad["lanes"]],
        "steps": cfg4k["steps"],
        "quad_early": quad_early, "quad_later": quad_later,
        "old_source": data_link("aether residual-on metrics", old_path, old_window[0], old_window[-1]),
        "fixed_source": data_link("fixed-PPO canary", fixed_path, fixed[1], fixed[3]),
        "nores_source": data_link("residual-off canary", nores_path, nores[1], nores[3]),
        "antioch_source": data_link(
            "Antioch metrics", antioch_path, both_4k[1], (quad_later or quad_early)[-1]
        ),
        "search_rates": search_rates,
        "af_count": af_count, "af_source": af_source,
    }


def slide(headline, subtitle):
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")
    write(ax, MARGIN, 64, headline, 66, bold=True)
    write(ax, MARGIN, 152, subtitle, 31, MUTED)
    return fig, ax


def write(ax, x, y, value, px, color=INK, *, bold=False, ha="left"):
    ax.text(
        x, y, value, fontsize=px * 72 / DPI, color=color, fontweight="bold" if bold else "normal",
        ha=ha, va="top", linespacing=1.17, parse_math=False,
    )


def line(ax, x0, y0, x1, y1, color=RULE, width=1.5, **style):
    ax.plot((x0, x1), (y0, y1), color=color, lw=width, solid_capstyle="round", **style)


def box(ax, x, y, w, h, fill=PANEL, stroke=RULE, alpha=1):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=stroke, lw=1, alpha=alpha))


def save(fig, stem, headline, description):
    png, svg = (OUT / f"{stem}.{ext}" for ext in ("png", "svg"))
    fig.savefig(png, dpi=DPI, metadata={"Title": headline, "Description": description})
    fig.savefig(svg, metadata={"Title": headline, "Description": description, "Date": DAY})
    svg.write_text(
        re.sub(r'width="[0-9.]+pt" height="[0-9.]+pt"', f'width="{WIDTH}" height="{HEIGHT}"',
               svg.read_text(), count=1)
    )
    plt.close(fig)


def timeline(c, d):
    headline = "What went wrong and how we fixed it"
    fig, ax = slide(headline, "Sat 5 Dec 2026  /  Sydney time  /  Milestones anchored to Git commits")
    axis_y = 251

    def axis_x(minute):
        return 125 + (minute - 8 * 60) / (10.5 * 60) * 1670

    for h, m in ((8, 0), (10, 0), (12, 0), (14, 0), (16, 0), (18, 30)):
        x = axis_x(60 * h + m)
        line(ax, x, axis_y - 8, x, axis_y + 9, MUTED, 1)
        write(ax, x, axis_y + 21, f"{h:02}:{m:02}", 28, MUTED, ha="center")
    line(ax, 125, axis_y, 1795, axis_y, RULE, 2)
    line(ax, axis_x(c["ecaf151"].minute), axis_y, axis_x(c["42f83de"].minute), axis_y, FW, 1.5)
    marks = ("ecaf151", "06006d1", "af146a5", "61347db", "bee3118", "3a4b189", "42f83de")
    ax.scatter([axis_x(c[key].minute) for key in marks], [axis_y] * len(marks), s=37,
               c=[FW, FW, FW, FW, FW, FW, GOOD], edgecolors=BG, linewidths=0.8, zorder=4)

    canary = reach_change(d["fixed"], 3)
    old = reach_change(d["old"], 6)
    search = d["search_rates"]
    geometry = f"Search-panel reach {search['Baseline']} → {search['Evolved']}"
    cards = [
        (f"{c['ecaf151'].clock}–{c['036b1eb'].clock}", "The simulator gets its rules", (
            ("Repo, then a working simulator", INK),
            ("Several rules could credit a tag", BAD),
            ("S20 requires simulated contact", GOOD),
            ("S21 specifies a contact-free stage", GOOD),
        )),
        (f"{c['61347db'].clock}–{c['c0ff696'].clock}", "Fixed-wing envelope limits", (
            ("Abrupt Goals overload the aircraft", BAD),
            ("Limit teacher commands", GOOD),
            ("Structural events fall from 46 to 10", INK),
            ("S23 cuts noisy failures 163 → 5¹", GOOD),
        )),
        (f"{c['cb20e1e'].clock}–{c['bee3118'].clock}", "The clone learns to fly", (
            ("Saturated Goals skew imitation loss", BAD),
            ("Measure error in bounded actions", GOOD),
            ("Default noise leaves 1% reach²", BAD),
            ("Set exploration from clone error", GOOD),
        )),
        (c["3a4b189"].clock, "Rollouts miss late finishes", (
            ("A reset cuts off ongoing episodes", BAD),
            ("At least 75% unfinished per map", INK),
            (f"Use {d['steps']} steps in later runs", GOOD),
            ("The original window was 64 steps", INK),
        )),
        (c["42f83de"].clock, "PPO skips the first check", (
            (f"Fixed-wing reach falls {old}²", BAD),
            ("Adam’s first step goes unchecked", INK),
            ("Check each step before keeping it", GOOD),
            (f"Canary reach  {canary}²", GOOD),
        )),
        (f"{c['42f83de'].clock} + run logs", "Payoffs and airframes", (
            ("The payoff rewarded waiting", BAD),
            ("S24 zeros out timeout payoffs", GOOD),
            (geometry, INK),
            ("Airframe selection enters the league" if d["af_count"] else "Airframe policy joins the code", GOOD),
        )),
    ]
    for index, (stamp, title, rows) in enumerate(cards):
        col, row = index % 3, index // 3
        x, y = MARGIN + col * 596, 328 + row * 319
        box(ax, x, y, 568, 290)
        write(ax, x + 24, y + 18, stamp, 28, FW, bold=True)
        write(ax, x + 24, y + 57, title, 34, bold=True)
        line(ax, x + 24, y + 109, x + 544, y + 109)
        for i, (label, color) in enumerate(rows):
            box(ax, x + 25, y + 138 + i * 37, 5, 5, color, color)
            write(ax, x + 43, y + 124 + i * 37, label, 28, color)

    write(ax, MARGIN, 974, "¹ Blue Mountains noisy-teacher check.   ² Completed rollout episodes supply the reach rates.", 28, MUTED)
    write(ax, MARGIN, 1015, f"{c['57697c6'].clock}  S22 makes start-balance report-only.     Sources and full chronology in timeline.md.", 28, MUTED)
    save(fig, "timeline", headline, "The day's six groups of milestones, placed against Sydney commit time.")


def hardest_bugs(d):
    headline = "Three bugs in flight, reporting and learning"
    fig, ax = slide(headline, "Fixed-wing flight and league training in simulation")
    cards = (
        ("Unsafe copied Goals",
         "Small imitation errors caused\nphysical failures.",
         "Abrupt course changes fed\nrapid turn commands to the pilot.",
         "Limit Goals and filter the pilot’s\ncourse-rate feedforward.",
         (("163 → 5", GOOD, "Physical failures, Blue Mountains\nnoisy-teacher check"),)),
        ("Truncated rollouts",
         "Rollout stats favored games\nthat finished early.",
         "The batch reset ended games\nstill in progress after 6.4 s.",
         "Later runs gave slow episodes\na longer window to finish.",
         ((f"64 → {d['steps']}", GOOD, "Rollout steps. At least 75% of starts\nper map were unfinished at cutoff."),)),
        ("Oversized PPO steps",
         "Fixed-wing reach collapsed.\nThe residual was suspected.",
         "KL was checked one step late.\n14.85 nats on a 0.045-nat budget.",
         "Check each proposed step and\nroll back any over budget.",
         ((reach_change(d["old"], 6), BAD, "Original reach  ·  updates 1–6"),
          (reach_change(d["fixed"], 3), GOOD, "Fixed-PPO canary  ·  updates 1–3"))),
    )

    for col, (title, symptom, cause, fix, evidence) in enumerate(cards):
        x, y = MARGIN + col * 596, 231
        box(ax, x, y, 568, 713)
        write(ax, x + 28, y + 26, title, 43, bold=True)
        for offset, label, body, color in (
            (104, "SYMPTOM", symptom, BAD),
            (232, "ROOT CAUSE", cause, MUTED),
            (360, "FIX", fix, GOOD),
        ):
            write(ax, x + 28, y + offset, label, 28, color, bold=True)
            write(ax, x + 28, y + offset + 38, body, 29)
        line(ax, x + 28, y + 483, x + 540, y + 483)
        for i, (number, color, caption) in enumerate(evidence):
            offset = y + 497 + i * 97
            write(ax, x + 28, offset, number, 47 if len(evidence) == 2 else 65, color, bold=True)
            write(ax, x + 28, offset + (54 if len(evidence) == 2 else 79), caption, 28, MUTED)

    write(ax, MARGIN, 973, "The PPO canary reports reach among completed training rollouts. A matched post-fix panel is pending.", 28, MUTED)
    write(ax, MARGIN, 1015, "Sources  /  safety.md  ·  rollout_gap.md  ·  residual_collapse.md  ·  aether metrics", 28, MUTED)
    save(fig, "hardest_bugs", headline, "Symptoms, root causes, fixes and measurements for three simulation bugs.")


def throughput(d):
    headline = "League throughput climbed across GPU runs"
    fig, ax = slide(headline, "Recorded transitions per second across four run configurations")
    x_edges = [205, 605, 1005, 1405, 1805]
    floor, top = 790, 250
    early_rates = [row.speed for row in d["quad_early"]]
    speeds = [d["old_rate"], d["both_4k"].speed, d["both_16k"].speed, min(early_rates)]
    # Round the scale up to the nearest grid interval beyond the high endpoint.
    ymax = (int(max(early_rates) / 25_000) + 1) * 25_000

    def y(rate):
        return floor - rate / ymax * (floor - top)

    for rate in range(0, ymax + 1, 25_000):
        yy = y(rate)
        write(ax, 174, yy - 16, "0" if not rate else f"{rate // 1000}k", 28, MUTED, ha="right")
        line(ax, x_edges[0], yy, x_edges[-1], yy)

    for i, (rate, color) in enumerate(zip(speeds, (FW, FW, FW, QUAD), strict=True)):
        left, right = x_edges[i:i + 2]
        yy = y(rate)
        box(ax, left, yy, right - left, floor - yy, color, "none", 0.10)
        if i:
            line(ax, left, y(speeds[i - 1]), left, yy, color, 2.3)
        line(ax, left, yy, right, yy, color, 3.2)
        label = f"{k(rate)}k"
        label_y = yy - 66
        if i == 3:
            upper = y(max(early_rates))
            box(ax, left, upper, right - left, yy - upper, QUAD, "none", 0.26)
            line(ax, left, upper, right, upper, QUAD, 1.4)
            label = range_k(d["quad_early"])
            label_y = upper - 68
        write(ax, (left + right) / 2, label_y, label, 51, color, bold=True, ha="center")

    hosts = ("aether", "Antioch", "Antioch", "Antioch")
    details = ("RTX 3090", *(f"{lanes:,} lanes per map" for lanes in d["lanes"]))
    basis = ("Both sides · median", "Both sides · update 1", "Both sides · update 1", "Quad only · updates 1–2")
    for i, (host, detail, stat) in enumerate(zip(hosts, details, basis, strict=True)):
        cx = (x_edges[i] + x_edges[i + 1]) / 2
        write(ax, cx, 816, host, 36, bold=True, ha="center")
        write(ax, cx, 861, detail, 30, ha="center")
        write(ax, cx, 902, stat, 28, MUTED, ha="center")

    later = d["quad_later"]
    note = "Antioch used an RTX Pro 6000."
    if later:
        note += f"  Later quad-only updates recorded {range_k(later)} transitions/s."
    write(ax, MARGIN, 973, note, 28, MUTED)
    write(ax, MARGIN, 1015, "Sources  /  archived aether league metrics  ·  pulled Antioch metrics  ·  Antioch run configurations", 28, MUTED)
    save(fig, "throughput", headline, "League throughput rises across configurations with different GPUs and trained sides.")


def chronology(c, d):
    def commit(key, label=None):
        return c[key].link(label)

    search = d["search_rates"]
    decision = link("S20–S24 decision log", "docs/plan-sim.md", "#L658-L662")
    fwteacher = link("waypoint teacher report", "train/sanity/fwteacher.md", "#matched-results")
    safety = link("matched safety report", "train/sanity/safety.md", "#one-noisy-teacher-at-a-time")
    gap = link("rollout diagnosis", "train/league/rollout_gap.md")
    collapse = link("checkpoint diagnosis", "train/league/residual_collapse.md")
    airframe_code = link("airframe policy", "train/league/airframe.py")
    modes = link("league metric writer", "train/league/__main__.py", "#L193-L220")
    chunks = [
        "# What went wrong and how we fixed it",
        "",
        "Saturday 5 December 2026, Sydney time. The slide spans the requested 08:00–18:30 window. "
        "Times below use Git committer timestamps. Untimed run observations follow the dated milestones.",
        "",
        f"- **{c['ecaf151'].clock}–{c['06006d1'].clock}** · The initial repository structure landed, followed by the first "
        f"playable simulator with a fixed-wing body, pilot, quad stub and replay. {commit('ecaf151')} · {commit('06006d1')}",
        f"- **{c['de79736'].clock}** · The simulator benchmark ran on an Antioch RTX Pro 6000. "
        f"It measured the environment loop, a separate workload from league training. {commit('de79736')}",
        f"- **{c['af146a5'].clock}–{c['036b1eb'].clock}** · S20 made simulated contact the only way the quad could score a tag. "
        "S21 was amended to specify a contact-free stage, with the proximity interlock scoring the stage tag. "
        f"{decision} · {commit('af146a5')} · {commit('4011cec')} · {commit('a4134c0')} · {commit('036b1eb')}",
        f"- **{c['61347db'].clock}** · A sharp first descent, rapid course changes and a sudden climb request overloaded some "
        "fixed-wing flights. Load- and speed-limited teacher guidance reduced structural events in opposed flights from "
        "46 to 10 across both maps (19 → 3 on Blue Mountains, 27 → 7 on flat). "
        f"A separate unopposed waypoint check recorded 18 → 0 physical failures. {commit('61347db')} · {fwteacher}",
        f"- **{c['57697c6'].clock}** · S22 made the start-balance gate report-only, keeping the same start geometry. "
        f"{decision} · {commit('57697c6')}",
        f"- **{c['cb20e1e'].clock}** · Saturated teacher commands landed at about 8.7 in latent space and made the quad’s "
        f"imitation loss ill-conditioned. The loss moved to bounded action space. {commit('cb20e1e')}",
        f"- **{c['31d7907'].clock}–{c['c0ff696'].clock}** · S23 moved envelope protection under every brain after cloned commands "
        "exceeded flight limits. Limiting the fixed-wing’s Goals and filtering the pilot’s course-rate feedforward cut "
        "noisy-teacher physical failures from 163 to 5 on Blue Mountains and 136 to 12 on flat, each on 192 matched starts. "
        "The noisy-teacher check left quad foul reduction open. "
        f"{decision} · {commit('31d7907')} · {commit('c0ff696')} · {safety}",
        f"- **{c['67529ca'].clock}** · The fixed-wing limiter began budgeting flight-path rotation and turning against the "
        f"same normal-load reserve. {commit('67529ca')}",
        f"- **{c['c5843c5'].clock}–{c['bee3118'].clock}** · The copied fixed-wing flew near-randomly at its default "
        "latent standard deviation of 1, with about 1% reach in the first logged league rollout. "
        f"The league assigned exploration from measured imitation error. {commit('c5843c5')} · {commit('bee3118')} · {gap}",
        f"- **{c['3a4b189'].clock}** · The original 64-step window ended after 6.4 seconds. At least 75.2% of Blue Mountains "
        "and 78.2% of flat starting episodes were still running. Full batch resets and a completed-episode denominator "
        f"favored early outcomes. Later Antioch configurations used {d['steps']} steps and still counted finishes within the window. "
        f"{gap} · {commit('3a4b189')} · {link('later run configuration', 'runs/league-antioch5/run_config.json', '#L2-L5')}",
        f"- **{c['42f83de'].clock}** · Old PPO with the residual enabled recorded {reach_change(d['old'], 6)} reach on "
        f"updates 1–6. The residual-off run also fell to {d['nores'][3].reach:.2f}% on update 3. A checkpoint replay found "
        "the Goal policy drove the overshoot. The old guard checked before the next step, allowing the first Adam step "
        "to move 14.85 nats against a 0.045 threshold. The fix checks each provisional step and rolls back both parameters "
        "and optimizer state when over budget. In the separate fixed-PPO canary, completed-rollout reach rose "
        f"{reach_change(d['fixed'], 3)} over updates 1–3. The canary tracks early training performance. "
        f"{collapse} · {commit('42f83de')} · {d['old_source']} · {d['nores_source']} · {d['fixed_source']}",
        f"- **{c['42f83de'].clock}** · S24 removed timeout payoffs and rewards for the other aircraft’s crash. An aircraft’s "
        f"own crash or foul still carries a penalty. The same commit added the separate co-design search. {decision} · {commit('42f83de')}",
        "",
        "## Run observations",
        "",
        f"- On the airframe search panel, the evolved design reached in {search['Evolved']} of episodes versus "
        f"{search['Baseline']} for the best bank baseline. The reported games used surrogate decks and the starts used for selection. "
        f"{link('co-design head-to-head', 'runs/codesign-mps-all/report.md', '#final-head-to-head')}",
        f"- The separate airframe-policy run recorded {d['af_count']} completed update"
        f"{'' if d['af_count'] == 1 else 's'} with geometry selection in the training loop. {d['af_source']} · {airframe_code} · {modes}",
        f"- League throughput went from {k(d['old_rate'])}k transitions/s on aether’s RTX 3090 "
        f"(median of the archived trace) to {k(d['both_4k'].speed)}k at {d['lanes'][0]:,} and "
        f"{k(d['both_16k'].speed)}k at {d['lanes'][1]:,} lanes per map on Antioch "
        f"(first update in each run). The first two {d['lanes'][2]:,}-lane quad-only updates logged "
        f"{range_k(d['quad_early'])} transitions/s."
        + (f" Subsequent quad-only updates logged {range_k(d['quad_later'])}." if d["quad_later"] else "")
        + f" {d['old_source']} · {d['antioch_source']} · "
        + " · ".join(link(f"run {i} configuration", f"runs/league-antioch{i}/run_config.json") for i in (5, 6, 7)),
        "",
    ]
    (OUT / "timeline.md").write_text("\n".join(chunks) + "\n")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "airleague-v1"})
    c, d = commits(), load()
    timeline(c, d)
    hardest_bugs(d)
    throughput(d)
    chronology(c, d)


if __name__ == "__main__":
    main()
