"""Render a standalone dashboard from one or more league metrics.jsonl logs."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


OUTPUT = Path(__file__).resolve().parents[1] / "replays/dashboard/index.html"
SIDES = {"fixedwing": "Fixed-wing", "quad": "Quad"}
WIN = {"fixedwing": ("reached", "Reach"), "quad": ("tagged", "Tag")}
CRASH = {"fixedwing": "crash_fw", "quad": "crash_quad"}
OUTCOMES = ("reached", "tagged", "timeout", "crash_fw", "crash_quad", "crash_both")
OPTIMIZER = {
    "approx_kl": "Approx. KL",
    "optimizer_steps": "Optimizer steps",
    "value_loss": "Value loss",
    "policy_loss": "Policy loss",
}
COLORS = ("#ffbe6b", "#79d9ea", "#aab6c8")
PHASES = {"bc": "BC", "league": "League"}


@dataclass
class Run:
    name: str
    path: Path
    rows: list
    notices: list


def load_run(name, path, stale):
    rows = []
    notices = []
    invalid = 0
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        notices.append("Waiting for the final log record to finish.")
                        break
                    row = None
                if (isinstance(row, dict) and isinstance(row.get("phase"), str) and row["phase"] in PHASES
                        and type(row.get("update")) is int):
                    rows.append(row)
                else:
                    invalid += 1
    except OSError as exc:
        notices.append(f"Metrics unavailable ({exc.strerror}).")
    except UnicodeError:
        notices.append("Metrics file contains invalid UTF-8.")
    if invalid:
        notices.append(f"Skipped {invalid:,} invalid log records.")
    if stale:
        notices.insert(0, "Copy failed. Showing the previous snapshot." if rows else "Copy failed.")
    return Run(name, path, rows, notices)


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value):
        return value
    return None


def shown(value, unit=""):
    if value is None:
        return "—"
    if unit == "%":
        return f"{value:.1%}"
    if unit == "/s":
        return f"{value:,.0f}"
    return f"{value:.4g}"


def mapping(value):
    return value if isinstance(value, dict) else {}


def side_stats(row, side):
    return mapping(mapping(row.get("sides")).get(side))


def side_metric(row, side, key):
    stats = side_stats(row, side)
    return None if stats.get("frozen") else number(stats.get(key))


def outcome_counts(row, side, terrain=None):
    stats = side_stats(row, side)
    if stats.get("frozen"):
        return (0, 0, 0, 0)
    maps = mapping(stats.get("maps"))
    summaries = maps.values() if terrain is None else (maps.get(terrain),)
    episodes = wins = crashes = timeouts = 0
    for summary in summaries:
        summary = mapping(summary)
        outcomes = mapping(summary.get("outcomes"))
        counts = [outcomes.get(key, 0) for key in OUTCOMES]
        if not all(type(count) is int and count >= 0 for count in counts):
            continue
        total = sum(counts)
        if not total or summary.get("episodes", total) != total:
            continue
        episodes += total
        wins += outcomes.get(WIN[side][0], 0)
        crashes += outcomes.get(CRASH[side], 0) + outcomes.get("crash_both", 0)
        timeouts += outcomes.get("timeout", 0)
    return episodes, wins, crashes, timeouts


def rates(counts):
    episodes, *results = counts
    return [count / episodes if episodes else None for count in results]


def consecutive(previous, current):
    return previous["phase"] == current["phase"] and previous["update"] + 1 == current["update"]


def recent_rows(rows):
    window = rows[-3:]
    start = 0
    for i in range(1, len(window)):
        if not consecutive(window[i - 1], window[i]):
            start = i
    return window[start:]


def latest_and_trend(values, unit=""):
    has_trend = len(values) > 1 and any(value is not None for value in values)
    trend = " → ".join(shown(value, unit) for value in values) if has_trend else ""
    return f'<strong>{shown(values[-1], unit)}</strong><small class="trend">{trend}</small>'


def summary(run):
    if not run.rows:
        return '<p class="empty">No training updates available.</p>'
    recent = recent_rows(run.rows)
    latest = recent[-1]
    tiles = []
    for key, label, unit in (("transitions_per_s", "Transitions / s", "/s"),
                             ("residual_authority", "Residual authority", "%")):
        values = [number(row.get(key)) for row in recent]
        tiles.append(f'<div><span>{label}</span>{latest_and_trend(values, unit)}</div>')

    columns = {side: [rates(outcome_counts(row, side)) for row in recent] for side in SIDES}
    table_rows = []
    for i, label in enumerate(("Win rate", "Own-crash rate", "Timeout rate")):
        cells = []
        for side in SIDES:
            values = [row[i] for row in columns[side]]
            suffix = f'<span class="qualifier">{WIN[side][1]}</span>' if i == 0 else ""
            cells.append(f'<td>{suffix}{latest_and_trend(values, "%")}</td>')
        table_rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
    for key, label in OPTIMIZER.items():
        cells = [f'<td>{latest_and_trend([side_metric(row, side, key) for row in recent])}</td>' for side in SIDES]
        table_rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')

    headings = []
    for side, label in SIDES.items():
        state = '<small class="frozen">Frozen</small>' if side_stats(latest, side).get("frozen") else ""
        headings.append(f'<th scope="col">{label}{state}</th>')
    return f"""
      <div class="kpis">{"".join(tiles)}</div>
      <p class="hint">Latest values · Up to three consecutive updates, oldest first</p>
      <table>
        <thead><tr><th scope="col">Metric</th>{"".join(headings)}</tr></thead>
        <tbody>{"".join(table_rows)}</tbody>
      </table>
    """


def chart(title, group, series, rows, values, unit="", note="", empty="Metric not recorded."):
    latest = values[-1] if values else [None] * len(series)
    legend = []
    for (label, color), value in zip(series, latest, strict=True):
        legend.append(f'<span><i style="--mark:{color}"></i>{label} <b>{shown(value, unit)}</b></span>')

    chart_body = f'<p class="empty">{empty}</p>'
    if any(value is not None for point in values for value in point):
        data = {
            "group": group,
            "unit": unit,
            "series": series,
            "points": [[PHASES[row["phase"]], row["update"], point] for row, point in zip(rows, values, strict=True)],
        }
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
        chart_body = f"""
          <canvas tabindex="0" aria-label="{escape(title)} history. Use arrow keys to inspect updates."></canvas>
          <output class="point" aria-live="polite">Logged updates</output>
          <script type="application/json">{payload}</script>
        """
    return f"""
      <figure>
        <figcaption>{escape(title)}<small>{note}</small></figcaption>
        <div class="legend">{"".join(legend)}</div>
        {chart_body}
      </figure>
    """


def outcomes_panel(run, maps):
    league = [row for row in run.rows if row["phase"] == "league"]
    if not maps:
        return '<p class="empty">No league map outcomes recorded.</p>'
    charts = []
    for side, label in SIDES.items():
        for terrain in maps:
            counts = [outcome_counts(row, side, terrain) for row in league]
            series = list(zip((WIN[side][1], "Own crash", "Timeout"), COLORS, strict=True))
            latest = league[-1] if league else {}
            episodes = outcome_counts(latest, side, terrain)[0]
            note = f"{episodes:,} episodes" if latest else ""
            if side_stats(latest, side).get("frozen"):
                note = "Frozen"
            if latest and latest is not run.rows[-1]:
                note = f"League update {latest['update']:,} · {note}"
            charts.append(chart(
                f'{label} · {terrain.replace("_", " ").title()}', (side, terrain), series,
                league, [rates(count) for count in counts], "%", note, "No completed episodes recorded.",
            ))
    return "".join(charts)


def optimizer_chart(run, key):
    rows = run.rows if key == "policy_loss" else [row for row in run.rows if row["phase"] == "league"]
    series = list(zip(SIDES.values(), COLORS[:2], strict=True))
    note = f"League update {rows[-1]['update']:,}" if rows and rows[-1] is not run.rows[-1] else ""
    return chart(OPTIMIZER[key], key, series, rows,
                 [[side_metric(row, side, key) for side in SIDES] for row in rows], note=note)


def run_column(run, maps):
    latest = run.rows[-1] if run.rows else None
    if latest:
        phase = PHASES[latest["phase"]]
        status = f'{phase} · Update {latest["update"]:,}'
    else:
        status = "Awaiting metrics"
    notices = "".join(f'<p class="notice">{escape(notice)}</p>' for notice in run.notices)
    throughput = chart("Transitions / s", "throughput", [("All active sides", COLORS[1])], run.rows,
                       [[number(row.get("transitions_per_s"))] for row in run.rows], "/s")
    return f"""
      <article class="run">
        <section class="run-header">
          <header class="run-title"><h2>{escape(run.name)}</h2><span>{status}</span></header>
          <p class="source"><code>{escape(str(run.path))}</code> · {len(run.rows):,} logged updates</p>
          {notices}
          {summary(run)}
        </section>
        <section>
          <h3>Outcomes by map</h3>
          <p class="hint">Each side’s own rollouts. Own crash includes both-aircraft crashes.</p>
          {outcomes_panel(run, maps)}
        </section>
        <section>
          <h3>Trust region</h3>
          {optimizer_chart(run, "approx_kl")}
          {optimizer_chart(run, "optimizer_steps")}
        </section>
        <section>
          <h3>Loss</h3>
          {optimizer_chart(run, "value_loss")}
          {optimizer_chart(run, "policy_loss")}
        </section>
        <section><h3>Throughput</h3>{throughput}</section>
      </article>
    """


def document(runs):
    maps = sorted({terrain for run in runs for row in run.rows for side in SIDES
                   for terrain in mapping(side_stats(row, side).get("maps"))})
    columns = "".join(run_column(run, maps) for run in runs)
    timestamp = datetime.now(timezone.utc).strftime("%d %b %Y · %H:%M:%S UTC")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="refresh" content="60">
  <title>Airleague · Training dashboard</title>
  <style>{CSS}</style>
</head>
<body>
  <header class="masthead">
    <h1>Airleague training</h1>
    <p>Generated {timestamp}<span>Refreshes every 60 s</span></p>
  </header>
  <main class="comparison" style="--runs:{len(runs)}">{columns}</main>
  <footer>Histories follow log order. Chart lines break at phase changes, restarts and gaps.</footer>
  <script>{SCRIPT}</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="extend", nargs="+", required=True, metavar="NAME=PATH")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="output HTML file")
    parser.add_argument("--stale", action="append", default=[], metavar="NAME", help="mark a failed source refresh")
    args = parser.parse_args()
    sources = {}
    for spec in args.run:
        name, sep, path = spec.partition("=")
        if not sep or not name.strip() or not path:
            parser.error(f"expected NAME=PATH, got {spec!r}")
        if name in sources:
            parser.error(f"duplicate run name {name!r}")
        sources[name] = Path(path)
    if unknown := set(args.stale) - sources.keys():
        parser.error(f"unknown --stale run(s): {', '.join(sorted(unknown))}")

    runs = [load_run(name, path, name in args.stale) for name, path in sources.items()]
    for run in runs:
        for notice in run.notices:
            print(f"{run.name}: {notice}", file=sys.stderr)
    html = document(runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(html)
            stream.close()
            temporary.replace(args.out)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {args.out} ({', '.join(f'{run.name}: {len(run.rows):,}' for run in runs)} updates)")


CSS = """
  :root {
    color-scheme: dark;
    --bg: #101720;
    --panel: #17222d;
    --line: #344452;
    --muted: #acbbca;
    --text: #f0f4f8;
    --accent: #ffbe6b;
    --mono: 'SF Mono', Consolas, 'Liberation Mono', monospace;
    font: 15px/1.5 'Avenir Next', 'Trebuchet MS', sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  * { box-sizing: border-box; }
  body { max-width: 110rem; margin: 0 auto; padding: clamp(1rem, 3vw, 3rem); }
  h1, h2, h3, p, figure { margin: 0; }
  .masthead { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .6rem 2rem;
    align-items: end; padding: 0 0 1rem; margin-bottom: 1.2rem; border-bottom: 1px solid var(--line); }
  h1 { font-size: clamp(1.8rem, 4vw, 3rem); letter-spacing: -.045em; line-height: 1; }
  .masthead p, footer { color: var(--muted); font: .75rem/1.6 var(--mono); }
  .masthead span { display: block; color: var(--accent); }
  .comparison { display: grid; grid-template-columns: repeat(var(--runs), minmax(26rem, 1fr));
    gap: .85rem 1rem; overflow-x: auto; }
  .run { min-width: 0; display: grid; grid-row: span 5; grid-template-rows: subgrid; gap: .85rem; }
  section { min-width: 0; padding: 1rem; background: var(--panel); border: 1px solid var(--line); border-radius: .4rem; }
  .run-header { border-top: 3px solid var(--accent); }
  .run-title { display: flex; justify-content: space-between; flex-wrap: wrap; align-items: baseline; gap: .3rem .7rem; }
  h2 { font-size: 1.55rem; letter-spacing: -.025em; overflow-wrap: anywhere; }
  .run-title > span { color: var(--accent); font: .78rem var(--mono); }
  .source { color: var(--muted); margin: .3rem 0 .85rem; font-size: .78rem; overflow-wrap: anywhere; }
  code { font-family: var(--mono); }
  .kpis { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .55rem; }
  .kpis > div { background: var(--bg); padding: .6rem .75rem; border-radius: .25rem; }
  .kpis span { color: var(--muted); font-size: .8rem; display: block; }
  strong, b, .trend, .point { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  strong { display: block; font-weight: 600; }
  .kpis strong { font-size: 1.35rem; }
  .trend { display: block; font-size: .67rem; color: var(--muted); }
  .trend:empty { display: none; }
  .hint { color: var(--muted); font-size: .79rem; margin: .35rem 0 .55rem; }
  .kpis + .hint { margin-top: .8rem; }
  .notice { color: var(--accent); font-size: .84rem; margin-bottom: .5rem; }
  table { table-layout: fixed; border-collapse: collapse; width: 100%; font-size: .86rem; }
  th, td { padding: .4rem .35rem .4rem 0; text-align: left; vertical-align: top; border-top: 1px solid var(--line); }
  th:first-child { width: 29%; }
  thead th { color: var(--muted); font-weight: 600; }
  tbody th { font-weight: 500; }
  .qualifier, .frozen { color: var(--accent); font-size: .72rem; }
  .frozen { margin-left: .4rem; white-space: nowrap; }
  h3 { font-size: 1.04rem; }
  figure { padding-top: .65rem; margin-top: .7rem; border-top: 1px solid var(--line); }
  figcaption { font-weight: 650; font-size: .91rem; }
  figcaption small { color: var(--muted); font-weight: 500; margin-left: .55rem; }
  .legend { display: flex; flex-wrap: wrap; gap: .15rem .85rem; padding: .3rem 0; font-size: .8rem; color: var(--muted); }
  .legend b { color: var(--text); white-space: nowrap; }
  .legend i { display: inline-block; width: .6rem; height: .19rem; margin: 0 .34rem .17rem 0; background: var(--mark); }
  canvas { display: block; width: 100%; height: 7rem; }
  canvas:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .point { display: block; min-height: 2.35em; font-size: .72rem; color: var(--muted); }
  .empty { padding: 1rem 0; min-height: 3rem; color: var(--muted); font-size: .84rem; }
  figure .empty { min-height: 8.69rem; }
  footer { margin-top: 1rem; }
  @media (max-width: 58rem) {
    .comparison { grid-template-columns: minmax(0, 1fr); }
    .run { grid-row: auto; grid-template-rows: none; }
  }
"""


SCRIPT = """
  const figures = Array.from(document.querySelectorAll('figure canvas'), canvas => ({
    canvas,
    data: JSON.parse(canvas.parentElement.querySelector('script').textContent),
    output: canvas.parentElement.querySelector('output'),
  }));
  const bounds = new Map();
  for (const {data} of figures) {
    const key = JSON.stringify(data.group);
    const range = bounds.get(key) ?? [0, 0];
    for (const [, , values] of data.points) {
      for (const value of values) {
        if (value === null) continue;
        range[0] = Math.min(range[0], value);
        range[1] = Math.max(range[1], value);
      }
    }
    bounds.set(key, data.unit === '%' ? [0, 1] : range);
  }

  const compact = new Intl.NumberFormat('en', {notation: 'compact', maximumSignificantDigits: 3});
  const precise = new Intl.NumberFormat('en', {maximumSignificantDigits: 4});
  const percent = new Intl.NumberFormat('en', {style: 'percent', maximumFractionDigits: 1});
  function formatted(value, unit, axis = false) {
    if (value === null) return '—';
    if (unit === '%') return percent.format(value);
    if (value !== 0 && Math.abs(value) < .001) return value.toExponential(1);
    return (axis ? compact : precise).format(value);
  }

  for (const {canvas, data, output} of figures) {
    const ctx = canvas.getContext('2d');
    const [low, ceiling] = bounds.get(JSON.stringify(data.group));
    const high = ceiling === low ? low + 1 : ceiling;
    const {points, series, unit} = data;
    const xFor = (i, width) => 50 + i * (width - 60) / Math.max(points.length - 1, 1);
    let selected = -1;

    function draw() {
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.scale(dpr, dpr);
      const bottom = height - 20;
      const yFor = value => bottom - (value - low) * (bottom - 9) / (high - low);
      ctx.font = '10px monospace';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = '#acbbca';
      ctx.strokeStyle = '#344452';
      for (let tick = 0; tick <= 4; tick++) {
        const value = low + tick * (high - low) / 4;
        const y = yFor(value);
        ctx.fillText(formatted(value, unit, true), 0, y);
        ctx.beginPath();
        ctx.moveTo(50, y);
        ctx.lineTo(width - 10, y);
        ctx.stroke();
      }
      ctx.fillText('1', 50, height - 7);
      if (points.length > 1) {
        const end = String(points.length);
        ctx.fillText(end, width - 10 - ctx.measureText(end).width, height - 7);
      }

      const separates = points.map(([phase, update], i) =>
        i === 0 || points[i - 1][0] !== phase || points[i - 1][1] + 1 !== update);
      ctx.setLineDash([2, 3]);
      for (let i = 1; i < points.length; i++) {
        if (!separates[i]) continue;
        const x = (xFor(i - 1, width) + xFor(i, width)) / 2;
        ctx.beginPath();
        ctx.moveTo(x, 9);
        ctx.lineTo(x, bottom);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      for (const [s, [, color]] of series.entries()) {
        ctx.strokeStyle = ctx.fillStyle = color;
        ctx.lineWidth = 1.45;
        ctx.setLineDash(s === 2 ? [3, 3] : []);
        ctx.beginPath();
        for (const [i, [, , values]] of points.entries()) {
          const value = values[s];
          if (value === null) continue;
          const x = xFor(i, width);
          const y = yFor(value);
          if (separates[i] || points[i - 1][2][s] === null) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        for (const [i, [, , values]] of points.entries()) {
          const value = values[s];
          if (value === null || (i !== selected && !separates[i + 1] && points[i + 1]?.[2][s] != null)) continue;
          ctx.beginPath();
          ctx.arc(xFor(i, width), yFor(value), i === selected ? 3 : 2, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }

    function select(i) {
      selected = i;
      if (i < 0) {
        output.textContent = 'Logged updates';
      } else {
        const [phase, update, values] = points[i];
        const detail = series.map(([name], s) => `${name} ${formatted(values[s], unit)}`);
        output.textContent = [`${phase} update ${update}`, ...detail].join(' · ');
      }
      draw();
    }

    const last = points.length - 1;
    const limit = i => Math.min(last, Math.max(0, i));
    canvas.addEventListener('pointermove', event => {
      const i = limit(Math.round((event.offsetX - 50) * last / Math.max(canvas.clientWidth - 60, 1)));
      if (i !== selected) select(i);
    });
    canvas.addEventListener('pointerleave', () => select(document.activeElement === canvas ? last : -1));
    canvas.addEventListener('focus', () => select(last));
    canvas.addEventListener('blur', () => select(-1));
    canvas.addEventListener('keydown', event => {
      const positions = {ArrowLeft: selected - 1, ArrowRight: selected + 1, Home: 0, End: last};
      if (!Object.hasOwn(positions, event.key)) return;
      event.preventDefault();
      select(limit(positions[event.key]));
    });
    new ResizeObserver(draw).observe(canvas);
  }
"""


if __name__ == "__main__":
    main()
