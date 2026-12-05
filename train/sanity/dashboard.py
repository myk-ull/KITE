"""Render parked-quad training and held-out marker reach with the league charts."""

import argparse
from pathlib import Path

from train.evals.dashboard import render

PARKED_CHARTS = '''
const reachSeries = [
  ["current", "PPO checkpoint"], ["teacher", "Fixed-wing teacher"], ["random", "Seeded random GRU"]
].map(([policy, label]) => ({label, points: run.evals.flatMap(row => {
  const match = row.matches.find(match => match.fixedwing === policy && match.quad === "parked");
  return match ? [[row.run_update, match.reach_rate]] : [];
})}));
chart("anchors", "Held-out reach against the parked quad", reachSeries, [0, 1]);
chart("training", "Rollout reach against the parked quad", [{label: "Sampled GRU", points: run.metrics
  .filter(row => Number.isFinite(row.reach_rate)).map(row => [row.run_update, row.reach_rate])}], [0, 1]);
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    render(args.run, args.out)
    html = args.out.read_text()
    start = html.index("const anchors = ")
    end = html.index('chart("training", "League policy loss"', start)
    html = html[:start] + PARKED_CHARTS + html[end:]
    html = html.replace("Airleague · Training dashboard", "Airleague · Marker reach sanity run")
    html = html.replace("Fixed-anchor panel", "Held-out marker reach")
    html = html.replace(
        '<span class="wing">Fixed-wing</span><span class="quad">Quad</span>',
        '<span class="wing">PPO checkpoint</span><span class="quad">Fixed-wing teacher</span>'
        '<span class="random">Seeded random GRU</span>',
    )
    html = html.replace(".wing::before, .quad::before", ".wing::before, .quad::before, .random::before")
    html = html.replace(".quad::before {background: var(--quad);}",
                        ".quad::before {background: var(--quad);} .random::before {background: #c9b4ee;}")
    html = html.replace("League policy loss", "PPO policy loss").replace("League KL", "PPO KL")
    html = html.replace("League entropy", "PPO entropy").replace("League value loss", "PPO value loss")
    html = html.replace("league_latest.html", "sanity_latest.html")
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(html)
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
