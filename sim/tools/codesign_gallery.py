"""Publish an offline gallery from saved co-design generations."""

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch

from aerodeck.grammar import DESIGN_SPEC, FIELD_INDEX, RAW_FIELDS, design_hash
from aerodeck.grammar.geometry import reference_values
from aerodeck.runtime import DeckBuilder
from aerodeck.runtime.envelope import envelope
from fixedwing.api import DEFAULT_BANK, DEFAULT_CHECKPOINT, LOAD_MAX, SITE_RHO
from sim.tools import airframe_render as studio

RUN_LABELS = {
    "codesign-a": "All layouts · Aether",
    "codesign-mps-all": "All layouts · Mac",
    "codesign-mps-tailless": "Tailless only · Mac",
}
RATE_KEYS = ("fitness", "reach", "quad_hit", "crash", "timeout")


def checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        return {}


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def ledger(path):
    try:
        with path.open(encoding="utf-8") as stream:
            rows = (json.loads(line) for line in stream if line.strip())
            return {row["generation"]: row for row in rows}
    except FileNotFoundError:
        return {}


def digest(path):
    if path.is_file():
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()
    return None


def save_raw(rows, lookup):
    if rows is None:
        return ()
    rows = torch.atleast_2d(rows).to(torch.float32)
    hashes = design_hash(rows.numpy())
    lookup.update(zip(hashes, rows, strict=True))
    return hashes


def bank_rows(bank):
    if "raw_fields" in bank and list(bank["raw_fields"]) != list(RAW_FIELDS):
        raise ValueError("bank raw fields differ from the airframe grammar")
    return bank.get("raw")


def games_per_design(row, settings):
    # Lanes include the passing baseline, passing fresh proposals and a passing
    # incumbent when present. This also works when only the ledger is available.
    n_designs = row["baseline_gates"]["passed_both"] + row["gate_counts"]["passed_both"]
    lanes = [data["lanes"] for data in row.get("maps", {}).values() if "lanes" in data]
    if n_designs and lanes and all(count % n_designs == 0 for count in lanes):
        return sum(lanes) // n_designs
    maps = len(row.get("maps") or row["baseline"]["best"].get("by_map", {}))
    return maps * settings["games"] if maps and settings.get("games") else None


def wilson(rate, games):
    if rate is None or not games:
        return None
    # Standard normal 97.5th percentile for the two-sided 95% Wilson interval.
    z = 1.959963984540054
    p = round(rate * games) / games  # Logged float32 rates represent integer counts.
    denominator = 1 + z * z / games
    center = (p + z * z / (2 * games)) / denominator
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * games)) / games) / denominator
    return [max(0, center - radius), min(1, center + radius)]


def scores(record, games, designs=1):
    if record is None:
        return None
    return {key: record.get(key) for key in RATE_KEYS} | {"games": games * designs if games else None}


def card(record, label, generation, games, truth, raw, meshes):
    key = record["hash"]
    if key in raw:
        meshes.setdefault(key, raw[key])
    layout = next(iter(record.get("by_map", {}).values()), {}).get("layout")
    return scores(record, games) | {
        "label": label,
        "generation": generation,
        "hash": key,
        "layout": studio.LAYOUTS.get(layout, layout),
        "truth": truth.get(key),
        "reachInterval": wilson(record.get("reach"), games),
        "hasModel": key in meshes,
    }


def distribution_point(generation, fields, mix):
    values = {key: None for key in ("span", "area", "aspect", "sweep", "mass", "stall", "load")}
    if fields:
        values["span"] = fields.get("wing_span")
        values["sweep"] = fields.get("wing_sweep")
        if all(fields.get(key) is not None for key in ("wing_span", "wing_root_chord", "wing_taper")):
            raw = torch.tensor([fields.get(name, 0) for name in RAW_FIELDS], dtype=torch.float64)
            area, span, _, _ = reference_values(raw)
            values["area"] = studio.available_number(area)
            values["aspect"] = studio.available_number(span.square() / area)
        values["load"] = LOAD_MAX
    return {"generation": generation, "mix": mix or {}, "values": values}


def read_run(path, bank_hash, bank_raw, meshes, projections):
    state = checkpoint(path / "state.pt")
    artifact = checkpoint(path / "best.pt")
    metadata = state.get("metadata") or artifact.get("metadata", {})
    settings = metadata.get("settings", {})
    provenance = metadata.get("sha256", {})
    rows = ledger(path / "generations.jsonl")
    rows.update({row["generation"]: row for row in state.get("history", ())})
    history = sorted(rows.values(), key=lambda row: row["generation"])
    raw = dict(bank_raw) if bank_hash and provenance.get("bank") == bank_hash else {}
    save_raw(state.get("parents"), raw)
    save_raw(bank_rows(artifact), raw)
    for role in ("baseline_best", "evolved_best"):
        record = state.get(role)
        if record:
            save_raw(record["raw"], raw)

    # The status sidecar has aggregate counts. Per-design outcomes come from
    # the ledger; the small candidate artifact supplies the raw vectors.
    confirmed = {}
    for directory in sorted((path / "truth").glob("[0-9]*")):
        hashes = save_raw(bank_rows(checkpoint(directory / "candidates.pt")), raw)
        status = read_json(directory / "confirmed.json", {})
        if hashes and status.get("candidates") == len(hashes):
            count = status.get("confirmed_both_maps")
            if count in (0, len(hashes)):
                confirmed.update(dict.fromkeys(hashes, "confirmed" if count else "rejected"))
    for role, record in artifact.get("details", {}).items():
        status = artifact.get("truth_status", {}).get(role)
        if status in ("confirmed", "rejected"):
            confirmed[record["hash"]] = status
    for row in history:
        confirmed.update(row.get("truth", {}))
    confirmed.update(state.get("truth", {}))

    cards, fitness, timeline = [], [], []
    best, best_index = None, None
    distribution = []

    def add_distribution(number, mean, mix):
        point = distribution_point(number, mean, mix)
        distribution.append(point)
        if mean and all(name in mean for name in RAW_FIELDS):
            projections[provenance.get("surrogate")].append((mean, point["values"]))

    initial = state.get("initial_distribution_mean")
    if initial or state.get("initial_distribution_layout_mix"):
        add_distribution(0, initial, state.get("initial_distribution_layout_mix"))

    if history:
        latest = history[-1]
        baseline = latest["baseline"]["best"]
        cards.append(card(baseline, "Baseline best", latest["generation"], games_per_design(latest, settings),
                          confirmed, raw, meshes))
    else:
        baseline = artifact.get("details", {}).get("baseline")
        if baseline:
            maps = len(baseline.get("by_map", {}))
            games = maps * settings["games"] if maps and settings.get("games") else None
            cards.append(card(baseline, "Baseline best", None, games, confirmed, raw, meshes))
            evolved = artifact.get("details", {}).get("evolved")
            if evolved:
                best_index = len(cards)
                cards.append(card(evolved, "All-time best", None, games, confirmed, raw, meshes))

    for row in history:
        number = row["generation"]
        games = games_per_design(row, settings)
        record = row.get("best")
        current_index = None
        if record:
            current_index = len(cards)
            cards.append(card(record, f"Generation {number} best", number, games, confirmed, raw, meshes))
            if best is None or record["fitness"] > best["fitness"]:
                best, best_index = cards[current_index], current_index

        incumbent = row.get("evolved_best")
        incumbent_index = None
        if incumbent and (not record or best is None or incumbent["fitness"] > best["fitness"]):
            incumbent_index = len(cards)
            cards.append(card(incumbent, f"Generation {number} incumbent", number, games, confirmed, raw, meshes))
            if best is None or incumbent["fitness"] > best["fitness"]:
                best, best_index = cards[incumbent_index], incumbent_index

        timeline.append({
            "generation": number,
            "card": current_index if current_index is not None else incumbent_index,
            "retained": current_index is None and incumbent_index is not None,
        })
        fitness.append({
            "generation": number,
            "baseline": scores(row["baseline"]["mean"], games, row["baseline_gates"]["passed_both"]),
            "population": scores(row.get("mean"), games, row["new_passed_both"]),
            "generationBest": scores(record, games),
            "allTime": best,
        })
        add_distribution(number, row.get("distribution_mean"), row.get("distribution_layout_mix"))

    return {
        "id": path.name,
        "label": RUN_LABELS.get(path.name, path.name),
        "device": settings.get("device"),
        "cards": cards,
        "best": best_index,
        "history": fitness,
        "timeline": timeline,
        "distribution": distribution,
    }


@torch.no_grad()
def project_means(projections):
    """Report analytical mass and a surrogate V_S for the rounded raw centroid."""
    from aerodeck.analytic.catalogue import load
    from aerodeck.analytic.mass import mass_properties

    local_hash = digest(DEFAULT_CHECKPOINT) if projections else None
    discrete = [i for i, field in enumerate(DESIGN_SPEC) if field.kind != "continuous"]
    for source, entries in projections.items():
        raw = torch.tensor([[mean[name] for name in RAW_FIELDS] for mean, _ in entries], dtype=torch.float32)
        raw[:, discrete] = raw[:, discrete].round()
        mass = mass_properties(raw, reference_values(raw)[3], load())["mass"]
        for (_, values), value in zip(entries, mass, strict=True):
            values["mass"] = studio.available_number(value)
        if local_hash is None or source != local_hash:
            continue
        builder = DeckBuilder(DEFAULT_CHECKPOINT, device="cpu")
        # Each deck contains dense aero tables. A small offline batch keeps
        # working memory bounded as the saved history grows.
        for start in range(0, len(raw), 8):
            batch = raw[start:start + 8]
            deck = builder.build(batch, derive_quantities=False, rho=SITE_RHO)
            _, descriptors = envelope(deck, SITE_RHO, config=builder.envelope_config)
            for (_, values), value in zip(entries[start:start + len(batch)], descriptors["v_s"], strict=True):
                values["stall"] = studio.available_number(value)


def render_meshes(raw):
    if not raw:
        return {}
    result = {}
    with TemporaryDirectory(prefix="codesign-gallery-") as directory:
        path = Path(directory) / "gallery.pt"
        torch.save({"raw": torch.stack(list(raw.values()))}, path)
        for index, key in enumerate(raw):
            design = studio.read_design(path, index)
            result[key] = {field: design[field] for field in ("meshes", "prop")}
        studio.load_bank.cache_clear()
    return result


def publish(output, data):
    # Embed the same vendored three.js, OrbitControls and airframe materials.
    library = (studio.THREE / "build/three.module.js").read_text(encoding="utf-8")
    controls = (studio.THREE / "examples/jsm/controls/OrbitControls.js").read_text(encoding="utf-8")
    controls = re.sub(r"^import\s+\{[^}]+\}\s+from 'three';", "", controls, count=1)
    controls = controls.replace("export { OrbitControls };", "return OrbitControls;")
    models = studio.VIEWER[studio.VIEWER.index("const colors = "):studio.VIEWER.index("const models = ")]
    license_text = studio.PAGE[:studio.PAGE.index("<html")]
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = license_text + PAGE.replace("/*APP*/", APP).replace("/*MODELS*/", models)
    page = page.replace("/*THREE*/", library).replace("/*CONTROLS*/", controls).replace("/*DATA*/", payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(page)
            stream.close()
            temporary.chmod(0o644)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # Small offline CPU batches are faster without wide thread-pool fan-out.
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    bank_hash = digest(DEFAULT_BANK)
    bank_raw, raw, projections = {}, {}, defaultdict(list)
    if bank_hash:
        save_raw(bank_rows(checkpoint(DEFAULT_BANK)), bank_raw)
    runs = [read_run(path, bank_hash, bank_raw, raw, projections) for path in args.runs]
    project_means(projections)
    publish(args.out, {
        "runs": runs,
        "models": render_meshes(raw),
        "siteRho": SITE_RHO,
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
    })
    print(args.out.resolve(), flush=True)


PAGE = r"""<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="120">
<title>Co-design gallery · Airleague</title>
<style>
  :root {
    color-scheme: light;
    --paper: #f3f0e7;
    --sheet: #fbf9f1;
    --ink: #222e2a;
    --muted: #52615b;
    --rule: #c4c8bc;
    --accent: #285e52;
    --copper: #a24d30;
    --mono: "SF Mono", Menlo, Consolas, monospace;
    --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    font: 16px/1.45 "Avenir Next", "Trebuchet MS", sans-serif;
    color: var(--ink);
    background: var(--paper);
  }
  *, *::before, *::after { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body { margin: 0; }
  h1, h2, h3, p, dl, dd { margin: 0; }
  h1, h2 { font-family: var(--serif); font-weight: 500; letter-spacing: -.05em; line-height: 1.04; }
  a { color: inherit; }
  button, select, input { font: inherit; }
  select, button { cursor: pointer; }
  button, select {
    min-width: 0; min-height: 38px; border: 1px solid var(--rule);
    background: var(--sheet); padding: 6px 10px; color: var(--ink);
  }
  button:hover, select:hover { border-color: var(--accent); }
  button:disabled { cursor: default; color: var(--muted); }
  :focus-visible { outline: 2px solid var(--copper); outline-offset: 3px; }
  .shell { max-width: 1530px; margin: 0 auto; padding: 0 clamp(16px, 4.5vw, 70px); }
  .topline {
    border-bottom: 1px solid var(--rule); display: flex; align-items: center;
    justify-content: space-between; gap: 8px 24px; flex-wrap: wrap; padding: 12px 0;
    font: .73rem/1.5 var(--mono); color: var(--muted);
  }
  .signature { color: var(--ink); font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }
  .intro {
    display: flex; flex-wrap: wrap; align-items: end; justify-content: space-between;
    gap: 22px 32px; padding: clamp(25px, 5vw, 58px) 0 25px;
  }
  h1 { font-size: clamp(3rem, 7.5vw, 7rem); }
  h2 { font-size: clamp(2rem, 3.3vw, 3rem); }
  h3 { font-size: 1rem; }
  .intro label, .pick { display: grid; gap: 6px; min-width: 0; }
  .intro select { min-width: min(260px, 80vw); }
  .eyebrow, .pick > span { text-transform: uppercase; font: .69rem/1.4 var(--mono); letter-spacing: .1em; }
  .eyebrow { color: var(--accent); }
  .nav {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
    gap: 8px 24px; padding: 9px 0; border-top: 2px solid var(--ink); border-bottom: 1px solid var(--rule);
  }
  .nav ul { display: flex; flex-wrap: wrap; gap: 5px 20px; align-items: center; margin: 0; padding: 0; list-style: none; }
  .nav a { text-decoration: none; font-size: .86rem; font-weight: 600; }
  .nav a:hover { text-decoration: underline; }
  #run-summary { font: .73rem/1.5 var(--mono); color: var(--muted); }
  main { padding-top: 25px; }
  section[id] { scroll-margin-top: 12px; }
  .overview { display: grid; grid-template-columns: minmax(0, 1.65fr) minmax(0, 1fr); gap: 16px; }
  .panel { min-width: 0; background: var(--sheet); border: 1px solid var(--rule); }
  .panel-head, .panel-foot { padding: 16px 18px; }
  .panel-head { display: flex; justify-content: space-between; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; }
  .panel-head h2 { font-size: clamp(1.42rem, 2.8vw, 2.3rem); }
  .hint { color: var(--muted); font-size: .83rem; }
  .legend { display: flex; flex-wrap: wrap; gap: 5px 16px; padding: 0 18px; }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; font-size: .76rem; color: var(--muted); }
  .swatch { width: 16px; height: 3px; background: var(--swatch); }
  .swatch.dashed {
    background: repeating-linear-gradient(to right, var(--swatch) 0 5px, transparent 5px 8px);
  }
  .chart { position: relative; min-width: 0; margin: 0 8px; }
  .chart svg { display: block; width: 100%; height: 100%; overflow: visible; }
  .chart-large { height: 284px; }
  .chart-layout { height: 192px; }
  .chart-small { height: 106px; margin: 0; }
  .chart text { font: 10px var(--mono); fill: var(--muted); }
  .chart .gridline { stroke: #d9dcd1; }
  .chart .active-line { stroke: #7a8a81; stroke-dasharray: 3 3; }
  .chart .chart-hit:focus-visible { outline: none; stroke: var(--copper); stroke-width: 1; }
  .chart-tip {
    position: absolute; top: 5px; z-index: 3; padding: 8px 10px; width: max-content;
    max-width: 100%; border: 1px solid #79847c; background: #253932;
    color: #fff8e9; box-shadow: 0 4px 12px #182b2429; pointer-events: none;
    font-size: .75rem; line-height: 1.38;
  }
  .chart-tip strong { display: block; font-size: .8rem; }
  .tip-row + .tip-row { border-top: 1px solid #ffffff38; margin-top: 5px; padding-top: 5px; }
  .tip-values { color: #e0e8dc; }
  .scrub .panel-head { padding-bottom: 10px; }
  .slider-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 0 18px 12px; }
  .slider-row input { width: 100%; min-width: 0; accent-color: var(--accent); }
  .slider-row output { flex-shrink: 0; font: .74rem/1.3 var(--mono); color: var(--accent); }
  .stage {
    isolation: isolate; position: relative; min-width: 0; height: 190px; overflow: hidden;
    background: radial-gradient(ellipse at 47% 35%, #4d676b 0%, #324d53 42%, #1a3037 100%);
  }
  .scrub .stage { height: 212px; }
  .stage canvas {
    display: block; width: 100%; height: 100%; cursor: grab; touch-action: none;
  }
  .stage canvas:active { cursor: grabbing; }
  .stage canvas:focus-visible { outline-offset: -4px; outline-color: #f5c693; }
  .stage-message {
    display: grid; place-items: center; position: absolute; inset: 0;
    padding: 18px; color: #fff8e9; text-align: center; font-size: .85rem; pointer-events: none;
  }
  .ruler {
    position: absolute; right: 12px; bottom: 10px; color: #fff8e9; text-align: center;
    font: .66rem/1.3 var(--mono); pointer-events: none;
  }
  .ruler i { display: block; border: 1px solid currentColor; border-top: 0; height: 4px; margin: 2px auto 0; }
  .section-head {
    margin: 35px 0 13px; border-top: 1px solid var(--rule); padding-top: 14px;
    display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 7px 24px;
  }
  .distribution { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2.2fr); gap: 16px; }
  .mini-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; align-content: start; }
  .mini { min-width: 0; padding: 8px 8px 3px; }
  .mini h3 { padding-left: 4px; font-size: .8rem; }
  .mini .unit { font-weight: 400; color: var(--muted); white-space: nowrap; }
  .distribution-note { margin-top: 11px; max-width: 94ch; }
  .gallery { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 238px), 1fr)); gap: 12px; }
  .design .stage { border-bottom: 1px solid var(--rule); }
  .card-title {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    padding: 8px 11px; min-height: 45px;
  }
  .card-title h3 { font-family: var(--serif); font-size: 1.16rem; font-weight: 600; }
  .enlarge { font: .73rem/1.3 var(--mono); min-height: 30px; padding: 4px 7px; }
  .model-info { padding: 10px 11px 12px; }
  .model-info .identity { display: flex; flex-wrap: wrap; gap: 3px 10px; align-items: baseline; }
  .model-info .identity strong { font-weight: 650; }
  .model-info code { color: var(--muted); font: .73rem/1.5 var(--mono); overflow-wrap: anywhere; }
  .model-info .rates { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 4px; margin-top: 8px; }
  .model-info dt { color: var(--muted); font-size: .67rem; }
  .model-info dd { font: .78rem/1.35 var(--mono); }
  .model-info .evidence { margin-top: 7px; font-size: .73rem; }
  .model-info .truth { margin-top: 4px; color: var(--muted); font-size: .73rem; }
  .model-info .confirmed { color: var(--accent); font-weight: 650; }
  .compare { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  .compare .pick { padding: 8px 11px; }
  .compare .stage { height: clamp(220px, 27vw, 355px); }
  .compare select { width: 100%; }
  .notice { color: var(--muted); padding: 27px 18px; border: 1px solid var(--rule); background: var(--sheet); }
  #render-warning { margin-bottom: 12px; color: var(--copper); }
  dialog {
    width: min(780px, calc(100% - 26px)); max-height: calc(100% - 26px);
    padding: 0; border: 1px solid var(--rule); color: var(--ink); background: var(--sheet);
  }
  dialog::backdrop { background: #142822bd; }
  dialog .stage { height: min(57vh, 480px); }
  dialog .card-title { padding: 10px 14px; }
  footer { border-top: 1px solid var(--rule); padding: 12px 0 25px; margin-top: 32px; }
  footer p + p { margin-top: 4px; }
  @media (max-width: 925px) {
    .distribution { grid-template-columns: minmax(0, 1fr) minmax(0, 1.6fr); }
    .mini-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 690px) {
    .overview, .distribution { grid-template-columns: minmax(0, 1fr); }
    .compare { grid-template-columns: minmax(0, 1fr); }
    .chart-large { height: 254px; }
    .section-head { margin-top: 25px; }
  }
</style>
</head>
<body>
<div class="shell">
  <header>
    <div class="topline">
      <span class="signature">Airleague / AeroDeck</span>
      <span id="updated"></span>
    </div>
    <div class="intro">
      <h1>Co-design gallery</h1>
      <label><span class="eyebrow">Starting point</span><select id="run"></select></label>
    </div>
    <nav class="nav" aria-label="Gallery sections">
      <ul>
        <li><a href="#progress">Progress</a></li>
        <li><a href="#distribution">Distribution</a></li>
        <li><a href="#gallery">Airframes</a></li>
        <li><a href="#compare">Compare</a></li>
      </ul>
      <span id="run-summary" aria-live="polite"></span>
    </nav>
  </header>
  <main>
    <noscript><p class="notice">Enable JavaScript to use the gallery.</p></noscript>
    <p id="render-warning" role="status" hidden></p>
    <p id="empty" class="notice" hidden></p>
    <div id="run-content" hidden>
      <section id="progress" class="overview" aria-label="Run progress">
        <article class="panel">
          <div class="panel-head">
            <h2>Fitness by generation</h2>
            <p class="hint">Reach rate − own-crash rate</p>
          </div>
          <div id="fitness-legend" class="legend"></div>
          <div id="fitness" class="chart chart-large"></div>
          <p class="panel-foot hint">Population mean covers fresh proposals that passed both maps. All-time best tracks the highest observed evolved score.</p>
        </article>
        <article class="panel scrub">
          <div class="panel-head"><h2>Generation scrubber</h2></div>
          <label class="slider-row">
            <input id="slider" type="range" min="0" max="0" step="1" aria-label="Generation">
            <output id="slider-label" for="slider"></output>
          </label>
          <div id="scrub-stage" class="stage"></div>
          <div id="scrub-info" class="model-info"></div>
        </article>
      </section>
      <section id="distribution">
        <div class="section-head"><h2>Search distribution</h2><p class="hint">Generation 0 is the starting distribution</p></div>
        <div class="distribution">
          <article class="panel">
            <div class="panel-head"><h3>Layout mix</h3><span class="hint">Share of parent slots</span></div>
            <div id="layout-legend" class="legend"></div>
            <div id="layout" class="chart chart-layout"></div>
          </article>
          <div id="parameters" class="mini-grid"></div>
        </div>
        <p id="distribution-note" class="hint distribution-note"></p>
      </section>
      <section id="gallery">
        <div class="section-head"><h2>Generation winners</h2><p class="hint">Drag to orbit · Scroll or pinch to zoom</p></div>
        <div id="cards" class="gallery"></div>
      </section>
      <section id="compare">
        <div class="section-head"><h2>Compare airframes</h2><p class="hint">Linked camera · Same metres per pixel</p></div>
        <div class="compare">
          <article class="panel">
            <label class="pick"><span>Left airframe</span><select id="left"></select></label>
            <div id="left-stage" class="stage"></div>
            <div id="left-info" class="model-info"></div>
          </article>
          <article class="panel">
            <label class="pick"><span>Right airframe</span><select id="right"></select></label>
            <div id="right-stage" class="stage"></div>
            <div id="right-info" class="model-info"></div>
          </article>
        </div>
      </section>
    </div>
  </main>
  <footer class="hint">
    <p>Reach intervals use the 95% Wilson method for the displayed game count. Starts are paired and reused, and winners are picked on those games, so the intervals describe limited game counts and do not validate generalization.</p>
    <p>Copper surfaces mark controls. The outlined disc shows propeller sweep.</p>
  </footer>
</div>
<dialog id="enlarged" aria-labelledby="enlarged-title">
  <div class="card-title"><h3 id="enlarged-title"></h3><form method="dialog"><button type="submit">Close</button></form></div>
  <div id="enlarged-stage" class="stage"></div>
  <div id="enlarged-info" class="model-info"></div>
</dialog>
<script type="application/json" id="gallery-data">/*DATA*/</script>
<script type="module">
/*THREE*/
const StudioOrbitControls = (() => {
/*CONTROLS*/
})();
/*MODELS*/
try {
/*APP*/
} catch (error) {
  const warning = document.getElementById("render-warning");
  warning.hidden = false;
  warning.textContent = "The gallery could not load. " + error.message;
  document.documentElement.dataset.gallery = "error";
  console.error(error);
}
</script>
</body>
</html>
"""


APP = r"""
const $ = id => document.getElementById(id);
const data = JSON.parse($("gallery-data").textContent);
const finite = Number.isFinite;
const percent = value => finite(value) ? (100 * value).toFixed(1) + "%" : "—";
const score = value => finite(value) ? (value > 0 ? "+" : "") + value.toFixed(3) : "—";

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const series = [
  ["baseline", "Baseline mean", "#5e6b70", true],
  ["population", "Population mean", "#4b817c", true],
  ["generationBest", "Generation best", "#a14e31"],
  ["allTime", "All-time best", "#254b39", true],
];
const layouts = [
  ["conventional", "Conventional", "#7085a0"], ["twin-fin", "Twin-fin", "#b46e45"],
  ["tandem", "Tandem", "#8c8e4c"], ["v-tail", "V-tail", "#8d7398"],
  ["canard", "Canard", "#ad6279"], ["tailless", "Tailless", "#366c5b"],
];
const parameters = [
  ["span", "Main span", "m"], ["area", "Main area", "m²"],
  ["aspect", "Aspect ratio", ""], ["sweep", "Leading-edge sweep", "°"],
  ["mass", "Takeoff mass", "kg"], ["stall", "Stall speed Vₛ", "m/s"],
  ["load", "Max structural load", "g"],
];
const outcomes = [["reach", "Reach"], ["quad_hit", "Quad hit"], ["crash", "Own crash"], ["timeout", "Timeout"]];

function legend(host, keys) {
  host.replaceChildren(...keys.map(([, label, color, dashed]) => {
    const entry = element("span", "legend-item");
    const swatch = element("i", dashed ? "swatch dashed" : "swatch");
    swatch.style.setProperty("--swatch", color);
    entry.append(swatch, document.createTextNode(label));
    return entry;
  }));
}

function svgNode(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function tickRange(values, compact) {
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const padding = minimum === maximum ? Math.abs(minimum) * .06 || .1 : (maximum - minimum) * .08;
  const low = minimum - padding;
  const high = maximum + padding;
  const roughStep = (high - low) / (compact ? 2 : 4);
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const step = [1, 2, 2.5, 5, 10].map(factor => factor * magnitude).find(value => value >= roughStep);
  const bottom = Math.floor(low / step);
  const top = Math.ceil(high / step);
  const ticks = Array.from({length: top - bottom + 1}, (_, index) => (bottom + index) * step);
  const digits = Math.max(0, -Math.floor(Math.log10(step)) + (step / 10 ** Math.floor(Math.log10(step)) === 2.5));
  return {ticks, digits};
}

const chartDrawers = new Map();
const chartObserver = new ResizeObserver(entries => {
  for (const {target} of entries) chartDrawers.get(target)?.();
});

function chart(host, rows, options) {
  function draw() {
    const width = host.clientWidth;
    const height = host.clientHeight;
    if (!width || !height) return;
    const {keys, value, label, details, compact, bars} = options;
    const svg = svgNode("svg", {viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": label});
    const tooltip = element("div", "chart-tip");
    tooltip.setAttribute("aria-hidden", "true");
    tooltip.hidden = true;
    host.replaceChildren(svg, tooltip);

    const values = rows.flatMap(row => keys.map(([key]) => value(row, key))).filter(finite);
    if (!values.length) {
      const note = rows.length && compact ? "Unavailable" : "No saved data";
      svg.append(svgNode("text", {x: width / 2, y: height / 2, "text-anchor": "middle"}, note));
      return;
    }
    const {ticks, digits} = bars ? {ticks: [0, .25, .5, .75, 1], digits: 0} : tickRange(values, compact);
    const left = compact ? 34 : 49;
    const right = width - (compact ? 9 : 15);
    const top = 13;
    const bottom = height - 25;
    const low = ticks[0];
    const high = ticks.at(-1);
    const span = right - left;
    const y = value => bottom - (value - low) / (high - low) * (bottom - top);
    const gaps = rows.length === 1 ? 1 : rows.at(-1).generation - rows[0].generation;
    const inset = bars ? Math.min(18, span / (2 * rows.length)) : 0;
    const x = row => rows.length === 1 ? (left + right) / 2
      : left + inset + (row.generation - rows[0].generation) / gaps * (span - 2 * inset);

    for (const tick of ticks) {
      const position = y(tick);
      const caption = bars ? Math.round(tick * 100) + "%" : tick.toFixed(digits);
      svg.append(svgNode("line", {x1: left, y1: position, x2: right, y2: position, class: "gridline"}),
        svgNode("text", {x: left - 6, y: position + 3, "text-anchor": "end"}, caption));
    }
    const stride = Math.max(1, Math.ceil((rows.length - 1) / Math.max(1, Math.floor(span / 46))));
    rows.forEach((row, index) => {
      if (index !== rows.length - 1 && (index % stride || (rows.length - 1 - index < stride && index))) return;
      svg.append(svgNode("text", {x: x(row), y: height - 7, "text-anchor": "middle"}, row.generation));
    });
    if (!compact) {
      svg.append(svgNode("text", {x: 2, y: height - 7}, "Gen"));
    }

    if (bars) {
      const barWidth = Math.max(1, Math.min(32, span / rows.length * .7));
      for (const row of rows) {
        let base = 0;
        for (const [key, , color] of keys) {
          const share = value(row, key);
          if (!(share > 0)) continue;
          svg.append(svgNode("rect", {x: x(row) - barWidth / 2, y: y(base + share), width: barWidth,
            height: y(base) - y(base + share), fill: color}));
          base += share;
        }
      }
    } else {
      for (const [key, , color, dashed] of keys) {
        let path = "";
        let segment = false;
        const points = [];
        for (const row of rows) {
          const amount = value(row, key);
          if (!finite(amount)) {
            segment = false;
            continue;
          }
          const px = x(row);
          const py = y(amount);
          path += (segment ? "L" : "M") + px + "," + py;
          segment = true;
          points.push(svgNode("circle", {cx: px, cy: py, r: compact ? 2 : 3, fill: color,
            stroke: "#fbf9f1", "stroke-width": .8}));
        }
        const thickness = key === "generationBest" ? 2.6 : compact ? 1.5 : 1.8;
        svg.append(svgNode("path", {d: path, fill: "none", stroke: color, "stroke-width": thickness,
          "stroke-dasharray": dashed ? "5 4" : "none"}), ...points);
      }
    }

    const crosshair = svgNode("line", {class: "active-line", y1: top, y2: bottom, visibility: "hidden"});
    svg.append(crosshair);
    function hide() {
      tooltip.hidden = true;
      crosshair.setAttribute("visibility", "hidden");
    }
    rows.forEach((row, index) => {
      const [heading, ...lines] = details(row);
      const px = x(row);
      const start = index ? (x(rows[index - 1]) + px) / 2 : Math.min(px - 8, left);
      const end = index + 1 < rows.length ? (px + x(rows[index + 1])) / 2 : Math.max(px + 8, right);
      const hit = svgNode("rect", {x: start, y: top, width: end - start, height: bottom - top,
        class: "chart-hit", fill: "transparent", tabindex: 0, role: "img",
        "aria-label": [heading, ...lines.flat()].join(". ")});
      const show = () => {
        crosshair.setAttribute("x1", px);
        crosshair.setAttribute("x2", px);
        crosshair.setAttribute("visibility", "visible");
        tooltip.replaceChildren(element("strong", "", heading));
        for (const [title, detail] of lines) {
          const line = element("div", "tip-row", title);
          if (detail) line.append(element("div", "tip-values", detail));
          tooltip.append(line);
        }
        tooltip.hidden = false;
        const offset = px + 12 + tooltip.offsetWidth > width ? px - 12 - tooltip.offsetWidth : px + 12;
        tooltip.style.left = Math.max(0, offset) + "px";
      };
      hit.addEventListener("pointerenter", show);
      hit.addEventListener("pointerleave", hide);
      hit.addEventListener("focus", show);
      hit.addEventListener("blur", hide);
      svg.append(hit);
    });
  }
  chartDrawers.set(host, draw);
  chartObserver.observe(host);
  draw();
}

function drawCharts(run) {
  legend($("fitness-legend"), series);
  chart($("fitness"), run.history, {
    keys: series, label: "Fitness by generation",
    value: (row, key) => row[key]?.fitness,
    details: row => [`Generation ${row.generation}`, ...series.map(([key, label]) => {
      const entry = row[key];
      if (!entry) return [label + " —"];
      const record = key === "allTime" ? ` · Gen ${entry.generation} record` : "";
      const games = finite(entry.games) ? ` · ${entry.games} games` : "";
      const rates = outcomes.map(([outcome, title]) => title + " " + percent(entry[outcome])).join(" · ");
      return [label + " " + score(entry.fitness) + record + games, rates];
    })],
  });

  const active = layouts.filter(([key]) => run.distribution.some(row => row.mix[key] > 0));
  legend($("layout-legend"), active);
  chart($("layout"), run.distribution, {
    keys: active, label: "Layout mix by generation", bars: true, value: (row, key) => row.mix[key],
    details: row => [`Generation ${row.generation}`,
      ...active.map(([key, label]) => [label + " " + percent(row.mix[key])])],
  });

  $("parameters").replaceChildren();
  for (const [key, label, unit] of parameters) {
    const panel = element("article", "panel mini");
    const heading = element("h3", "", label);
    if (unit) heading.append(element("span", "unit", " / " + unit));
    const host = element("div", "chart chart-small");
    panel.append(heading, host);
    $("parameters").append(panel);
    chart(host, run.distribution, {
      keys: [[key, label, "#376a56"]], label: label + " by generation", compact: true,
      value: row => row.values[key],
      details: row => {
        const value = row.values[key];
        const text = finite(value) ? value.toFixed(3) + (unit ? " " + unit : "") : "Unavailable";
        return [`Generation ${row.generation}`, [label + " " + text]];
      },
    });
  }
  $("distribution-note").textContent =
    `Span and sweep come from the logged raw mean. Area and aspect ratio use that mean planform. Mass and Vₛ are estimates for the mean design with catalogue choices and counts rounded. Vₛ uses the run’s matching surrogate at ${data.siteRho} kg/m³ when it returns a stall speed. Max load is the simulator’s positive structural limit.`;
}

function modelInfo(host, card) {
  host.replaceChildren();
  if (!card) return;
  const identity = element("div", "identity");
  identity.append(element("strong", "", (card.layout ?? "Fixed-wing") + " · Fitness " + score(card.fitness)),
    element("code", "", card.hash));
  const rates = element("dl", "rates");
  for (const [key, title] of outcomes) {
    const cell = element("div");
    cell.append(element("dt", "", title), element("dd", "", percent(card[key])));
    rates.append(cell);
  }
  const games = finite(card.games) ? `${card.games} games` : "Game count unavailable";
  const interval = card.reachInterval
    ? " · Reach 95% interval " + card.reachInterval.map(percent).join("–")
    : "";
  const truth = card.truth === "confirmed" ? "Truth confirmed"
    : card.truth === "rejected" ? "Truth checks did not pass" : "Truth unconfirmed";
  host.append(identity, rates, element("p", "evidence", games + interval),
    element("p", "truth" + (card.truth === "confirmed" ? " confirmed" : ""), truth));
}

let renderer, scene, keyLight, ground, shownModel;
let renderingUnavailable = false;
const geometry = new Map();
const stages = new Map();
const queue = new Set();
let frame = 0;
let linked = [];
let synchronizing = false;
const direction = new Vector3(-1.26, 1.39, 1.68).normalize();
const screenRight = new Vector3(0, 1, 0).cross(direction).normalize();
const screenUp = direction.clone().cross(screenRight);

function renderContext() {
  if (renderer || renderingUnavailable) return;
  try {
    renderer = new WebGLRenderer({alpha: true, antialias: true});
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.toneMapping = ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = PCFShadowMap;
    renderer.domElement.addEventListener("webglcontextlost", event => {
      event.preventDefault();
      renderingUnavailable = true;
      for (const view of stages.values()) {
        if (view.model) stageMessage(view, "The 3D renderer was interrupted. Reload to retry.");
      }
    });
    scene = new Scene();
    scene.add(new HemisphereLight(0xf7f3e8, 0x67848e, 2.15));
    keyLight = new DirectionalLight(0xffeed5, 2.7);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.radius = 5;
    keyLight.shadow.bias = -.00025;
    scene.add(keyLight);
    const fill = new DirectionalLight(0xb6e6ff, 1.6);
    fill.position.set(2, 2, -3);
    scene.add(fill);
    ground = new Mesh(new PlaneGeometry(), new ShadowMaterial({opacity: .42, depthWrite: false}));
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    scene.add(ground);
  } catch (error) {
    renderingUnavailable = true;
    $("render-warning").hidden = false;
    $("render-warning").textContent = "WebGL could not start. Charts and airframe scores are still available.";
    console.warn(error);
  }
}

function drawStage(view) {
  if (!view.model || !view.visible || renderingUnavailable) return;
  const width = view.host.clientWidth;
  const height = view.host.clientHeight;
  if (!width || !height || !view.scale) return;
  const size = renderer.getSize(new Vector2());
  if (size.x !== width || size.y !== height) renderer.setSize(width, height, false);

  if (shownModel !== view.model) {
    if (shownModel) scene.remove(shownModel.model);
    shownModel = view.model;
    scene.add(shownModel.model);
  }
  const {radius, bottom} = view.model;
  ground.position.y = bottom - .075 * radius;
  ground.scale.setScalar(16 * radius);
  keyLight.position.set(-2.5, 6, 3.5).multiplyScalar(radius);
  const shadow = keyLight.shadow.camera;
  shadow.left = shadow.bottom = -2.5 * radius;
  shadow.right = shadow.top = 2.5 * radius;
  shadow.near = radius;
  shadow.far = 12 * radius;
  shadow.updateProjectionMatrix();
  renderer.render(scene, view.camera);

  const source = renderer.domElement;
  const canvas = view.canvas;
  if (canvas.width !== source.width || canvas.height !== source.height) {
    canvas.width = source.width;
    canvas.height = source.height;
  }
  const paint = view.paint;
  paint.clearRect(0, 0, canvas.width, canvas.height);
  paint.drawImage(source, 0, 0);
  const scale = view.scale * view.camera.zoom;
  const target = Math.min(68, width / 4) / scale;
  const decade = 10 ** Math.floor(Math.log10(target));
  const metres = [5, 2, 1].map(step => step * decade).find(value => value <= target) ?? decade;
  view.ruler.firstChild.textContent = `${+metres.toPrecision(3)} m`;
  view.ruler.lastChild.style.width = `${metres * scale}px`;
}

function schedule(view) {
  if (!view.visible) return;
  queue.add(view);
  if (!frame) {
    frame = requestAnimationFrame(() => {
      frame = 0;
      for (const pending of queue) drawStage(pending);
      queue.clear();
    });
  }
}

function syncCamera(source, target) {
  target.camera.position.copy(source.camera.position);
  target.camera.quaternion.copy(source.camera.quaternion);
  target.camera.zoom = source.camera.zoom;
  target.camera.updateProjectionMatrix();
  target.controls.target.copy(source.controls.target);
  target.controls.update();
}

function fitStage(view, scale, radius, reset) {
  const {host, camera, controls} = view;
  if (!view.model || !host.clientWidth || !host.clientHeight || !scale) return;
  view.scale = scale;
  camera.right = host.clientWidth / (2 * scale);
  camera.left = -camera.right;
  camera.top = host.clientHeight / (2 * scale);
  camera.bottom = -camera.top;
  if (reset || !view.fitted) {
    camera.position.copy(direction).multiplyScalar(4 * radius);
    camera.zoom = 1;
    controls.target.set(0, 0, 0);
  } else if (view.radius !== radius) {
    camera.position.sub(controls.target).multiplyScalar(radius / view.radius).add(controls.target);
  }
  view.radius = radius;
  camera.near = radius / 100;
  camera.far = 12 * radius;
  camera.updateProjectionMatrix();
  controls.update();
  view.fitted = true;
  schedule(view);
}

function fitViews(views, reset = false) {
  const active = views.filter(view => view.model && view.host.clientWidth && view.host.clientHeight);
  if (!active.length) return;
  // Fit the hero projection as in airframe_render. Use the most restrictive
  // pane to keep both comparison views at the same metres per pixel.
  const radius = Math.max(...active.map(view => view.model.radius));
  const scale = .76 * Math.min(...active.map(({host, model}) =>
    Math.min(host.clientWidth / (2 * model.extentX), host.clientHeight / (2 * model.extentY))));
  synchronizing = true;
  for (const view of active) fitStage(view, scale, radius, reset);
  if (active.length === 2) syncCamera(active[0], active[1]);
  synchronizing = false;
}

const stageSizer = new ResizeObserver(entries => {
  let resizePair = false;
  for (const {target} of entries) {
    const view = stages.get(target);
    if (!view) continue;
    if (linked.includes(view)) resizePair = true;
    else fitViews([view]);
  }
  if (resizePair) fitViews(linked);
});
const stageVisibility = new IntersectionObserver(entries => {
  for (const entry of entries) {
    const view = stages.get(entry.target);
    if (!view) continue;
    view.visible = entry.isIntersecting;
    if (view.visible) schedule(view);
  }
}, {rootMargin: "140px"});

function makeStage(host) {
  const canvas = element("canvas");
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "3D airframe. Drag to orbit and scroll to zoom.");
  const message = element("div", "stage-message");
  const ruler = element("div", "ruler");
  ruler.append(element("span"), element("i"));
  host.replaceChildren(canvas, ruler, message);
  const camera = new OrthographicCamera(-1, 1, 1, -1, .01, 100);
  const controls = new StudioOrbitControls(camera, canvas);
  const view = {host, canvas, paint: canvas.getContext("2d"), message, ruler, camera, controls};
  controls.minZoom = .4;
  controls.maxZoom = 5;
  controls.listenToKeyEvents(canvas);
  controls.addEventListener("change", () => {
    if (synchronizing) return;
    schedule(view);
    if (!linked.includes(view)) return;
    synchronizing = true;
    for (const sibling of linked) {
      if (sibling !== view && sibling.model) {
        syncCamera(view, sibling);
        schedule(sibling);
      }
    }
    synchronizing = false;
  });
  stages.set(host, view);
  stageSizer.observe(host);
  stageVisibility.observe(host);
  return view;
}

function stageMessage(view, text = "") {
  view.message.textContent = text;
  view.message.hidden = !text;
  view.canvas.hidden = Boolean(text);
  view.ruler.hidden = Boolean(text);
}

function assignStage(view, card, missing = "Geometry was not saved for this airframe.") {
  view.model = null;
  const design = card?.hasModel ? data.models[card.hash] : null;
  if (!design) {
    stageMessage(view, missing);
    return;
  }
  renderContext();
  if (renderingUnavailable) {
    stageMessage(view, "3D rendering is unavailable.");
    return;
  }
  if (!geometry.has(card.hash)) {
    const model = makeModel(design);
    model.extentX = 0;
    model.extentY = 0;
    for (const point of model.points) {
      model.extentX = Math.max(model.extentX, Math.abs(point.dot(screenRight)));
      model.extentY = Math.max(model.extentY, Math.abs(point.dot(screenUp)));
    }
    geometry.set(card.hash, model);
  }
  view.model = geometry.get(card.hash);
  view.canvas.setAttribute("aria-label", `3D ${card.label.toLowerCase()}. Drag to orbit and scroll to zoom.`);
  stageMessage(view);
}

function compareOptions(run, side, selected) {
  const picker = $(side);
  picker.replaceChildren();
  run.cards.forEach((card, index) => {
    const label = index === run.best && index !== 0 ? "All-time best · " + card.label : card.label;
    picker.add(new Option(`${label} / ${card.layout ?? "Fixed-wing"}`, index));
  });
  picker.disabled = !run.cards.length;
  picker.value = selected ?? "";
}

let currentRun;
let scrubber, enlarged;
const modal = $("enlarged");
$("updated").textContent = "Updated " + new Date(data.generated).toLocaleString() + " · Refreshes every 2 min";

function showEnlarged(card) {
  $("enlarged-title").textContent = card.label;
  modelInfo($("enlarged-info"), card);
  assignStage(enlarged, card);
  if (!modal.open) modal.showModal();
  fitViews([enlarged], true);
}

function renderCards(run) {
  const grid = $("cards");
  grid.replaceChildren();
  if (!run.cards.length) {
    grid.append(element("p", "hint", "No scored airframes are available yet."));
    return;
  }
  run.cards.forEach(card => {
    const article = element("article", "panel design");
    const header = element("div", "card-title");
    const open = element("button", "enlarge", "Enlarge");
    open.type = "button";
    open.setAttribute("aria-label", "Enlarge " + card.label.toLowerCase());
    open.disabled = !card.hasModel || renderingUnavailable;
    open.addEventListener("click", () => showEnlarged(card));
    header.append(element("h3", "", card.label), open);
    const host = element("div", "stage");
    const caption = element("div", "model-info");
    article.append(header, host, caption);
    grid.append(article);
    const view = makeStage(host);
    assignStage(view, card);
    open.disabled ||= renderingUnavailable;
    view.canvas.addEventListener("dblclick", () => showEnlarged(card));
    modelInfo(caption, card);
  });
}

function updateScrub() {
  const index = Number($("slider").value);
  const step = currentRun.timeline[index];
  const card = currentRun.cards[step?.card ?? (step ? -1 : 0)];
  const caption = step ? `Generation ${step.generation}${step.retained ? " · incumbent" : ""}`
    : card?.label ?? "No generation";
  $("slider-label").textContent = caption;
  $("slider").setAttribute("aria-valuetext", caption);
  assignStage(scrubber, card, card ? "Geometry was not saved for this generation."
    : "No proposal passed both maps in this generation.");
  fitViews([scrubber], !scrubber.fitted);
  modelInfo($("scrub-info"), card);
}

function updateCompare() {
  for (const [index, side] of ["left", "right"].entries()) {
    const value = $(side).value;
    const card = value === "" ? null : currentRun.cards[Number(value)];
    assignStage(linked[index], card, card ? "Geometry was not saved for this airframe."
      : "No airframe is available.");
    modelInfo($(side + "-info"), card);
  }
  fitViews(linked, true);
}

function selectRun(run) {
  if (modal.open) modal.close();
  for (const view of stages.values()) view.controls.dispose();
  stages.clear();
  queue.clear();
  stageSizer.disconnect();
  stageVisibility.disconnect();
  chartObserver.disconnect();
  chartDrawers.clear();

  currentRun = run;
  const {history, cards, distribution} = run;
  const available = Boolean(history.length || cards.length || distribution.length);
  $("run-content").hidden = !available;
  $("empty").hidden = available;
  $("empty").textContent = `Waiting for saved co-design data in ${run.id}.`;
  $("run-summary").textContent = available
    ? [run.device?.toUpperCase(), `${history.length} saved generation${history.length === 1 ? "" : "s"}`]
      .filter(Boolean).join(" / ")
    : "No data synced";
  if (!available) return;

  drawCharts(run);
  scrubber = makeStage($("scrub-stage"));
  enlarged = makeStage($("enlarged-stage"));
  linked = [makeStage($("left-stage")), makeStage($("right-stage"))];
  $("slider").max = Math.max(0, run.timeline.length - 1);
  $("slider").value = $("slider").max;
  $("slider").disabled = run.timeline.length < 2;
  updateScrub();
  renderCards(run);
  compareOptions(run, "left", cards.length ? 0 : null);
  compareOptions(run, "right", run.best ?? (cards.length ? 0 : null));
  updateCompare();
}

$("slider").addEventListener("input", updateScrub);
$("left").addEventListener("change", updateCompare);
$("right").addEventListener("change", updateCompare);
const select = $("run");
const selectionKey = "airleague-codesign-run:" + location.pathname;
for (const run of data.runs) select.add(new Option(run.label, run.id));
let remembered;
try { remembered = sessionStorage.getItem(selectionKey); } catch {}
const first = data.runs.find(run => run.id === remembered)
  ?? data.runs.find(run => run.history.length) ?? data.runs[0];
select.value = first.id;
select.addEventListener("change", () => {
  try { sessionStorage.setItem(selectionKey, select.value); } catch {}
  selectRun(data.runs.find(run => run.id === select.value));
});
selectRun(first);
document.documentElement.dataset.gallery = "ready";
"""


if __name__ == "__main__":
    main()
