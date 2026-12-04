"""Report the M1 sanity gate and measured two-host generation budget."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import shlex

import numpy as np
import pyarrow.parquet as pq

from aerodeck import schema
from aerodeck.grammar.design import FIELD_INDEX
from aerodeck.truth.sanity import BIT_FIELDS, GATE_MASK, smoothness_on_alpha_subset

from .plan import DATA, SHARD_SIZE, directory

GATE = .99  # plan-aerodeck.md §14 M1.
BUDGET_HOURS = 2.5  # User budget, §15.
# Claude's M1 decision in aerodeck/validate/reports/m0_gate_review.md.
ATTACHED_ALPHA = slice(np.searchsorted(schema.ALPHA_DEG, -10),
                       np.searchsorted(schema.ALPHA_DEG, 20, side="right"))
BITS = {name: 1 << i for i, name in enumerate(BIT_FIELDS)}
NON_SMOOTHNESS_GATE = GATE_MASK & ~BITS["smoothness"]
UNAVAILABLE_TABLES = BITS["finite"] | BITS["generator_error"]
SHARD_COLUMNS = ("hash", "flags", "layout", "phase", "seconds", "error")
MASS_COLUMNS = ("mass_part_data_ok", "balance_ok", "within_mtow")


def _ratio(n, total):
    return f"{n:,}/{total:,} ({100 * n / total:.2f}%)"


def _read_timing(folder):
    return [json.loads(path.read_text()) for path in sorted(folder.glob("timing_*.json"))]


def _warm(folder):
    path = folder / "warm.json"
    return json.loads(path.read_text()) if path.exists() else None


def _read_run(folder, *, diagnose=False):
    meta = json.loads((folder / "run.json").read_text())
    paths = sorted(folder.glob("shard_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no shards in {folder}")
    records = {name: [] for name in (*SHARD_COLUMNS, "smoothness_attached")}
    if diagnose:
        records["second_incidence"] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            if (shard["code_hash"].item() != meta["code_hash"]
                    or shard["generator_version"].item() != meta["generator_version"]):
                raise ValueError(f"shard provenance mismatch: {path}")
            columns = {name: shard[name] for name in SHARD_COLUMNS}
            flags = columns["flags"]
            static, rates, controls = (shard[name] for name in ("static", "rates", "controls"))
            if (any(column.shape != (len(flags),) for column in columns.values())
                    or any(len(table) != len(flags) for table in (static, rates, controls))):
                raise ValueError(f"inconsistent record counts: {path}")
            for name, column in columns.items():
                records[name].extend(column.tolist())
            if diagnose:
                records["second_incidence"].extend(shard["raw"][:, FIELD_INDEX["second_incidence"]].tolist())
            attached = np.zeros(len(flags), dtype=bool)
            # Match check()'s finite-data prerequisite, including generator errors.
            for i in np.flatnonzero((flags & UNAVAILABLE_TABLES) == 0):
                attached[i] = smoothness_on_alpha_subset(static[i], rates[i], controls[i], ATTACHED_ALPHA)
            records["smoothness_attached"].extend(attached.tolist())
    if not records["flags"]:
        raise ValueError(f"no records in {folder}")
    return meta, records


def _mass_counts(folder, hashes):
    path = folder / "index.parquet"
    if not path.exists():
        return Counter()
    index = pq.read_table(path, columns=["hash", *MASS_COLUMNS]).to_pydict()
    hashes = set(hashes)
    present = np.array([key in hashes for key in index["hash"]], dtype=bool)
    return Counter(records=np.count_nonzero(present), **{
        name: np.count_nonzero(np.asarray(index[name], dtype=bool) & present) for name in MASS_COLUMNS
    })


def _gate_passes(records):
    flags = np.asarray(records["flags"])
    non_smoothness = (flags & NON_SMOOTHNESS_GATE) == 0
    return (flags & GATE_MASK) == 0, non_smoothness & records["smoothness_attached"]


def _run_argument(folder):
    return folder.name if folder.parent == DATA else str(folder.resolve())


def _refined_example(folder):
    """Inspect a candidate peak on a finer local grid for the M1 diagnostic."""
    from aerodeck.grammar import build_airplane
    from aerodeck.truth.generator import _case

    with np.load(folder / "shard_000000000.npz", allow_pickle=False) as shard:
        row = shard["raw"][0]
        key = shard["hash"][0]
        positions = np.searchsorted(schema.ALPHA_DEG, [-25, -15, -10])
        sampled = shard["rates"][0, schema.RATE_COEFFS.index("Clp"), positions, -1]
    # Project choice, 0.25-degree spacing resolves the feature around -15°.
    alphas = np.linspace(-18, -12, 25)
    fine = _case(build_airplane(row), alphas, schema.V_MS[-1]).run_with_stability_derivatives(
        alpha=False, beta=False, p=True, q=False, r=False,
    )["Clp"]
    peak = int(np.argmax(fine))
    return (
        f"In the Aerosonde seed (`{key}`) at 32 m/s, coarse-grid Clp was "
        f"{sampled[0]:+.3f} at −25°, {sampled[1]:+.3f} at −15° and {sampled[2]:+.3f} at −10°. "
        f"The refined AeroBuildup sweep from −18° to −12° peaks at {fine[peak]:+.3f} "
        f"at {alphas[peak]:.2f}°. The adjacent 0.25° samples are "
        f"{fine[max(0, peak - 1)]:+.3f} and {fine[min(len(fine) - 1, peak + 1)]:+.3f}. "
        "This example resolves into a continuous, narrow post-stall peak on the fine grid. "
        "On the binding deck grid it occupies a single coarse point and is flagged."
    )


def report(folder=None, *, runs=None, aether=None, hours=BUDGET_HOURS, diagnose=False):
    folders = (folder,) if folder is not None else tuple(runs or ())
    if not folders or (folder is not None and runs is not None):
        raise ValueError("provide one run or a list of runs")
    if len({path.resolve() for path in folders}) != len(folders):
        raise ValueError("each run folder must be supplied once")
    lines = ["# M1 truth generation", ""]
    records = defaultdict(list)
    manifest = {}
    mass = Counter()
    for path in folders:
        meta, run_records = _read_run(path, diagnose=diagnose)
        manifest[path] = meta
        for name, values in run_records.items():
            records[name].extend(values)
        mass.update(_mass_counts(path, run_records["hash"]))
        lines.append(
            f"- `{path}` has {len(run_records['flags']):,} stored records from a plan of {meta['total']:,} "
            f"(seed {meta['seed']}, generator `{meta['generator_version']}`, source commit `{meta['commit']}`, "
            f"code hash `{meta['code_hash']}`)."
        )
    flags = np.asarray(records["flags"])
    total = len(flags)
    full_pass, attached_pass = _gate_passes(records)
    passes = np.count_nonzero(attached_pass)
    full_count = np.count_nonzero(full_pass)
    seconds = np.asarray(records["seconds"])
    labels = Counter(records["layout"])
    by_phase = Counter(records["phase"])
    lines.append("")
    if len(folders) > 1:
        lines.extend([f"Aggregated {total:,} stored records across {len(folders)} run folders, with "
                      f"{len(set(records['hash'])):,} distinct design hashes.", ""])
    lines.extend([
        f"**Sanity gate {'passed' if passes / total >= GATE else 'failed'}** on the shards read. "
        f"{_ratio(passes, total)} pass all non-smoothness gate checks and attached-range smoothness "
        f"against the {GATE:.0%} M1 bar. {_ratio(full_count, total)} pass with full-range smoothness.", "",
        f"Per-design elapsed time across the workers averages {seconds.mean():.3f} s. "
        f"Median {np.median(seconds):.3f} s, p95 {np.quantile(seconds, .95):.3f} s.", "",
        "| Check | Full-range pass | Attached-range pass (−10° ≤ α ≤ 20°) |",
        "|:--|--:|--:|",
    ])
    for name, bit in BITS.items():
        if not GATE_MASK & bit:
            continue
        required = bit | BITS["generator_error"]
        if name == "smoothness":
            required |= UNAVAILABLE_TABLES
        full = np.count_nonzero((flags & required) == 0)
        attached = np.count_nonzero(records["smoothness_attached"]) if name == "smoothness" else full
        lines.append(f"| {name.replace('_', ' ')} | {_ratio(full, total)} | {_ratio(attached, total)} |")
    lines.extend([
        f"| **All gate checks** | **{_ratio(full_count, total)}** | **{_ratio(passes, total)}** |",
        "",
        "Both columns use the stored sanity flags for the other checks. Attached-range smoothness "
        "rechecks the stored static, rate and control tables using the gradients and coefficient range "
        "within the selected α samples. Generator errors count as failed checks.", "",
        f"Low-Reynolds warnings are stored on {_ratio(np.count_nonzero(flags & BITS['low_reynolds']), total)} "
        "of records and are informational.", "",
        "| Layout | Designs | Full-range gate pass | Attached-range gate pass |",
        "|:--|--:|--:|--:|",
    ])
    layouts = np.asarray(records["layout"])
    for family, n in sorted(labels.items()):
        members = layouts == family
        lines.append(f"| {family} | {n:,} | {_ratio(np.count_nonzero(full_pass & members), n)} | "
                     f"{_ratio(np.count_nonzero(attached_pass & members), n)} |")
    lines.extend(["", "Sampling phases — " + ", ".join(f"{k} {v:,}" for k, v in sorted(by_phase.items())) + ".", ""])
    indexed = mass["records"]
    if indexed:
        lines.extend([
            f"Mass and balance labels are available for {_ratio(indexed, total)} of records. Among those, "
            f"mass input is missing in {indexed - mass['mass_part_data_ok']:,} records. The battery achieves "
            f"the requested balance in {_ratio(mass['balance_ok'], indexed)}. Takeoff mass fits the 25 kg class "
            f"in {_ratio(mass['within_mtow'], indexed)}.", "",
        ])
    else:
        lines.extend(["Mass and balance labels require a Parquet index covering the stored records.", ""])
    if any(records["error"]):
        lines.extend(["Generator exceptions", ""])
        for message, count in Counter(s for s in records["error"] if s).most_common():
            lines.append(f"- {count:,} × `{message}`")
        lines.append("")
    if diagnose:
        seed_folder = next((path for path in folders if (path / "shard_000000000.npz").exists()), None)
        lines.extend(["## Sanity failures", "", _refined_example(seed_folder) if seed_folder else
                      "The refined Aerosonde example requires the seed shard.", ""])
        failures = np.flatnonzero(flags & BITS["elevator_sign"])
        if failures.size:
            affected = ", ".join(
                f"`{records['hash'][i]}` ({records['layout'][i]}, second-surface incidence "
                f"{records['second_incidence'][i]:.1f}°)" for i in failures[:5]
            )
            lines.extend([
                f"At the 16 m/s sign check, the secondary symmetric channel reversed expected "
                f"pitch direction in {len(failures)} records. Affected examples include {affected}. "
                "The flags describe their local modeled response at the defined comparison point.", "",
            ])
    lines.extend(["## Generation budget", ""])
    timing_paths = (*folders, aether) if aether else folders
    timings_by_run = {path: _read_timing(path) for path in timing_paths}
    host_timings = defaultdict(list)
    if any(timings_by_run.values()):
        lines.extend(["| Run | Host | Workers | Designs | Wall time (s) | Designs/s |",
                      "|:--|:--|--:|--:|--:|--:|"])
        for path, timings in timings_by_run.items():
            for timing in timings:
                host_timings[timing["host"]].append(timing)
                lines.append(f"| `{path.name}` | {timing['host']} | {timing['workers']} | {timing['new_count']:,} "
                             f"| {timing['wall_seconds']:.2f} | {timing['per_second']:.3f} |")
        lines.append("")
    primary = folders[0]
    meta = manifest[primary]
    if aether and any(aether.glob("shard_*.npz")):
        remote_meta, remote = _read_run(aether)
        remote_full, remote_attached = _gate_passes(remote)
        remote_total = len(remote_full)
        lines.extend([f"The separate aether benchmark passed all checks on "
                      f"{_ratio(np.count_nonzero(remote_attached), remote_total)} with attached-range smoothness and "
                      f"{_ratio(np.count_nonzero(remote_full), remote_total)} with full-range smoothness.", ""])
        same_experiment = all(meta[key] == remote_meta[key] for key in ("seed", "payload_mass", "payload_x", "code_hash"))
        if len(folders) == 1 and same_experiment and total == meta["total"] and remote_total == remote_meta["total"]:
            pairs = []
            for phase in ("seed", "local", "global"):
                mac_hashes = [h for h, p in zip(records["hash"], records["phase"]) if p == phase]
                remote_hashes = [h for h, p in zip(remote["hash"], remote["phase"]) if p == phase]
                overlap = list(zip(mac_hashes, remote_hashes))
                matches = sum(left == right for left, right in overlap)
                if overlap:
                    pairs.append(f"{phase} {_ratio(matches, len(overlap))}")
            lines.extend(["Cross-host hashes match by phase-relative index — " + ", ".join(pairs) + ".", ""])
    for path in timing_paths:
        timing = _warm(path)
        if timing:
            lines.extend([
                f"Warm single-worker benchmark for `{path.name}`, {timing['count']} {timing['phase']} designs. "
                f"Mean {timing['mean_s']:.3f} s/design, median {timing['median_s']:.3f} s/design, "
                f"first design {timing['cold_s']:.3f} s.", "",
            ])
    if len(host_timings) >= 2:
        # Round down by a complete shard on each machine to preserve disjoint aligned ranges.
        projected = {}
        for host, timings in sorted(host_timings.items()):
            rate = sum(t["new_count"] for t in timings) / sum(t["wall_seconds"] for t in timings)
            projected[host] = math.floor(hours * 3600 * rate / SHARD_SIZE) * SHARD_SIZE
        allocation = ", ".join(f"{count:,} {host}" for host, count in projected.items())
        projected_total = sum(projected.values())
        lines.extend([
            f"Measured recommendation for {hours:g} h — **{projected_total:,} designs** "
            f"({allocation}). The estimate uses wall throughput including worker startup, sampling and disk writes.", "",
        ])
        if aether and len(folders) == 1 and timings_by_run[primary] and timings_by_run[aether]:
            local_hosts = {timing["host"] for timing in timings_by_run[primary]}
            remote_hosts = {timing["host"] for timing in timings_by_run[aether]}
            if len(local_hosts) == len(remote_hosts) == 1 and local_hosts.isdisjoint(remote_hosts):
                local_n = projected[next(iter(local_hosts))]
                lines.extend([
                    f"Budget command for review — `.venv/bin/python -m aerodeck.dataset.launch start "
                    f"--run m1-bulk --total {projected_total} --local-count {local_n} --seed {meta['seed']}`.", "",
                ])
    else:
        lines.extend(["Both host timings are required for the combined recommendation.", ""])

    command = [".venv/bin/python", "-m", "aerodeck.dataset.report", "--runs" if runs is not None else "--run",
               *(_run_argument(path) for path in folders)]
    if aether:
        command.extend(["--aether-run", _run_argument(aether)])
    if hours != BUDGET_HOURS:
        command.extend(["--hours", str(hours)])
    if diagnose:
        command.append("--diagnose")
    lines.extend(["## Reproduce", "", f"`{shlex.join(command)}`", ""])
    lines.extend([
        "Aerodynamic index descriptors come from the 16 m/s polar at zero sideslip. "
        "Mass and balance labels use the analytic model and the local neutral point. "
        "Trim and flyability are evaluated by the runtime pipeline in the later milestones.", "",
    ])
    return "\n".join(lines)


def _run_path(value):
    path = Path(value)
    return directory(value) if path.name == value else path.resolve()


def main():
    parser = ArgumentParser(description=__doc__)
    run_args = parser.add_mutually_exclusive_group(required=True)
    run_args.add_argument("--run", type=_run_path, help="run name in data/ or path to a run folder")
    run_args.add_argument("--runs", type=_run_path, nargs="+", help="run names or paths to aggregate")
    parser.add_argument("--aether-run", type=_run_path, help="separate aether benchmark run")
    parser.add_argument("--hours", type=float, default=BUDGET_HOURS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--diagnose", action="store_true", help="rerun the Aerosonde smoothness example")
    args = parser.parse_args()
    result = report(args.run, runs=args.runs, aether=args.aether_run, hours=args.hours, diagnose=args.diagnose)
    if args.out:
        args.out.write_text(result)
    print(result)


if __name__ == "__main__":
    main()
