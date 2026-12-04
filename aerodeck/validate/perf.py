"""Benchmark build, force lookup and an RK4 step on the selected device."""

import argparse
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import torch

from aerodeck.runtime import Controls, DeckBuilder, FlightState
from aerodeck.runtime.builder import derive
from aerodeck.runtime.sim import DEFAULT_DT, _from_local, rk4
from aerodeck.surrogate.ensemble import Ensemble, LANDMARKS
from aerodeck.surrogate.model import AeroModel
from aerodeck.validate.reporting import REPORTS, report_header, write_report
from .synthetic import toy_runtime

# Section 8.3 target on the 3090.
TARGET_BATCH = 4096
BUILD_MS = 100


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if device.type == "mps":
        torch.mps.synchronize()


def measure(call, device, repeats, warmup):
    for _ in range(warmup):
        call()
    _sync(device)
    seconds = []
    value = None
    for _ in range(repeats):
        started = perf_counter()
        value = call()
        _sync(device)
        seconds.append(perf_counter() - started)
    p95 = quantiles(seconds, n=20, method="inclusive")[-1] if len(seconds) > 1 else seconds[0]
    return value, median(seconds) * 1000, p95 * 1000


@torch.inference_mode()
def main(argv=None):
    from aerodeck.grammar import aero_features, channel_mask, sample
    from aerodeck.grammar.geometry import reference_values

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="if omitted, use the initialized five-member network")
    parser.add_argument("--output", type=Path, default=REPORTS / "perf.md")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=TARGET_BATCH)
    parser.add_argument("--repeats", type=int, default=8, help="project timing repetitions")
    parser.add_argument("--warmup", type=int, default=2, help="project timing warmup iterations")
    parser.add_argument("--with-controller", action="store_true")
    parser.add_argument("--toy-runtime", action="store_true", help="time isolation using fixture mass and power")
    parser.add_argument("--phase", choices=("seed", "local", "global"), default="seed")
    opts = parser.parse_args(argv)
    device = torch.device(opts.device)
    raw = torch.as_tensor(sample(opts.batch_size, seed=0, phase=opts.phase), device=device)
    features = aero_features(raw)
    masks = channel_mask(raw)
    refs = torch.stack(reference_values(raw), -1)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if opts.checkpoint:
        builder = DeckBuilder(opts.checkpoint, device=device)
    else:
        torch.manual_seed(0)
        landmark_rows = torch.as_tensor(sample(min(LANDMARKS, opts.batch_size), seed=1, phase=opts.phase),
                                        device=device)
        ensemble = Ensemble([AeroModel(features.shape[1]) for _ in range(5)],
                            aero_features(landmark_rows)).to(device).eval()
        builder = DeckBuilder(ensemble, device=device)

    def ensemble_only():
        return builder.ensemble(features, masks, refs, table_std=False)

    def basic():
        return toy_runtime(raw, ensemble_only()) if opts.toy_runtime else builder.build(raw, derive_quantities=False)

    def build():
        if opts.toy_runtime:
            return derive(basic(), with_controller=opts.with_controller)
        return builder.build(raw, with_controller=opts.with_controller)

    _, ensemble_ms, ensemble_p95 = measure(ensemble_only, device, opts.repeats, opts.warmup)
    _, early_ms, early_p95 = measure(basic, device, opts.repeats, opts.warmup)
    deck, build_ms, build_p95 = measure(build, device, opts.repeats, opts.warmup)
    slot = deck.trim.speed.shape[-1] // 2
    x, u = deck.trim.state[:, slot], deck.trim.controls[:, slot]
    state = FlightState(x[:, :3], x[:, 3:6])
    controls = Controls(u[:, :-1], u[:, -1])
    _, lookup_ms, lookup_p95 = measure(lambda: deck.forces_moments(state, controls),
                                      device, opts.repeats * 4, opts.warmup)
    rigid = _from_local(x)
    _, step_ms, step_p95 = measure(lambda: rk4(deck, rigid, u, DEFAULT_DT),
                                  device, opts.repeats * 4, opts.warmup)
    target_applies = (device.type == "cuda" and "3090" in torch.cuda.get_device_name(device)
                      and opts.batch_size == TARGET_BATCH and not opts.with_controller and not opts.toy_runtime)
    target = ("pass" if build_ms < BUILD_MS else "fail") if target_applies else "out of target configuration"
    lines = report_header("Aero-deck runtime performance", "aerodeck.validate.perf")
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    lines += [f"Device {name}, batch {opts.batch_size}, Torch {torch.__version__}, "
              f"ensemble {len(builder.ensemble.members)} members.", "",
              f"Checkpoint `{opts.checkpoint or 'deterministically initialized'}`. "
              f"Mass/power fixture = {opts.toy_runtime}. Controller = {opts.with_controller}. "
              f"Warmups {opts.warmup}. Base repeats {opts.repeats}.",
              "Timings are synchronized wall-clock per call. Force and RK4 use four times the base repeats.", "",
              "| Stage | Median (ms) | p95 (ms) |", "|---|---:|---:|",
              f"| Ensemble including uncertainty | {ensemble_ms:.3f} | {ensemble_p95:.3f} |",
              f"| Build including mass/power | {early_ms:.3f} | {early_p95:.3f} |",
              f"| Build including trim and labels | {build_ms:.3f} | {build_p95:.3f} |",
              f"| Forces and moments | {lookup_ms:.3f} | {lookup_p95:.3f} |",
              f"| Reference RK4 6-DOF step | {step_ms:.3f} | {step_p95:.3f} |", "",
              f"Section 8.3 build target (< {BUILD_MS} ms median) **{target}**.",
              f"Lookup/RK4 median ratio {lookup_ms / step_ms:.3%}.",
              f"Designs with valid numerical deck {int(deck.valid.sum())}/{len(deck)}. "
              f"Trim points meeting residual tolerances {int(deck.trim.ok.sum())}/{deck.trim.ok.numel()}."]
    if "part_data_ok" in deck.validity:
        lines.append(f"Designs missing catalogue mass data {int((~deck.validity['part_data_ok']).sum())}/{len(deck)}.")
    if device.type == "cuda":
        lines.append(f"Peak PyTorch allocated CUDA memory {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB.")
    write_report(opts.output, lines)


if __name__ == "__main__":
    main()
