"""Render the pitch sequence. Run from the repo root with the project Python.

Use --select to rebuild the frozen manifest from the original local run files.
With no arguments, the manifest supplies the exact vectors for a fresh checkout.
"""

import argparse
import base64
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

from sim.tools import airframe_render as studio
from sim.tools.airframe_morph import json_lines

BANK = "fixedwing/bank/bank_v0_truth.pt"
SIZE = (1200, 500)

# Alternate planforms and preserve the original slide's Start → Evolved pairing.
# For co-design, candidates.pt is the ranked set that already flew that round.
SELECTION = [
    ("tandem-wide", BANK, 87, "explored"),
    ("all-round-1", "runs/codesign-mps-all/truth/0001/candidates.pt", 1, "design round 1"),
    ("league-twin-fin", "runs/morph-src/antioch-league-af-twinfin.jsonl", 0, "league start"),
    ("a-round-6", "runs/codesign-a/truth/0006/candidates.pt", 0, "design round 6"),
    ("all-round-7", "runs/codesign-mps-all/truth/0007/candidates.pt", 0, "design round 7"),
    ("league-tandem", "runs/morph-src/antioch-league-af-tandem.jsonl", 0, "league start"),
    ("tailless-round-2", "runs/codesign-mps-tailless/truth/0002/candidates.pt", 0, "design round 2"),
    ("twin-fin-explored", BANK, 197, "explored"),
    ("league-tailless", "runs/morph-src/aether-league-af.jsonl", 10, "league round 11"),
    ("all-round-33", "runs/codesign-mps-all/truth/0033/candidates.pt", 0, "design round 33 (all layouts)"),
    ("tandem-compact", BANK, 157, "explored"),
    ("a-round-1", "runs/codesign-a/truth/0001/candidates.pt", 1, "design round 1"),
    ("tailless-compact", BANK, 146, "explored"),
    ("tandem-narrow-chord", BANK, 223, "explored"),
    ("start", BANK, 7, "start"),
    ("evolved", "runs/codesign-mps-tailless/best.pt", "evolved", "evolved best (tailless-only)"),
]


def select_frames():
    frames = []
    ledgers = {}
    for slug, source, index, label in SELECTION:
        path = ROOT / source
        reach = None
        if path.suffix == ".jsonl":
            # The logged mean after update N is proposed in round N + 1.
            log = {row["update"]: row for row in json_lines(path)}
            raw = torch.tensor(log[index]["mean_raw"], dtype=torch.float32)
            locator = {"update": index, "field": "mean_raw"}
        else:
            bank, rows = studio.load_bank(path)
            row = bank["roles"].index(index) if isinstance(index, str) else index
            raw = rows[row].float()
            locator = {"row": row}
            if path.name == "candidates.pt":
                run = path.parents[2]
                if run not in ledgers:
                    state = torch.load(run / "state.pt", map_location="cpu", weights_only=True)
                    ledger = {r["generation"]: r for r in state["history"]}
                    ledger.update({r["generation"]: r for r in json_lines(run / "generations.jsonl")})
                    ledgers[run] = ledger
                winner = ledgers[run][int(path.parent.name)]["best"]
                if winner and winner["hash"] == studio.design_hash(raw.numpy())[0]:
                    reach = winner["reach"]
            elif path.name == "best.pt":
                reach = bank["details"][index]["reach"]
        frames.append({
            "file": slug + ".png",
            "source": {"path": source, **locator},
            "source_label": label,
            "reach_pct": round(100 * reach, 2) if reach is not None else None,
            "raw": raw.tolist(),
        })
    return {"raw_fields": studio.RAW_FIELDS, "frames": frames}


CAPTURE = """
const output = document.createElement("pre");
output.hidden = true;
document.body.append(output);
for (let index = 0; index < data.designs.length; index += 1) {
  selectModel(first, index);
  fit();
  const frame = document.createElement("output");
  frame.textContent = first.renderer.domElement.toDataURL("image/png").split(",")[1];
  output.append(frame);
}
"""


def render(work, designs):
    viewer = work / "sequence.html"
    studio.write_viewer(viewer, designs)
    page = viewer.read_text(encoding="utf-8")
    width, height = SIZE
    css = f"<style>.shot .viewport {{ inset: 0; width: {width}px; height: {height}px; }}</style>"
    # Reuse the studio scene and meshes. Fit the camera to the largest shared
    # projection once in terms of metres per pixel, including the prop discs.
    page = page.replace("</head>", f"{css}</head>", 1)
    page = page.replace("new Vector3(-1.26, 1.39, 1.68)", "new Vector3(-1.6, 1.55, .85)", 1)
    page = page.replace("wing: 0xe1d9c6", "wing: 0x427aa9", 1)
    page = page.replace(
        "const radius = Math.max(...active.map(view => view.model.radius));",
        "const modelsForFit = data.designs.map((design, index) => {\n"
        "  if (!models.has(index)) models.set(index, makeModel(design));\n"
        "  return models.get(index);\n"
        "});\n"
        "const radius = Math.max(...modelsForFit.map(model => model.radius));",
        1,
    ).replace("const scales = active.map((view, i) => {", "const scales = modelsForFit.map(model => {", 1)
    page = page.replace("point of view.model.points", "point of model.points", 1)
    page = page.replace("const [w, h] = sizes[i];", "const [w, h] = sizes[0];", 1)
    page = page.replace('document.documentElement.dataset.render = "ready";',
                        CAPTURE + '\ndocument.documentElement.dataset.render = "ready";', 1)
    viewer.write_text(page, encoding="utf-8")
    result = subprocess.run([
        *studio.chrome_command(), "--headless", "--no-first-run", "--disable-default-apps",
        "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--force-device-scale-factor=1",
        f"--user-data-dir={work / 'chrome'}", "--timeout=20000", "--dump-dom",
        viewer.as_uri() + "?shot=hero",
    ], check=True, capture_output=True, text=True, timeout=60)
    frames = re.findall(r"<output>(iVBOR[A-Za-z0-9+/=]+)</output>", result.stdout)
    if len(frames) != len(designs) or 'data-render="ready"' not in result.stdout:
        detail = re.search(r'data-render="([^"]+)"', result.stdout)
        raise RuntimeError(f"Chrome exported {len(frames)}/{len(designs)} airframes. {detail[1] if detail else ''}")
    for design, encoded in zip(designs, frames, strict=True):
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            if image.size != SIZE:
                raise ValueError(f"Unexpected render size {image.size}")
            composite = Image.new("RGBA", SIZE, "#f1f1ef")
            composite.alpha_composite(image.convert("RGBA"))
            composite.convert("RGB").save(work / design["file"], optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    manifest = OUT / "sequence.json"
    sequence = select_frames() if args.select else json.loads(manifest.read_text(encoding="utf-8"))
    frames = sequence["frames"]

    with TemporaryDirectory(prefix="pitch-airframes-") as temp:
        work = Path(temp)
        bank = work / "sequence.pt"
        torch.save({
            "raw_fields": sequence["raw_fields"],
            "raw": torch.tensor([frame["raw"] for frame in frames], dtype=torch.float32),
        }, bank)
        designs = []
        for row, frame in enumerate(frames):
            design = studio.read_design(bank, row)
            design["file"] = frame["file"]
            designs.append(design)
            frame.update(layout=design["layout"], span_m=round(design["span"], 3), design_hash=design["hash"])
            label = f"{frame['layout']} · {frame['source_label']}"
            if frame["reach_pct"] is not None:
                label += f" · reach {frame['reach_pct']:.0f}%"
            frame["label"] = label
        if len({frame["design_hash"] for frame in frames}) != len(frames):
            raise ValueError("The sequence contains duplicate designs")
        render(work, designs)
        for frame in frames:
            (work / frame["file"]).replace(OUT / frame["file"])
            print(f"{frame['file']}  {frame['label']}  {frame['span_m']:.2f} m", flush=True)

    manifest.write_text(json.dumps(sequence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # A script-tag manifest also loads when the deck is opened directly from disk.
    playback = [{key: frame[key] for key in ("file", "label")} for frame in frames]
    (OUT / "sequence.js").write_text(
        "// Generated from sequence.json by render.py.\n"
        f"const pitchAirframeSequence = {json.dumps(playback, ensure_ascii=False, indent=2)};\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
