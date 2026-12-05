"""Render the league's live JSONL history as a self-contained flight dashboard."""

import argparse
import json
from pathlib import Path

from .panel import read_rows


def render(root, output=None):
    root = Path(root)
    output = Path(output) if output else root / "dashboard.html"
    data = {
        "metrics": read_rows(root / "metrics.jsonl"),
        "evals": read_rows(root / "evals.jsonl"),
    }
    template = Path(__file__).with_name("dashboard.html").read_text()
    embedded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    temporary = output.with_suffix(".tmp")
    temporary.write_text(template.replace("/*RUN_DATA*/", embedded))
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    render(args.run, args.out)


if __name__ == "__main__":
    main()
