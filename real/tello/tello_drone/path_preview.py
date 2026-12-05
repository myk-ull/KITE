"""On-screen replay of a Tello game export, independent of the aircraft link."""

import bisect
import json
import math
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox


def open_path(parent):
    name = filedialog.askopenfilename(parent=parent, title="Choose Tello trajectory",
                                      filetypes=[("Tello trajectory", "*.json")])
    if not name:
        return
    try:
        data = json.loads(Path(name).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("frame") != "game":
            raise ValueError("Choose a game-frame tello.json export.")
        points = [(r["t"], r["x"], r["y"]) for r in data["trajectory"]]
        if len(points) < 2 or not all(type(v) in (float, int) and math.isfinite(v)
                                      for row in points for v in row):
            raise ValueError("Expected at least two timed XY samples.")
        if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
            raise ValueError("Sample times must increase.")
    except (OSError, TypeError, KeyError, ValueError) as exc:
        messagebox.showerror("Cannot preview trajectory", str(exc), parent=parent)
        return

    window = tk.Toplevel(parent)
    window.title(f"Path preview · {Path(name).parent.name}/{Path(name).name}")
    canvas = tk.Canvas(window, width=480, height=300, bg="#121418", highlightthickness=0)
    canvas.pack()
    times, xs, ys = zip(*points)
    dx, dy = max(xs) - min(xs), max(ys) - min(ys)
    scale = min(440 / max(dx, 1e-9), 260 / max(dy, 1e-9))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    pixels = [(240 + (x - cx) * scale, 150 - (y - cy) * scale) for _, x, y in points]
    canvas.create_line(*[v for pair in pixels for v in pair], fill="#75aaff", width=2)
    marker = canvas.create_oval(0, 0, 0, 0, fill="#ffb94d", outline="")
    status = tk.StringVar(window)
    tk.Label(window, textvariable=status).pack()
    duration = times[-1] - times[0]

    def draw(elapsed):
        index = bisect.bisect_right(times, times[0] + elapsed) - 1
        x, y = pixels[index]
        canvas.coords(marker, x-5, y-5, x+5, y+5)
        status.set(f"Top view · {elapsed:.2f} / {duration:.2f} s · {len(points)} samples")

    def play():
        button.configure(state="disabled")
        start = time.monotonic()

        def tick():
            elapsed = min(time.monotonic() - start, duration)
            draw(elapsed)
            if elapsed < duration:
                window.after(16, tick)
            else:
                button.configure(state="normal")
        tick()

    button = tk.Button(window, text="Play preview", command=play)
    button.pack()
    draw(0)
