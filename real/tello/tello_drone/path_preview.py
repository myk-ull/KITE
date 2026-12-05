"""On-screen replay of a Tello game export, independent of the aircraft link."""

import bisect
import json
import math
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox


def read_points(name):
    data = json.loads(Path(name).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("frame") != "game":
        raise ValueError("Choose a game-frame tello.json export.")
    points = [(r["t"], r["x"], r["y"]) for r in data["trajectory"]]
    if len(points) < 2 or not all(type(v) in (float, int) and math.isfinite(v)
                                  for row in points for v in row):
        raise ValueError("Expected at least two timed XY samples.")
    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        raise ValueError("Sample times must increase.")
    return points


def open_path(parent):
    tello = Path(__file__).resolve().parents[1]
    catalog = tello / "alloy_hackathon_drone/trajectories"
    window = tk.Toplevel(parent)
    window.title("Tello flight path previews")
    choices = tk.Frame(window)
    choices.pack(side="left", fill="y")
    display = tk.Frame(window)
    display.pack(side="right")
    canvas = tk.Canvas(display, width=480, height=300, bg="#121418", highlightthickness=0)
    canvas.pack()
    status = tk.StringVar(window, "Choose a flight path to preview")
    tk.Label(display, textvariable=status).pack()
    timer = None

    def select(label, points):
        nonlocal timer
        if timer is not None:
            window.after_cancel(timer)
            timer = None
        canvas.delete("all")
        times, xs, ys = zip(*points)
        dx, dy = max(xs) - min(xs), max(ys) - min(ys)
        scale = min(440 / max(dx, 1e-9), 260 / max(dy, 1e-9))
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        pixels = [(240 + (x - cx) * scale, 150 - (y - cy) * scale) for _, x, y in points]
        canvas.create_line(*[v for pair in pixels for v in pair], fill="#75aaff", width=2)
        marker = canvas.create_oval(0, 0, 0, 0, fill="#ffb94d", outline="")
        duration = times[-1] - times[0]

        def draw(elapsed):
            index = bisect.bisect_right(times, times[0] + elapsed) - 1
            x, y = pixels[index]
            canvas.coords(marker, x-5, y-5, x+5, y+5)
            status.set(f"{label} · Top view · {elapsed:.2f} / {duration:.2f} s · {len(points)} samples")

        def tick(start):
            nonlocal timer
            elapsed = min(time.monotonic() - start, duration)
            draw(elapsed)
            timer = window.after(16, tick, start) if elapsed < duration else None

        def play():
            nonlocal timer
            if timer is not None:
                window.after_cancel(timer)
            tick(time.monotonic())

        draw(0)
        start_button.configure(state="normal", command=play)

    start_button = tk.Button(display, text="Start preview", state="disabled")
    start_button.pack()

    def add_button(label, points, select_on_load=False):
        slot = len(choices.winfo_children())
        tk.Button(choices, text=label, command=lambda: select(label, points)).grid(
            row=slot // 2, column=slot % 2, sticky="ew")
        if select_on_load or start_button["state"] == "disabled":
            select(label, points)

    def load(path, select_on_load=False):
        try:
            points = read_points(path)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            messagebox.showerror("Cannot preview trajectory", f"{path}: {exc}", parent=window)
            return
        label = path.parent.name if path.name == "tello.json" else path.stem
        add_button(label, points, select_on_load)

    def browse():
        name = filedialog.askopenfilename(parent=window, title="Choose Tello trajectory",
                                          filetypes=[("Tello trajectory", "*.json")])
        if name:
            load(Path(name), select_on_load=True)

    routes = sorted(catalog.glob("*.json")) + sorted(catalog.glob("games/*/tello.json"))
    if routes:
        for path in routes:
            load(path, select_on_load=path.parent.name == "flat-5-158-0")
    else:
        # XY preview samples from origin/main d009e69, available offline on the UI branch.
        bundled = json.loads(Path(__file__).with_name("preview_paths.json").read_text(encoding="utf-8"))
        for label, points in bundled.items():
            add_button(label, points, select_on_load=label == "flat-5-158-0")
    tk.Button(display, text="Open another file…", command=browse).pack()
    def cancel_on_close(event):
        if event.widget is window and timer is not None:
            window.after_cancel(timer)

    window.bind("<Destroy>", cancel_on_close)
    return window
