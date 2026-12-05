"""Live x, y, z plot of the latest TelloTrack. The display refreshes 10 times a second."""

from __future__ import annotations

import tkinter as tk

import api

_WINDOW_S = 20.0
_REFRESH_MS = 100  # handoff 2.6: the position report is 10 times each second.


def open_plot(on_hold, on_land, on_emergency) -> tk.Tk:
    root = tk.Tk()
    root.title("TelloTrack")
    root.configure(bg="#121418")
    status = tk.Label(root, text="Waiting for a state packet.", bg="#121418", fg="#f2f4f8", anchor="w", justify="left")
    status.pack(fill="x", padx=8, pady=6)
    canvas = tk.Canvas(root, width=640, height=360, bg="#0e1116", highlightthickness=0)
    canvas.pack(padx=8, pady=(0, 8))
    history: list[tuple[float, tuple[float, float, float]]] = []

    def tick() -> None:
        message = api.latest.get()
        if message is not None:
            history.append((message.t, message.pos))
            while history and message.t - history[0][0] > _WINDOW_S:
                history.pop(0)
            error = "none" if message.plan_error is None else "{:.2f} {:.2f} {:.2f}".format(*message.plan_error)
            status.configure(
                text=(
                    f"ok {message.ok}   source {message.source}   battery {message.battery_pct}%"
                    f"   height {message.height_tof} m\n"
                    f"pos {message.pos[0]:.2f} {message.pos[1]:.2f} {message.pos[2]:.2f} m"
                    f"   plan_error {error} m   age {message.link_age_s:.2f} s"
                )
            )
            _draw(canvas, history)
        root.after(_REFRESH_MS, tick)

    root.bind("h", lambda _event: on_hold())
    root.bind("l", lambda _event: on_land())
    root.bind("e", lambda _event: on_emergency())
    root.after(_REFRESH_MS, tick)
    return root


def _draw(canvas: tk.Canvas, history: list[tuple[float, tuple[float, float, float]]]) -> None:
    canvas.delete("all")
    width = int(canvas["width"])
    height = int(canvas["height"])
    if len(history) < 2:
        return
    t0 = history[0][0]
    t1 = history[-1][0]
    span = max(1e-3, t1 - t0)
    colors = ("#7dd3fc", "#86efac", "#fcd34d")
    names = ("x", "y", "z")
    for axis, color, name in zip(range(3), colors, names):
        values = [point[axis] for _stamp, point in history]
        low = min(values)
        high = max(values)
        band = high - low
        if band == 0:
            band = 1.0
        points: list[float] = []
        for stamp, pos in history:
            x = 8 + (stamp - t0) / span * (width - 16)
            y = height - 16 - (pos[axis] - low) / band * (height - 32)
            points.extend((x, y))
        canvas.create_line(*points, fill=color, width=2)
        canvas.create_text(12 + axis * 70, 12, text=name, fill=color, anchor="w")
