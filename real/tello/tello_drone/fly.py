"""Simple Tello window: same Wi-Fi join as classes/drone, then manual sticks.

On macOS, join the TELLO network in System Settings before choosing Connect.
On Windows, open networks whose name starts with TELLO are listed every second.
Connect joins that network and opens the drone at 192.168.10.1.

Sticks (hold):
  arrows   forward / back / left / right
  W / S    up / down
  A / D    turn right / left
  1        take off
  2        land
  Space    hover

Run with the library venv if this Python does not have djitellopy:

  D:\\codebymin\\classes\\library_drone\\.venv\\Scripts\\python.exe fly.py
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIBRARY = Path(__file__).resolve().parents[1] / "library_drone"
if str(LIBRARY) not in sys.path:
    sys.path.insert(0, str(LIBRARY))


def _relaunch_in_library_venv() -> None:
    """Use library_drone's venv when this interpreter cannot import djitellopy."""
    venv_python = LIBRARY / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not venv_python.exists():
        return
    if Path(sys.executable).resolve() == venv_python.resolve():
        return
    try:
        import djitellopy  # noqa: F401
    except ImportError:
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    _relaunch_in_library_venv()

from PIL import Image, ImageTk

from tello_lib import DRONE_HOST, TelloFlyer, WifiError, current_ssid, join_tello, rejoin_known, tello_networks

BG = "#121418"
PANEL = "#1c2128"
TEXT = "#f2f4f8"
MUTED = "#9aa3b2"
FIELD = "#0e1116"
OK = "#2f6f4e"
DANGER = "#8c2f39"
ACCENT = "#1d4ed8"
BUTTON = "#2e3646"
MACOS = sys.platform == "darwin"
STICK = 40
VIDEO_W = 480
VIDEO_H = 360
# Virtual-key codes. Tk on Windows reports a release between repeats, so the
# key set is empty by the next tick unless we read the real keyboard state.
_HELD_KEYS = {
    "Up": 0x26,
    "Down": 0x28,
    "Left": 0x25,
    "Right": 0x27,
    "w": 0x57,
    "s": 0x53,
    "a": 0x41,
    "d": 0x44,
}


class FlyWindow:
    def __init__(self, *, flight_log=None) -> None:
        self.flyer = TelloFlyer(flight_log=flight_log)
        self._keys: set[str] = set()
        self._mouse = {"lr": 0, "fb": 0, "ud": 0, "yaw": 0}
        self._wifi_busy = False
        self._home_ssid: str | None = None
        self._scan_gen = 0
        self._photo = None
        self._show_video = True
        self._alive = True

        self.root = tk.Tk()
        self.root.title("Tello fly")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        left = tk.Frame(self.root, bg=BG)
        left.pack(side="left", fill="y", padx=12, pady=12)
        right = tk.Frame(self.root, bg=BG)
        right.pack(side="left", fill="both", padx=(0, 12), pady=12)

        tk.Label(
            left,
            text="Tello Wi-Fi",
            bg=BG,
            fg=TEXT,
            font=("Segoe UI", 11, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.wifi_time = tk.Label(left, text="Searching…", bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w")
        self.wifi_time.pack(fill="x", pady=(2, 4))
        self.wifi_list = tk.Listbox(
            left,
            height=8,
            width=28,
            bg=FIELD,
            fg=TEXT,
            selectbackground=ACCENT,
            selectforeground="#ffffff",
            activestyle="none",
            font=("Segoe UI", 11),
            highlightthickness=0,
            relief="flat",
            exportselection=False,
        )
        self.wifi_list.pack(fill="x")
        self.wifi_list.bind("<Double-Button-1>", lambda _event: self._connect_selected())
        self.wifi_note = tk.Label(
            left,
            text="Open networks whose name starts with TELLO.",
            bg=BG,
            fg=MUTED,
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
            wraplength=240,
        )
        self.wifi_note.pack(fill="x", pady=(6, 8))

        bar = tk.Frame(left, bg=BG)
        bar.pack(fill="x")
        self.connect_button = self._button(bar, "Connect", self._connect_selected, OK)
        self.connect_button.pack(side="left", padx=(0, 4))
        self.disconnect_button = self._button(bar, "Disconnect", self._disconnect, BUTTON)
        self.disconnect_button.pack(side="left")

        flight = tk.Frame(left, bg=BG)
        flight.pack(fill="x", pady=(10, 0))
        self.takeoff_button = self._button(flight, "Take off", self._takeoff, ACCENT)
        self.takeoff_button.pack(side="left", padx=(0, 4))
        self.land_button = self._button(flight, "Land", self._land, BUTTON)
        self.land_button.pack(side="left", padx=(0, 4))
        self.emergency_button = self._button(flight, "Emergency", self._emergency, DANGER)
        self.emergency_button.pack(side="left")

        self._solo_controls = None
        self._solo_thread = None
        self._path_window = None
        self.path_button = self._button(left, "Flight path previews", self._open_path, BUTTON)
        self.path_button.pack(anchor="w", pady=(6, 0))

        self.solo_button = self._button(left, "Fly solo out-and-back…", self._solo_flight, ACCENT)
        self.solo_button.pack(anchor="w", pady=(4, 0))

        manual = tk.LabelFrame(
            left,
            text="Manual",
            bg=BG,
            fg=TEXT,
            font=("Segoe UI", 10),
            labelanchor="nw",
        )
        manual.pack(fill="x", pady=(12, 0))
        holds = (
            (0, 1, "Forward", "fb", 1),
            (1, 0, "Left", "lr", -1),
            (1, 2, "Right", "lr", 1),
            (2, 1, "Back", "fb", -1),
            (0, 3, "Up", "ud", 1),
            (1, 3, "Down", "ud", -1),
            (2, 0, "Turn L", "yaw", -1),
            (2, 2, "Turn R", "yaw", 1),
        )
        for row, column, label, axis, sign in holds:
            button = self._button(manual, label, lambda: None, BUTTON)
            button.grid(row=row, column=column, padx=2, pady=2, sticky="nsew")
            self._bind_hold(button, axis, sign)
        tk.Label(
            manual,
            text="Hold a button, or use arrows, W/S, A/D.\n1 take off, 2 land, Space hover.",
            bg=BG,
            fg=MUTED,
            font=("Segoe UI", 8),
            justify="left",
            anchor="w",
        ).grid(row=3, column=0, columnspan=4, sticky="w", padx=4, pady=(4, 6))

        self.status = tk.Label(
            left,
            text=self.flyer.message(),
            bg=BG,
            fg=TEXT,
            font=("Segoe UI", 9),
            anchor="w",
            justify="left",
            wraplength=250,
        )
        self.status.pack(fill="x", pady=(10, 0))
        self.readout = tk.Label(left, text="Battery —    Height —", bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w")
        self.readout.pack(fill="x", pady=(4, 0))

        self.video_size = (VIDEO_W, VIDEO_H)
        self._photo = ImageTk.PhotoImage(Image.new("RGB", self.video_size, (14, 17, 22)))
        self.video = tk.Label(right, image=self._photo, bg=FIELD, bd=0)
        self.video.pack()

        logs = tk.Frame(self.root, bg=BG)
        logs.pack(side="left", fill="both", padx=(0, 12), pady=12)
        self.output_box = self._log_pane(logs, "Errors / log", "#f3d0d0", self.flyer.clear_output)
        self.command_box = self._log_pane(logs, "Commands", TEXT, self.flyer.clear_commands)
        self._output_shown = ""
        self._command_shown = ""

        self._fit_to_screen(left)

        self.root.bind("<KeyPress>", self._key_down)
        self.root.bind("<KeyRelease>", self._key_up)
        self.wifi_list.bind("<KeyPress>", self._key_down)
        self.wifi_list.bind("<KeyRelease>", self._key_up)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        if MACOS:
            self.wifi_list.pack_forget()
            self.wifi_time.pack_forget()
            self.wifi_note.configure(text="Join the TELLO network in System Settings → Wi-Fi, then click Connect.")
            self.root.bind("<FocusOut>", self._clear_manual_input)
        else:
            self._remember_home_wifi()
            self._scan_gen += 1
            self._kick_scan(self._scan_gen)
        self._tick()
        self.root.after_idle(self._open_path)

    def _fit_to_screen(self, left: tk.Frame) -> None:
        """Keep the window inside the monitor. A text label would size by characters."""
        self.root.update_idletasks()
        margin_x = 24
        margin_y = 72
        avail_w = max(320, self.root.winfo_screenwidth() - margin_x)
        avail_h = max(240, self.root.winfo_screenheight() - margin_y)
        req_w = self.root.winfo_reqwidth()
        req_h = self.root.winfo_reqheight()
        if req_w > avail_w or req_h > avail_h:
            left.update_idletasks()
            side_w = left.winfo_reqwidth() + 36
            video_w = max(160, min(VIDEO_W, avail_w - side_w))
            video_h = max(120, min(VIDEO_H, avail_h - 24, int(video_w * 3 / 4)))
            self.video_size = (video_w, video_h)
            self._photo = ImageTk.PhotoImage(Image.new("RGB", self.video_size, (14, 17, 22)))
            self.video.configure(image=self._photo)
            self.root.update_idletasks()
        self.root.geometry("+12+12")

    def _log_pane(self, parent: tk.Frame, title: str, color: str, on_clear) -> tk.Text:
        pane = tk.LabelFrame(
            parent,
            text=title,
            bg=BG,
            fg=TEXT,
            font=("Segoe UI", 10),
            labelanchor="nw",
        )
        pane.pack(fill="both", expand=True, pady=(0, 6))
        self._button(pane, "Clear", on_clear, BUTTON).pack(anchor="e", padx=6, pady=(2, 0))
        box = tk.Text(
            pane,
            height=8,
            width=36,
            bg=FIELD,
            fg=color,
            insertbackground=TEXT,
            relief="flat",
            font=("Consolas", 9),
            wrap="word",
            highlightthickness=0,
            padx=6,
            pady=4,
        )
        bar = tk.Scrollbar(pane, orient="vertical", command=box.yview, bg=PANEL, troughcolor=FIELD, bd=0)
        box.configure(yscrollcommand=bar.set, exportselection=True)
        bar.pack(side="right", fill="y", padx=(0, 4), pady=4)
        box.pack(side="left", fill="both", expand=True, padx=(6, 0), pady=(0, 6))
        box.bind("<KeyPress>", self._log_key)
        box.bind("<Control-a>", self._log_select_all)
        box.bind("<Control-A>", self._log_select_all)
        box.bind("<Button-3>", self._log_popup)
        return box

    def _button(self, parent: tk.Widget, text: str, command, color: str) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color,
            fg="#ffffff",
            activebackground=color,
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9),
            padx=8,
            pady=4,
            cursor="hand2",
        )

    def _bind_hold(self, button: tk.Button, axis: str, sign: int) -> None:
        def press(_event: tk.Event) -> None:
            self._mouse[axis] = sign

        def release(_event: tk.Event) -> None:
            if self._mouse.get(axis) == sign:
                self._mouse[axis] = 0

        button.bind("<ButtonPress-1>", press)
        button.bind("<ButtonRelease-1>", release)
        button.bind("<Leave>", release)

    def _kick_scan(self, generation: int) -> None:
        if generation != self._scan_gen or not self._alive or self._wifi_busy:
            if self._alive and generation == self._scan_gen:
                self.root.after(400, lambda: self._kick_scan(generation))
            return

        def scan() -> None:
            error = ""
            names: list[str] = []
            ssid = None
            try:
                names = tello_networks()
                ssid = current_ssid()
            except WifiError as ex:
                error = str(ex)
            except Exception as ex:
                error = str(ex)
            if self._alive:
                self.root.after(0, lambda: self._apply_scan(generation, names, ssid, error))

        threading.Thread(target=scan, name="tello-wifi-scan", daemon=True).start()

    def _apply_scan(self, generation: int, names: list[str], ssid: str | None, error: str) -> None:
        if generation != self._scan_gen or not self._alive:
            return
        chosen = self.wifi_list.curselection()
        previous = self.wifi_list.get(chosen[0]) if chosen else ""
        self.wifi_list.delete(0, "end")
        for name in names:
            self.wifi_list.insert("end", name)
        if previous in names:
            index = names.index(previous)
            self.wifi_list.selection_set(index)
            self.wifi_list.see(index)
        elif names:
            self.wifi_list.selection_set(0)
        here = f"  ·  on {ssid}" if ssid else ""
        self.wifi_time.configure(text=f"Last refresh {time.strftime('%H:%M:%S')}{here}")
        if error:
            self.wifi_note.configure(text=error)
        elif names:
            self.wifi_note.configure(
                text="Joining leaves the current Wi-Fi. The drone is then connected at 192.168.10.1."
            )
        else:
            self.wifi_note.configure(text="No open Tello Wi-Fi yet. Searching again every second.")
        self.root.after(1000, lambda: self._kick_scan(generation))

    def _connect_selected(self) -> None:
        if self._wifi_busy or self._solo_controls:
            return
        snap = self.flyer.state()
        if snap.flying or snap.connecting or snap.busy:
            return
        if MACOS:
            if not snap.connected:
                self._show_video = True
                self._run(lambda: self.flyer.connect(DRONE_HOST))
            return
        chosen = self.wifi_list.curselection()
        if not chosen:
            self.flyer.report("Select a Tello Wi-Fi network.")
            return
        ssid = self.wifi_list.get(chosen[0])
        self._show_video = True
        self._keys.clear()
        self._mouse = {"lr": 0, "fb": 0, "ud": 0, "yaw": 0}
        self.flyer.hover()
        self._wifi_busy = True

        def work() -> None:
            try:
                self._join_and_connect(ssid)
            except WifiError as ex:
                self.flyer.report(str(ex))
            except Exception as ex:
                text = str(ex)
                if text and text not in self.flyer.message():
                    self.flyer.report(f"Tello Wi-Fi failed: {text}")
            finally:
                self._wifi_busy = False

        threading.Thread(target=work, name="tello-wifi", daemon=True).start()

    def _join_and_connect(self, ssid: str) -> None:
        """Same sequence as classes/drone: join the open TELLO AP, then connect."""
        snap = self.flyer.state()
        if snap.flying:
            self.flyer.report("Land before changing Tello Wi-Fi.")
            return
        if current_ssid() == ssid and snap.connected:
            self.flyer.report(f"Already connected to {ssid}.")
            return
        self._remember_home_wifi()
        if snap.connected:
            self.flyer.disconnect()
        self.flyer.report(f"Joining {ssid}.")
        join_tello(ssid)
        self.flyer.report(f"Joined {ssid}. Connecting to the drone.")
        self.flyer.connect(DRONE_HOST)

    def _disconnect(self) -> None:
        self._keys.clear()
        self._mouse = {"lr": 0, "fb": 0, "ud": 0, "yaw": 0}
        self.flyer.hover()
        self._show_video = False
        self._clear_video()

        def disconnect() -> None:
            self.flyer.disconnect()
            if not MACOS:
                self._restore_home_wifi()

        self._run(disconnect)

    def _solo_flight(self, filename=None) -> None:
        if self._solo_controls or self._wifi_busy:
            return
        snap = self.flyer.state()
        if snap.connecting or snap.busy or snap.flying:
            self.flyer.report("Solo flight starts with the Tello grounded and idle.")
            return
        from real.tello.handover.solo import fly_solo, solo_plan

        if filename is None:
            filename = filedialog.askopenfilename(parent=self.root, title="Choose measured handover settings",
                                                  filetypes=[("JSON settings", "*.json")])
        if not filename:
            return
        try:
            settings = json.loads(Path(filename).read_text(encoding="utf-8"))
            path = solo_plan(settings)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            messagebox.showerror("Solo flight settings", str(exc), parent=self.root)
            return
        # djitellopy keeps its UDP receiver threads alive even after disconnect().
        # Release them before the solo player opens the telemetry port.
        import djitellopy.tello as sdk
        if sdk.threads_initialized:
            if not messagebox.askokcancel(
                "Switch to solo control?",
                "Close the manual connection and reopen the solo controls with these settings? "
                "You will confirm the route before takeoff.", parent=self.root,
            ):
                return
            if self.flyer.state().flying or self.flyer.state().busy:
                return
            self.flyer.shutdown()
            os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()),
                                      "--solo-settings", str(Path(filename).resolve())])
        if not messagebox.askokcancel(
            "Start solo flight?",
            "Place one grounded Tello at the surveyed origin, facing room +X. "
            "Confirm guards fitted and the area clear. Start will take off, climb to 1.5 m, "
            "move forward 0.5 m, return, and land.",
            parent=self.root,
        ):
            return
        log_dir = Path(filename).parent
        logfile = log_dir / f"solo-{time.time_ns()}.jsonl"
        controls = {name: threading.Event() for name in ("land", "emergency")}
        self._solo_controls = controls
        self.flyer.report("Solo flight starting. Land and Emergency remain available.")

        def work():
            try:
                fly_solo(settings, path, logfile, controls)
                self.flyer.report(f"Solo session ended. Check aircraft. Log: {logfile.name}")
            except Exception as exc:
                self.flyer.report(f"Solo flight: {exc}")

        self._solo_thread = threading.Thread(target=work, name="solo-flight")
        self._solo_thread.start()

    def _open_path(self) -> None:
        if self._path_window is not None and self._path_window.winfo_exists():
            self._path_window.deiconify()
            self._path_window.lift()
            return
        if __package__:
            from .path_preview import open_path
        else:
            from path_preview import open_path
        self._path_window = open_path(self.root)

    def _takeoff(self) -> None:
        if not self._solo_controls:
            self._run(self.flyer.takeoff)

    def _land(self) -> None:
        if self._solo_controls:
            self._solo_controls["land"].set()
            return
        self._keys.clear()
        self._mouse = {"lr": 0, "fb": 0, "ud": 0, "yaw": 0}
        self.flyer.hover()

        def land() -> None:
            self.flyer.land()
            self.flyer.wait_until_landed()

        self._run(land)

    def _emergency(self) -> None:
        if self._solo_controls:
            self._solo_controls["emergency"].set()
            return
        self._keys.clear()
        self._mouse = {"lr": 0, "fb": 0, "ud": 0, "yaw": 0}
        self.flyer.hover()
        self._run(self.flyer.emergency)

    def _run(self, action) -> None:
        def work() -> None:
            try:
                action()
            except Exception as ex:
                text = str(ex)
                if text and text not in self.flyer.message():
                    self.flyer.report(text)

        threading.Thread(target=work, name="tello-action", daemon=True).start()

    def _remember_home_wifi(self) -> None:
        """Keep the internet network we leave, so Disconnect can come back to it."""
        ssid = current_ssid()
        if ssid and not ssid.lower().startswith("tello"):
            self._home_ssid = ssid

    def _restore_home_wifi(self) -> None:
        ssid = self._home_ssid
        if not ssid:
            self.flyer.report("No previous internet Wi-Fi was remembered.")
            return
        self._wifi_busy = True
        try:
            if current_ssid() == ssid:
                self.flyer.report(f"Already on {ssid}.")
                return
            self.flyer.report(f"Rejoining {ssid}.")
            rejoin_known(ssid)
            self.flyer.report(f"Back on {ssid}.")
        except WifiError as ex:
            self.flyer.report(str(ex))
        except Exception as ex:
            self.flyer.report(f"Could not rejoin {ssid}: {ex}")
        finally:
            self._wifi_busy = False

    def _clear_manual_input(self, _event: tk.Event) -> None:
        self._keys.clear()
        self._mouse = dict.fromkeys(self._mouse, 0)
        self.flyer.hover()

    def _key_down(self, event: tk.Event):
        if event.keysym == "space":
            self._keys.clear()
            self.flyer.hover()
            return "break"
        if event.keysym == "1":
            if event.keysym not in self._keys:
                self._keys.add(event.keysym)
                self._takeoff()
            return "break"
        if event.keysym == "2":
            if event.keysym not in self._keys:
                self._keys.add(event.keysym)
                self._land()
            return "break"
        self._keys.add(event.keysym)
        return "break"

    def _key_up(self, event: tk.Event):
        key = event.keysym
        if _key_held(key):
            self._keys.add(key)
            return "break"
        self._keys.discard(key)
        return "break"

    def _send_sticks(self) -> None:
        focused = self.root.focus_get()
        if focused in (self.output_box, self.command_box):
            keys: set[str] = set()
        else:
            keys = {key.lower() if len(key) == 1 else key for key in self._keys}
            if focused is not None:
                keys.update(name for name in _HELD_KEYS if _key_held(name))
        forward = (1 if "Up" in keys else 0) - (1 if "Down" in keys else 0)
        left_right = (1 if "Right" in keys else 0) - (1 if "Left" in keys else 0)
        up_down = (1 if "w" in keys else 0) - (1 if "s" in keys else 0)
        yaw = (1 if "d" in keys else 0) - (1 if "a" in keys else 0)
        left_right = _merge(left_right, self._mouse["lr"])
        forward = _merge(forward, self._mouse["fb"])
        up_down = _merge(up_down, self._mouse["ud"])
        yaw = _merge(yaw, self._mouse["yaw"])
        self.flyer.set_rc(left_right * STICK, forward * STICK, up_down * STICK, yaw * STICK)

    def _tick(self) -> None:
        if not self._alive:
            return
        self._send_sticks()
        snap = self.flyer.state()
        self.status.configure(text=snap.message)
        battery = "—" if snap.battery is None else f"{snap.battery}%"
        height = "—" if snap.height_cm is None else f"{snap.height_cm:.0f} cm"
        self.readout.configure(text=f"Battery {battery}    Height {height}")
        self._paint_video()
        self._paint_buttons(snap)
        self._fill_log(self.output_box, snap.output_log, "output")
        self._fill_log(self.command_box, snap.command_log, "command")
        self._tick_timer = self.root.after(30, self._tick)

    def _fill_log(self, widget: tk.Text, lines: tuple[str, ...], kind: str) -> None:
        text = "\n".join(lines)
        shown = self._output_shown if kind == "output" else self._command_shown
        if shown == text:
            return
        at_end = widget.yview()[1] >= 0.98 or not shown
        widget.delete("1.0", "end")
        if text:
            widget.insert("1.0", text)
        if at_end:
            widget.see("end")
        if kind == "output":
            self._output_shown = text
        else:
            self._command_shown = text

    def _clear_video(self) -> None:
        self._photo = ImageTk.PhotoImage(Image.new("RGB", self.video_size, (14, 17, 22)))
        self.video.configure(image=self._photo, text="")

    def _paint_video(self) -> None:
        if not self._show_video:
            return
        frame = self.flyer.frame()
        if frame is None:
            return
        image = Image.fromarray(frame).resize(self.video_size, Image.Resampling.BILINEAR)
        self._photo = ImageTk.PhotoImage(image)
        self.video.configure(image=self._photo, text="")

    def _paint_buttons(self, snap) -> None:
        if self._solo_thread and not self._solo_thread.is_alive():
            self._solo_thread = None
            self._solo_controls = None
        active = self._solo_controls is not None
        self.solo_button.configure(state="disabled" if active or self._wifi_busy
                                   or snap.connecting or snap.busy or snap.flying else "normal")
        self.connect_button.configure(
            state="disabled" if active or self._wifi_busy or snap.connected or snap.connecting or snap.busy or snap.flying else "normal"
        )
        self.disconnect_button.configure(state="normal" if snap.connected and not snap.connecting else "disabled")
        self.takeoff_button.configure(
            state="normal" if snap.connected and not snap.flying and not snap.busy and not snap.connecting else "disabled"
        )
        self.land_button.configure(state="normal" if active or (snap.flying and not snap.busy) else "disabled")
        self.emergency_button.configure(state="normal" if active or snap.connected else "disabled")

    def _log_key(self, event: tk.Event):
        """Let the log keep selection and Ctrl+C. Other typing does not change the text."""
        if event.state & 0x4:
            return
        if event.keysym in {
            "Left",
            "Right",
            "Up",
            "Down",
            "Home",
            "End",
            "Prior",
            "Next",
            "Shift_L",
            "Shift_R",
            "Control_L",
            "Control_R",
        }:
            return
        return "break"

    def _log_select_all(self, event: tk.Event):
        self._select_log(event.widget)
        return "break"

    def _log_popup(self, event: tk.Event) -> None:
        widget = event.widget
        widget.focus_set()
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Copy", command=lambda: self._copy_log(widget))
        menu.add_command(label="Select all", command=lambda: self._select_log(widget))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _select_log(self, widget: tk.Text) -> None:
        widget.tag_add("sel", "1.0", "end-1c")
        widget.mark_set("insert", "1.0")
        widget.see("insert")

    def _copy_log(self, widget: tk.Text) -> None:
        try:
            text = widget.get("sel.first", "sel.last")
        except tk.TclError:
            text = widget.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    def _close(self) -> None:
        if self._solo_thread and self._solo_thread.is_alive():
            self._solo_controls["land"].set()
            self.flyer.report("Landing requested. Keep this window open until the session ends.")
            return
        self._alive = False
        self.root.after_cancel(self._tick_timer)
        self._scan_gen += 1
        home = self._home_ssid
        self.root.destroy()
        try:
            self.flyer.shutdown()
        except Exception:
            pass
        if home and current_ssid() != home:
            try:
                rejoin_known(home)
            except Exception:
                pass

    def run(self) -> None:
        self.root.mainloop()


def _key_held(keysym: str) -> bool:
    vk = _HELD_KEYS.get(keysym.lower() if len(keysym) == 1 else keysym)
    if os.name != "nt" or vk is None:
        return False
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def _merge(key_sign: int, mouse_sign: int) -> int:
    if key_sign:
        return key_sign
    return mouse_sign


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--solo-settings", type=Path)
    args = parser.parse_args()
    window = FlyWindow()
    if args.solo_settings:
        window.root.after_idle(lambda: window._solo_flight(args.solo_settings))
    window.run()


if __name__ == "__main__":
    main()
