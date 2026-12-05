"""Deployment helpers: turn a policy action into exactly what the sim feeds the firmware, as cflib arguments.

Pure Python/NumPy; cflib is imported lazily (only inside ``read_firmware_tag``), so this module imports without it.

The env (``CFEnv(action_check="clip")``) passes every action through ``sanitize_actions`` and the kernel then applies
the same truncation cflib users apply (``int(thrust)``). ``to_send_setpoint`` does the identical conversion for one
drone on the real system, so the sim and the deployment script cannot drift apart:

    from cfsim.deploy import to_send_setpoint, sim_firmware_for_tag
    args = to_send_setpoint(policy_action)       # None -> send nothing this period (NaN in the action)
    if args is not None:
        cf.commander.send_setpoint(*args)        # (roll_deg, pitch_deg, yawrate_deg_s, thrust_int)

Action semantics (one row = one ``send_setpoint`` call at ``cmd_hz``):
  * a row containing ANY NaN = no packet sent this period (the firmware keeps the last setpoint; 0.5 s / 2 s watchdog)
  * thrust: cflib raises ``ValueError`` outside [0, 65535] and ``struct.pack('<H')`` needs an int -> clip, then
    truncate toward zero (``int()``)
  * roll / pitch / yawrate: cflib packs float32 (``struct.pack('<f')`` raises ``OverflowError`` beyond 3.4e38) ->
    clip to +-FLT32_MAX (this also maps +-inf to a finite value so inf never reaches the firmware)
``mode="raise"`` mirrors cflib instead: out-of-range thrust or non-float32-representable angles raise ValueError.
"""
from __future__ import annotations

import math

import numpy as np

FLT32_MAX = 3.4028234663852886e38
UINT16_MAX = 65535
ACTION_CHECK_MODES = ("clip", "raise")


def sanitize_actions(action, mode: str = "clip") -> np.ndarray:
    """(N, 4) or (4,) send_setpoint argument rows -> float64 (N, 4) exactly as the sim applies them: rows with any
    NaN become all-NaN (= no packet), thrust clipped to [0, 65535] and truncated, angles clipped to +-FLT32_MAX.
    ``mode="raise"``: raise ValueError (like cflib) instead of clipping."""
    if mode not in ACTION_CHECK_MODES:
        raise ValueError(f"mode must be one of {ACTION_CHECK_MODES}, got {mode!r}")
    a = np.array(action, dtype=np.float64, copy=True)
    a = a.reshape(-1, 4)
    nan_row = np.isnan(a).any(axis=1)
    if mode == "raise":
        ok = ~nan_row
        th = a[ok, 3]
        if np.any((th < 0) | (th > UINT16_MAX)):
            raise ValueError("thrust must be between 0 and 0xFFFF (cflib send_setpoint)")
        ang = a[ok, :3]
        if np.any(~np.isfinite(ang)) or np.any(np.abs(ang) > FLT32_MAX):
            raise ValueError("roll/pitch/yawrate must be finite float32 values")
    a[:, 3] = np.trunc(np.clip(a[:, 3], 0.0, float(UINT16_MAX)))
    a[:, :3] = np.clip(a[:, :3], -FLT32_MAX, FLT32_MAX)
    a[nan_row] = np.nan
    return a


def to_send_setpoint(action, mode: str = "clip"):
    """One drone's action (4,) -> ``(roll, pitch, yawrate, thrust_int)`` for ``cf.commander.send_setpoint``,
    or None if the action contains NaN (= do not send this period). Same conversion as the sim."""
    row = sanitize_actions(np.asarray(action, dtype=np.float64).reshape(4), mode)[0]
    if math.isnan(row[3]):
        return None
    return float(row[0]), float(row[1]), float(row[2]), int(row[3])


def unlock_packet():
    """The first packet after connecting: thrust 0 releases the commander thrust lock (crtp_commander_rpyt.c).
    The env emulates it on reset when ``unlock_on_reset=True`` (default)."""
    return 0.0, 0.0, 0.0, 0


def sim_firmware_for_tag(tag: str) -> str:
    """Map the firmware's version tag (V_STAG, e.g. "2026.08", "2025.12.1") to the cfsim ``firmware`` setting.
    Raises ValueError for untested versions, including builds with local commits ("2026.08 +5"): check
    crtp_commander_rpyt.c MIN_THRUST/MAX_THRUST and platform_defaults_cf2.h THRUST_MAX/THRUST_MIN of that build
    (they are the only version-dependent constants on the RPYT path) and use "master" or a release accordingly."""
    from .firmware import resolve_firmware
    t = str(tag).strip()
    if "+" in t or "-" in t.split(".")[-1]:
        raise ValueError(f"firmware tag {tag!r} is not a release; check its RPYT thrust limits and pick "
                         "firmware='master' (>= 0be18f4, 2026-09-15) or the release it is based on")
    return resolve_firmware(t)


def read_firmware_tag(cf, timeout: float = 2.0) -> str:  # pragma: no cover - needs cflib + hardware
    """Ask a connected ``cflib.crazyflie.Crazyflie`` for its firmware tag string (V_STAG).

    Uses the CRTP platform port (13), VERSION_COMMAND channel (1), VERSION_GET_FIRMWARE (1): the firmware
    (platformservice.c ``getFirmwareVersion``) replies with the tag, e.g. "2026.08". cflib defines the constants but
    has no public getter, so we register a port callback. Untested here (cflib is not installed in this venv)."""
    import threading

    from cflib.crtp.crtpstack import CRTPPacket, CRTPPort

    got = {}
    ev = threading.Event()

    def cb(pk):
        if pk.channel == 1 and len(pk.data) > 1 and pk.data[0] == 1:
            got["tag"] = bytes(pk.data[1:]).split(b"\0")[0].decode("ascii", "replace")
            ev.set()

    cf.add_port_callback(CRTPPort.PLATFORM, cb)
    try:
        pk = CRTPPacket()
        pk.set_header(CRTPPort.PLATFORM, 1)
        pk.data = (1,)
        cf.send_packet(pk)
        if not ev.wait(timeout):
            raise TimeoutError("no firmware version reply")
    finally:
        cf.remove_port_callback(CRTPPort.PLATFORM, cb)
    return got["tag"]
