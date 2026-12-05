"""cflib log-block layouts for the 13-value policy telemetry, firmware-exact quantisation, and the radio budget.

Firmware facts (crazyflie-firmware tag 2026.08):
  * src/modules/src/log.c L87-92: ``LOG_MAX_LEN 26`` data bytes per block ("4 bytes are used for block id and
    timestamp" of the 30-byte CRTP payload, crtp.h L35), ``LOG_MAX_BLOCKS 16``, ``LOG_MAX_OPS 128``.
  * log.c L568-575: data packet = [block id][24-bit LE timestamp in ms][data...] on port 5 channel 2.
  * log.c L680-700: a variable stored as float and fetched as FP16 goes through ``single2half`` (utils/src/num.c
    L48-62: round half up on mantissa bit 12, values < 2^-14 -> 0, |x| >= 65520 -> inf); a float fetched as an
    integer type is converted with a C cast (truncation toward zero).
  * stabilizer.c L133-158 ``compressState`` (every 1 kHz loop): ``stateEstimateZ.x/y/z = pos * 1000`` and
    ``vx/vy/vz = vel * 1000`` stored as int16 (C cast = truncation toward zero) -> mm and mm/s. There are NO
    compressed roll/pitch/yaw (only the packed quaternion), so attitude is fetched as FP16 of the float
    ``stateEstimate.roll/pitch/yaw`` [deg, legacy pitch sign] (stabilizer.c L732-813).
  * stabilizer.c L677-693: ``gyro.x/y/z`` LOG_FLOAT deg/s = sensorData.gyro (the filtered gyro, same as cfsim).
  * hal/src/pm_stm32f4.c L151, L519: ``pm.vbatMV`` uint16 = ``(uint16_t)(voltage * 1000)``.
  * cflib 0.1.34 crazyflie/log.py L136 ``LogConfig.MAX_LEN = 26``, L151 period in 10 ms units (>= 10 ms),
    L353-360 type ids / struct formats ('FP16' -> '<e').

Layouts (``LAYOUTS``):
  "compact" (default) ONE 26-byte block = exactly one radio packet per sample:
      stateEstimateZ.x,y,z,vx,vy,vz int16 (12 B) + stateEstimate.roll,pitch,yaw FP16 (6 B)
      + gyro.x,y,z FP16 (6 B) + pm.vbatMV uint16 (2 B) = 26 B.
    Quantisation: position 1 mm, velocity 1 mm/s (both truncated toward zero), angles / rates FP16 (11
    significant bits: yaw step 0.125 deg above 128 deg, roll/pitch < 0.008 deg below 16 deg, gyro <= 0.25 deg/s
    below 512 deg/s), vbat 1 mV (truncated).
  "float2" TWO blocks merged by firmware timestamp, full float precision for the state:
      A: stateEstimate.x,y,z,vx,vy,vz float (24 B);  B: stateEstimate.roll,pitch,yaw float (12 B) + gyro.x,y,z
      FP16 (6 B) + pm.vbatMV uint16 (2 B) = 20 B.   Costs 2 downlink packets per sample.
Extra (calibration) variables go in extra blocks (``extra_blocks``), merged by firmware timestamp as well.

The same encoder is used by ``sim_link`` (cfsim values -> bytes exactly as the firmware would send them) and the
decode path is shared with ``cflib_link`` (cflib's own ``LogConfig.unpack_log_data`` turns bytes into a dict; the
dict is mapped to the 13-vector here), so the sim telemetry carries the real quantisation.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np

LOG_MAX_LEN = 26                 # log.c L87, cflib LogConfig.MAX_LEN
CRTP_MAX_DATA = 30               # crtp.h L35
TIMESTAMP_BITS = 24              # log.c L568-575

# cflib LogTocElement.types (log.py L353-360): name -> (struct fmt, size)
TYPES = {"uint8_t": ("<B", 1), "uint16_t": ("<H", 2), "uint32_t": ("<L", 4), "int8_t": ("<b", 1),
         "int16_t": ("<h", 2), "int32_t": ("<i", 4), "FP16": ("<e", 2), "float": ("<f", 4)}

# variable -> (obs index, scale to obs units); value_obs = raw * scale
OBS_SOURCES = {
    "stateEstimateZ.x": (0, 1e-3), "stateEstimateZ.y": (1, 1e-3), "stateEstimateZ.z": (2, 1e-3),
    "stateEstimateZ.vx": (3, 1e-3), "stateEstimateZ.vy": (4, 1e-3), "stateEstimateZ.vz": (5, 1e-3),
    "stateEstimate.x": (0, 1.0), "stateEstimate.y": (1, 1.0), "stateEstimate.z": (2, 1.0),
    "stateEstimate.vx": (3, 1.0), "stateEstimate.vy": (4, 1.0), "stateEstimate.vz": (5, 1.0),
    "stateEstimate.roll": (6, 1.0), "stateEstimate.pitch": (7, 1.0), "stateEstimate.yaw": (8, 1.0),
    "gyro.x": (9, 1.0), "gyro.y": (10, 1.0), "gyro.z": (11, 1.0),
    "pm.vbatMV": (12, 1e-3), "pm.vbat": (12, 1.0),
}


@dataclass(frozen=True)
class Block:
    name: str
    variables: tuple            # ((log name, fetch_as), ...)

    @property
    def size(self) -> int:
        return sum(TYPES[f][1] for _, f in self.variables)


_ATT = (("stateEstimate.roll", "FP16"), ("stateEstimate.pitch", "FP16"), ("stateEstimate.yaw", "FP16"))
_GYR = (("gyro.x", "FP16"), ("gyro.y", "FP16"), ("gyro.z", "FP16"))
LAYOUTS = {
    "compact": (Block("obs", tuple((f"stateEstimateZ.{v}", "int16_t") for v in ("x", "y", "z", "vx", "vy", "vz"))
                      + _ATT + _GYR + (("pm.vbatMV", "uint16_t"),)),),
    "float2": (Block("obsA", tuple((f"stateEstimate.{v}", "float") for v in ("x", "y", "z", "vx", "vy", "vz"))),
               Block("obsB", tuple((n, "float") for n, _ in _ATT) + _GYR + (("pm.vbatMV", "uint16_t"),))),
}
for _lay in LAYOUTS.values():
    for _b in _lay:
        assert _b.size <= LOG_MAX_LEN, (_b.name, _b.size)


def layout(name: str = "compact") -> tuple:
    if name not in LAYOUTS:
        raise ValueError(f"unknown log layout {name!r}; known {sorted(LAYOUTS)}")
    blocks = LAYOUTS[name]
    covered = sorted({OBS_SOURCES[v][0] for b in blocks for v, _ in b.variables})
    assert covered == list(range(13)), covered
    return blocks


def extra_blocks(extra_vars, prefix: str = "extra") -> tuple:
    """Pack ``[(name, fetch_as), ...]`` into as few <= 26-byte blocks as possible (in order)."""
    blocks, cur, size = [], [], 0
    for name, fetch in extra_vars:
        if fetch not in TYPES:
            raise ValueError(f"unknown log type {fetch!r} for {name}")
        s = TYPES[fetch][1]
        if size + s > LOG_MAX_LEN:
            blocks.append(Block(f"{prefix}{len(blocks)}", tuple(cur)))
            cur, size = [], 0
        cur.append((name, fetch))
        size += s
    if cur:
        blocks.append(Block(f"{prefix}{len(blocks)}", tuple(cur)))
    return tuple(blocks)


# ---------------------------------------------------------------------------------------------- firmware emulation
def single2half(x: float) -> int:
    """utils/src/num.c L48-62 bit for bit (float32 input)."""
    num = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    s = num >> 31
    e = (num >> 23) & 0xFF
    if e == 255 and (num & 0x007FFFFF):
        return 0x7E00
    if e > 127 + 15:
        return 0xFC00 if s else 0x7C00
    if e < 127 - 15:
        return 0
    return ((s << 15) | (((e - 127 + 15) << 10) + (((num >> 13) & 0x3FF) + ((num >> 12) & 0x01)))) & 0xFFFF


def _c_int(v: float, lo: int, hi: int) -> int:
    """C float -> integer cast: truncation toward zero (out of range is UB in C; saturate here)."""
    v = float(v)
    if not math.isfinite(v):
        return 0
    return int(min(max(math.trunc(v), lo), hi))


_INT_RANGE = {"uint8_t": (0, 255), "uint16_t": (0, 65535), "uint32_t": (0, 2**32 - 1), "int8_t": (-128, 127),
              "int16_t": (-32768, 32767), "int32_t": (-2**31, 2**31 - 1)}


def firmware_raw(name: str, obs13: np.ndarray, extra: dict | None = None) -> float:
    """The value of firmware log variable ``name`` in its STORAGE type/units, from cfsim telemetry. Stored ints are
    already quantised by the firmware (stateEstimateZ via compressState, pm.vbatMV via (uint16_t))."""
    if name.startswith("stateEstimateZ."):
        i, _ = OBS_SOURCES[name]
        return float(_c_int(np.float32(obs13[i]) * np.float32(1000.0), -32768, 32767))
    if name == "pm.vbatMV":
        return float(_c_int(np.float32(obs13[12]) * np.float32(1000.0), 0, 65535))
    if name in OBS_SOURCES:
        return float(np.float32(obs13[OBS_SOURCES[name][0]]))
    if extra is not None and name in extra:
        return float(np.float32(extra[name]))
    raise KeyError(f"no source for log variable {name!r}")


def encode_block(block: Block, obs13, extra: dict | None = None) -> bytes:
    """Firmware log.c packing of one block's data bytes (without the id/timestamp header)."""
    out = bytearray()
    for name, fetch in block.variables:
        raw = firmware_raw(name, obs13, extra)
        fmt, _ = TYPES[fetch]
        if fetch == "float":
            out += struct.pack("<f", raw)
        elif fetch == "FP16":
            out += struct.pack("<H", single2half(raw))
        else:
            lo, hi = _INT_RANGE[fetch]
            out += struct.pack(fmt, _c_int(raw, lo, hi))
    assert len(out) <= LOG_MAX_LEN
    return bytes(out)


def decode_block(block: Block, data: bytes) -> dict:
    """Plain decoder (same result as cflib ``LogConfig.unpack_log_data``; used when cflib is absent)."""
    out, k = {}, 0
    for name, fetch in block.variables:
        fmt, size = TYPES[fetch]
        out[name] = struct.unpack(fmt, data[k:k + size])[0]
        k += size
    return out


def to_obs(values: dict, obs: np.ndarray | None = None) -> np.ndarray:
    """Scatter decoded log values into a 13-vector in policy units (cfsim.state.OBS_FIELDS)."""
    o = np.full(13, np.nan) if obs is None else obs
    for name, v in values.items():
        src = OBS_SOURCES.get(name)
        if src is not None:
            o[src[0]] = float(v) * src[1]
    return o


def quantise_obs(obs13, layout_name: str = "compact") -> np.ndarray:
    """What the laptop receives for a true telemetry vector after the firmware packing of ``layout_name``."""
    o = np.full(13, np.nan)
    for b in layout(layout_name):
        to_obs(decode_block(b, encode_block(b, np.asarray(obs13, float))), o)
    return o


def unwrap_ms(ts_ms: int, last_unwrapped: int | None) -> int:
    """Unwrap the firmware's 24-bit millisecond log timestamp (wraps every 4.66 h)."""
    if last_unwrapped is None:
        return int(ts_ms)
    m = 1 << TIMESTAMP_BITS
    base = last_unwrapped - (last_unwrapped % m)
    cand = base + int(ts_ms)
    if cand < last_unwrapped - m // 2:
        cand += m
    elif cand > last_unwrapped + m // 2:
        cand -= m
    return cand


# ---------------------------------------------------------------------------------------------- packet budget
def packet_budget(n_drones: int = 2, cmd_hz: float = 100.0, log_hz: float = 100.0, n_log_blocks: int = 1,
                  radio_tx_per_s: float = 1000.0, switch_penalty: float = 0.6) -> dict:
    """Transactions per second one Crazyradio PA must carry, and the share of its capacity.

    cflib (crtp/radiodriver.py 0.1.34) runs one polling thread per link that sends either the queued packet or a
    null packet and receives at most ONE downlink packet in each ACK; all links share one ``_SharedRadio`` thread
    that sets channel/address/data-rate before every packet (one extra USB control transfer when the address
    changes, crazyradio.py L181-200). So with N drones: uplink packets = N * cmd_hz, downlink packets = N * log_hz
    * n_log_blocks, and the MINIMUM number of radio transactions is N * max(cmd_hz, log_hz * n_log_blocks)
    (each downlink packet rides on the ACK of a setpoint or a poll). ``radio_tx_per_s``: measured capacity of one
    dongle talking to ONE drone (Bitcraze: ~1000/s for the PA with cflib, ~1200/s Crazyradio 2.0);
    ``switch_penalty``: capacity factor when alternating addresses (Bitcraze blog 2025-12: ~1200/s single ->
    ~600/s with >= 2 drones, i.e. 0.5; 0.6 assumed for the PA whose single-drone figure is lower).
    """
    up = n_drones * cmd_hz
    down = n_drones * log_hz * n_log_blocks
    tx_min = n_drones * max(cmd_hz, log_hz * n_log_blocks)
    cap = radio_tx_per_s * (switch_penalty if n_drones > 1 else 1.0)
    per_drone_cap = cap / max(n_drones, 1)
    return {"n_drones": n_drones, "cmd_hz": cmd_hz, "log_hz": log_hz, "n_log_blocks": n_log_blocks,
            "uplink_pkt_s": up, "downlink_pkt_s": down, "min_transactions_s": tx_min,
            "capacity_tx_s": cap, "utilisation": tx_min / cap,
            "poll_interval_ms": 1000.0 * n_drones / cap,       # time between two transactions of the same drone
            "per_drone_tx_s": per_drone_cap,
            "spare_polls_per_sample": per_drone_cap / max(cmd_hz, log_hz * n_log_blocks) - 1.0}


__all__ = ["LOG_MAX_LEN", "TYPES", "Block", "LAYOUTS", "layout", "extra_blocks", "single2half", "encode_block",
           "decode_block", "to_obs", "quantise_obs", "unwrap_ms", "packet_budget", "firmware_raw", "OBS_SOURCES"]
