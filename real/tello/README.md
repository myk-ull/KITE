# Tello status in the main controller -untested

Physical Tello verification is pending. The status interface passed six offline checks.

The process that owns the Tello connection can pass its existing `TelloFlyer`
instance to the stage UI or logger through the read-only status interface.

```python
from real.tello.api import read_status

status = read_status(flyer)
print(status.connected, status.flying, status.battery_pct)
```

Each call reads one driver snapshot. Battery percentage can be `None`.
The connection and flight flags reflect the driver's local state. Packet age
and independently verified flight state are unavailable through this interface.

## Hardware-free example

Run from the repository root. This exercises the same consumer code using a
sample snapshot and requires only the Python standard library.

```python
from types import SimpleNamespace
from real.tello.api import read_status

class SampleFlyer:
    def state(self):
        return SimpleNamespace(connected=True, flying=False, battery=84)

print(read_status(SampleFlyer()))
```

## Hardware check record

Follow the [team handover](handover/README.md). For each run, enter the date, operator, battery ID, method, log and video reference. Keep failed runs with their measurements.

### C1. State stream

Pending. Record packet count and duration, rate in Hz, SDK version, field names and sample values.

### C2. Hover drift

Pending. Record drift on each axis, start and end battery, battery use per minute, selected battery limit and basis.

### C3. Velocity units

Pending. Record tape distance, integrated distance, velocity units and measured scale.

### C4. Axis signs

Pending. Record observed directions and heading change, room-axis mapping.

### C5. Command lag

Pending. Record command time, first visible motion time, elapsed time and video reference.

### C6. Straight path

Pending. Record midpoint and end errors for each method, smoothness and video references.

### C7. Curved path

Pending. Record trajectory ID, validation outcome, errors for both methods, selected method and reason.

### C8. Track and command loss

Pending. Record observed track rate, plan-to-motion lag, link-loss response and elapsed time.

### C9. Joint check

Pending. Record participants, observed height separation, outcome and video reference.

## MacBook Pro setup

Use Python 3.12 for the repository. On Apple Silicon with Homebrew installed:

```sh
brew install uv libusb
uv python install 3.12
cd /Users/macbeth/Documents/ChatGPT/Alloy
uv sync --locked --python 3.12 --extra aero --extra data --extra dev --extra crazyflie
```

The [standalone Tello player](handover/README.md#standalone-tello-scripted-playback)
uses the repo environment and the Mac's Wi-Fi connection to the Tello.
The older manual GUI uses Windows network and keyboard APIs. Its separate
Python package lists the GUI and djitellopy dependencies.

For Crazyflie the extra installs cflib and Numba. Connect the USB Crazyradio
and follow the [Crazyflie deployment runbook](../../external/cfsim/docs/deploy.md)
for the firmware, Flow deck and preflight checks. From the repo root this
radio scan sends no flight commands:

```sh
.venv/bin/python -c 'import cflib.crtp as c; c.init_drivers(); print(c.scan_interfaces())'
```

The Tello occupies Wi-Fi and the Crazyradio occupies USB. Ethernet or USB
tethering can provide internet during a session. Install dependencies before
joining the Tello network. If macOS requests Local Network access, permit the
terminal application used for the session. Each controller has its own entry point.

Installation references: [uv](https://docs.astral.sh/uv/getting-started/installation/)
and [Bitcraze macOS setup](https://www.bitcraze.io/documentation/repository/crazyflie-lib-python/master/installation/install/).
