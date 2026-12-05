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
