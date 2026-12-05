"""Simple Tello flight library for VS Code / policy projects.

Built from the patterns in ``classes/drone`` (wifi join, djitellopy hooks,
stick loop, and m/s → RC conversion). Policy loading stays outside this
package; call ``set_velocity`` or ``set_rc`` from your own control loop.
"""

from .flyer import DroneState, TelloFlyer
from .velocity import rc_from_velocity
from .wifi import DRONE_HOST, WifiError, current_ssid, join_tello, rejoin_known, tello_networks

__all__ = [
    "DRONE_HOST",
    "DroneState",
    "TelloFlyer",
    "WifiError",
    "current_ssid",
    "join_tello",
    "rc_from_velocity",
    "rejoin_known",
    "tello_networks",
]

__version__ = "0.1.0"
