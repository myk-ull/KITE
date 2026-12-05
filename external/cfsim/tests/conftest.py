import numpy as np
import pytest

from cfsim import state as st
from cfsim.config import Room, flags_array, resolve_extras
from cfsim.core import MODE_MOTOR, MODE_SETPOINT, init_state, run_ticks
from cfsim.firmware import DEFAULT_GAINS, fw_consts
from cfsim.params import nominal_params

HOVER_N = 0.0306 * 9.81 / 4
HOVER_U16 = HOVER_N / 0.12 * 65535


class Sim:
    """Direct kernel driver for n drones (no env bookkeeping)."""

    def __init__(self, n=1, extras="none", overrides=None, pos=(0, 0, 1.0), motor=None, room=None, unlocked=True,
                 rpy=None, vel=None, omega=None, seed=1, landed=None, sp_thrust=0.0, firmware=None):
        ex = resolve_extras(extras) if isinstance(extras, str) else resolve_extras({"base": "none", **extras})
        self.room = room or Room(walls=False, crash=False)
        self.flags = flags_array(ex, self.room)
        self.p = nominal_params(n, overrides)
        self.P = self.p.arr
        m = np.full((n, 4), HOVER_N) if motor is None else np.broadcast_to(np.asarray(motor, float), (n, 4))
        self.S = init_state(self.P, np.tile(np.asarray(pos, float), (n, 1)), vel=vel, rpy=rpy, omega=omega,
                            motor_thrust=m, unlocked=unlocked, flags=self.flags, landed=landed,
                            sp_thrust=sp_thrust)
        self.R = (np.arange(n, dtype=np.uint64) + np.uint64(seed * 1000003))
        self.n = n
        self.air = np.zeros((n, 3))
        self.fext = np.zeros((n, 3))
        self.act = np.ones(n, bool)
        self.fwc = fw_consts(firmware)

    def run(self, cmd, ticks=10, mode=MODE_SETPOINT, send=True):
        cmd = np.ascontiguousarray(np.broadcast_to(np.asarray(cmd, float), (self.n, 4)))
        run_ticks(self.S, self.P, self.R, DEFAULT_GAINS, self.room.as_array(), self.flags, self.air, self.fext,
                  mode, cmd, send, ticks, self.fwc, self.act)

    def motor(self, thrust_n, ticks=10):
        self.run(thrust_n, ticks, MODE_MOTOR)

    def get(self, name):
        return st.view(self.S, name).copy()

    @property
    def rpy(self):
        from cfsim.dynamics import quat_to_rpy
        return quat_to_rpy(self.S[:, st.QUAT:st.QUAT + 4])


@pytest.fixture
def sim_cls():
    return Sim
