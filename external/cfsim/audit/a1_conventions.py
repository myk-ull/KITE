"""Audit 1: end-to-end sign conventions through CFEnv (cflib caller args -> truth/obs)."""
import numpy as np
from cfsim import CFEnv
from cfsim.params import CrazyflieParams

def run(cmd, extras, yaw0=0.0, steps=60, seed=0):
    env = CFEnv(8, seed=seed, extras=extras, spawn="air", spawn_yaw=yaw0, randomize=(extras=="default"))
    obs = env.reset()
    hov = env.params.hover_thrust_u16()
    z0 = env.truth()["pos"][:, 2].copy()
    for k in range(steps):
        tz = obs[:, 2]
        th = np.clip(hov + 20000 * (obs[0:1,2]*0 + (z0 - 0.02) - tz) - 8000 * obs[:, 5], 0, 60000)
        a = np.column_stack([np.full(8, cmd[0]), np.full(8, cmd[1]), np.full(8, cmd[2]), th])
        obs, r, te, tr, info = env.step(a)
        assert not te.any(), info["status"]
    tr = info["truth"]
    return obs, tr

for extras in ("none", "default"):
    for yaw0 in (0.0, 1.0):
        print(f"--- extras={extras} spawn_yaw={yaw0}")
        obs, tr = run((0, 10, 0), extras, yaw0)
        R = np.array([[np.cos(yaw0), np.sin(yaw0)], [-np.sin(yaw0), np.cos(yaw0)]])
        vb = (R @ tr["vel"][:, :2].T).T  # world vel in heading frame
        print(" +pitch10: vel(heading frame) x mean %.3f y %.3f | theta_true deg %.2f | obs.pitch %.2f | obs vx %.3f" %
              (vb[:, 0].mean(), vb[:, 1].mean(), np.degrees(tr["rpy"][:, 1]).mean(), obs[:, 7].mean(), obs[:, 3].mean()))
        obs, tr = run((10, 0, 0), extras, yaw0)
        vb = (R @ tr["vel"][:, :2].T).T
        print(" +roll10 : vel(heading frame) x mean %.3f y %.3f | roll_true deg %.2f | obs.roll %.2f | obs vy %.3f" %
              (vb[:, 0].mean(), vb[:, 1].mean(), np.degrees(tr["rpy"][:, 0]).mean(), obs[:, 6].mean(), obs[:, 4].mean()))
        obs, tr = run((0, 0, 60), extras, yaw0, steps=100)
        print(" +yawrate60: true yaw change deg %.1f | omega_z deg/s %.1f | obs.yaw %.1f | obs gyro.z %.1f" %
              (np.degrees(np.unwrap(tr["rpy"][:, 2] - yaw0)).mean(), np.degrees(tr["omega"][:, 2]).mean(), obs[:, 8].mean(), obs[:, 11].mean()))
