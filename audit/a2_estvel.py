import numpy as np
from cfsim import CFEnv
env = CFEnv(256, seed=0, spawn="air", spawn_yaw=0.0)
obs = env.reset()
hov = env.params.hover_thrust_u16()
z0 = env.truth()["pos"][:, 2].copy() - 0.02
for k in range(60):
    th = np.clip(hov + 20000 * (z0 - obs[:, 2]) - 8000 * obs[:, 5], 0, 60000)
    a = np.column_stack([np.zeros(256), np.full(256, 10.0), np.zeros(256), th])
    obs, r, te, tr, info = env.step(a)
t = info["truth"]
print("truth vx mean", t["vel"][:, 0].mean(), " est_vel x mean", t["est_vel"][:, 0].mean(), " obs vx", obs[:, 3].mean())
print("est/true ratio mean", (t["est_vel"][:, 0] / t["vel"][:, 0]).mean(), "vel_scale param mean", env.params.est_vel_scale.mean())
print("obs_age mean ms", 1000 * info["obs_age"].mean())
# acceleration
print("approx accel", t["vel"][:, 0].mean() / 0.6)
