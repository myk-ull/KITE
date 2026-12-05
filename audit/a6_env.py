import numpy as np, warnings
from cfsim import CFEnv
from cfsim.params import PARAM_NAMES, PARAM_RAND, PARAM_NOMINAL
from cfsim import state as st

# DR ranges actually applied
env = CFEnv(4096, seed=3, spawn="air")
env.reset()
P = env.P
print("param: nominal | min | max | spec")
for k, n in enumerate(PARAM_NAMES):
    spec = PARAM_RAND[n]
    col = P[:, k]
    flag = ""
    if spec is None and col.std() > 0: flag = " <-- varies but spec None"
    if spec is not None and col.std() == 0 and n != "radio_share": flag = " <-- NOT randomised"
    if spec is not None or flag:
        print(f"  {n:15s} {PARAM_NOMINAL[k]:.4g} | {col.min():.4g} | {col.max():.4g} | {spec}{flag}")
print("drafts sigma_h range", env.drafts.sigma_h.min(), env.drafts.sigma_h.max(), "tau", env.drafts.tau.min(), env.drafts.tau.max())

# NaN semantics
def nan_test(action_row, label):
    e = CFEnv(4, seed=0, spawn="air", extras="none")
    obs = e.reset()
    hov = e.params.hover_thrust_u16()
    for k in range(20):
        a = np.column_stack([np.zeros(4), np.zeros(4), np.zeros(4), hov])
        obs, *_ = e.step(a)
    a = np.tile(np.asarray(action_row, float), (4, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obs, r, te, tr, info = e.step(a)
        obs2, r, te2, tr2, info2 = e.step(np.column_stack([np.zeros(4), np.zeros(4), np.zeros(4), hov]))
    print(f"NaN test {label}: pwm after {info['truth']['pwm'][0]}, sp {e.S[0, st.SP:st.SP+4]}, ctrl {e.S[0, st.CTRL:st.CTRL+3]}, term {te[0]}/{te2[0]}, omega {info2['truth']['omega'][0]}, obs finite {np.isfinite(obs2).all()}")
nan_test([np.nan, 0, 0, 41000], "roll NaN thrust ok")
nan_test([0, 0, 0, np.nan], "thrust NaN (no packet)")
# inf test run separately (hangs)

# reset(mask) leaves R (rng) and drafts of other drones alone? Use k=1
e = CFEnv(6, seed=0, spawn="air")
e.reset()
for _ in range(5): e.step(np.tile([0, 0, 0, 41000.0], (6, 1)))
R0 = e.R.copy(); u0 = e.drafts.u.copy()
m = np.array([1, 0, 0, 0, 0, 0], bool)
e.reset(m)
print("reset mask: R untouched for others", np.array_equal(e.R[1:], R0[1:]), "| drafts untouched for others", np.allclose(e.drafts.u[1:], u0[1:]))

# determinism: same seed, different reset patterns produce identical episodes for untouched drones?
def traj(seed, threads):
    import numba
    numba.set_num_threads(threads)
    e = CFEnv(128, seed=seed, spawn="air")
    obs = e.reset(); out = []
    for k in range(100):
        a = np.column_stack([np.zeros(128), np.zeros(128), np.full(128, 30.0), e.params.hover_thrust_u16() + 3000 * (1 - obs[:, 2]) * 8])
        obs, r, te, tr, info = e.step(a); out.append(obs.copy())
    return np.array(out)
a = traj(1, 18); b = traj(1, 3); c = traj(1, 1)
print("determinism across thread counts (18 vs 3 vs 1):", np.array_equal(a, b), np.array_equal(a, c))
