import sys, numpy as np, warnings
warnings.simplefilter("ignore")
from cfsim import CFEnv
from cfsim import state as st
e = CFEnv(2, seed=0, spawn="air", extras="none")
obs = e.reset(); hov = e.params.hover_thrust_u16()
for k in range(10): obs, *_ = e.step(np.column_stack([np.zeros(2), np.zeros(2), np.zeros(2), hov]))
obs, r, te, tr, info = e.step(np.column_stack([np.full(2, np.nan), np.zeros(2), np.zeros(2), hov]))
print("after 1 NaN-roll step: nan cols in S:", [k for k, (i, n) in st.FIELDS.items() if np.isnan(e.S[0, i:i+n]).any()])
print("pwm", e.S[0, st.PWM:st.PWM+4], "status", info["status"], "pos", info["truth"]["pos"][0])
for k in range(30): obs, r, te, tr, info = e.step(np.column_stack([np.zeros(2), np.zeros(2), np.zeros(2), hov]))
print("after 30 good steps: nan cols:", [k for k, (i, n) in st.FIELDS.items() if np.isnan(e.S[0, i:i+n]).any()], "pwm", e.S[0, st.PWM:st.PWM+4], "z", info["truth"]["pos"][0, 2], "status", info["status"])
if len(sys.argv) > 1:
    print("inf yawrate step ...", flush=True)
    e.step(np.column_stack([np.zeros(2), np.zeros(2), np.full(2, np.inf), hov]))
    print("returned")
