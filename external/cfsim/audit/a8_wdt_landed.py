import sys; sys.path.insert(0, "/Users/ezo/cfsim/tests")
import numpy as np
from conftest import Sim, HOVER_U16
from cfsim import state as st
s = Sim(pos=(0, 0, 0.3))
for _ in range(20): s.run([0, 0, 0, HOVER_U16])          # flying -> FLOWN
for _ in range(150): s.run([0, 0, 0, 0])                  # land with thrust 0 (motors off) for 1.5 s
print("landed", s.S[0, st.LANDED], "z", s.S[0, st.POS + 2])
for _ in range(300): s.run([np.nan] * 4)                  # laptop stops sending for 3 s while landed
print("FW_LOCK after 3 s silence while landed (firmware: Landed state has no WDT->lock transition):", s.S[0, st.FW_LOCK])
s2 = Sim(pos=(0, 0, 1.0)); s2.run([0, 0, 0, 65535]); print("decoded thrust for 65535:", s2.S[0, st.SP + 3])
