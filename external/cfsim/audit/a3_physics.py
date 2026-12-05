import sys; sys.path.insert(0, "/Users/ezo/cfsim/tests")
import numpy as np
from conftest import Sim, HOVER_N
from cfsim import state as st

# 1) torque-free rotation: energy and |L| conservation (equal thrusts, no drag, no rotor inertia, no floor)
for J in ([1.45e-5, 1.45e-5, 2.25e-5], [1.2e-5, 1.6e-5, 2.25e-5]):
    s = Sim(pos=(0, 0, 1000.0), omega=np.array([[3.0, 0.5, 2.0]]), extras={"drag": False, "rotor_inertia": False},
            overrides={"J_diag": J}, motor=np.full(4, HOVER_N))
    Jd = np.array(J)
    w0 = s.get("omega")[0]; E0 = 0.5 * (Jd * w0**2).sum()
    q0 = s.get("quat")[0]
    def Lworld(s):
        q = s.get("quat")[0]; w, x, y, z = q
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        return R @ (Jd * s.get("omega")[0])
    L0 = Lworld(s)
    s.motor(np.full(4, HOVER_N), ticks=10000)
    w1 = s.get("omega")[0]; E1 = 0.5 * (Jd * w1**2).sum()
    print(f"J={J}: 10 s torque-free: dE/E = {(E1-E0)/E0:+.2e}, |dL_world|/|L| = {np.linalg.norm(Lworld(s)-L0)/np.linalg.norm(L0):.2e}, |q|-1 = {np.linalg.norm(s.get('quat')[0])-1:.1e}")

# 2) hover equilibrium thrust and pwm through firmware at 30.6 g
from cfsim.firmware import hover_thrust_u16
print("hover u16 @30.6 g:", hover_thrust_u16())

# 3) yaw torque from motor commands vs expectation kappa
s = Sim(pos=(0, 0, 1.0), extras={"rotor_inertia": False})
cmd = np.full(4, HOVER_N); d = 0.002
cmd[[1, 3]] += d; cmd[[0, 2]] -= d
s.motor(cmd, ticks=1)  # rotor lag: one tick
w = s.S[0, st.W:st.W+4]**2
tz = 0.0069928948992470565 * (-w[0] + w[1] - w[2] + w[3])
print("yaw: omega_z after 1 tick", s.S[0, st.OMEGA+2], " expected kappa*sum/Izz*dt", tz / 2.25e-5 * 1e-3)

# 4) drag direction in body frame: drone at 45 deg yaw moving +x world, drag should oppose world velocity
s = Sim(pos=(0, 0, 100.0), vel=np.array([[1.0, 0, 0]]), rpy=np.array([[0, 0, np.pi/4]]), extras={"rotor_inertia": False})
s.motor(np.full(4, HOVER_N), ticks=1)
dv = s.get("vel")[0] - np.array([1.0, 0, 0])
print("drag dv (1 tick) world:", dv, " expected ~ -[Dx,0,0]/m*dt =", -0.01351483/0.0306*1e-3)
