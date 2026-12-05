"""audit-ml: implied xy position drift of the cfsim Flow-deck estimator error model (cfsim/estimator.py).

Model as implemented: n_v = OU(sigma = est_vel_sigma * max(1, h/0.5), tau = est_vel_tau) per axis,
v_est = (1 + est_vel_scale) * v_true + n_v, p_est = integral(v_est). No velocity bias term.
est_vel_sigma ~ U(0.015, 0.06) (nominal 0.03), est_vel_scale ~ N(0, 0.03) clipped +-0.08, tau = 0.2 s.

Also compares with the firmware's own flow measurement noise (flowdeck_v1v2.c flowStdFixed = 2.0 counts,
mm_flow.c FLOW_RESOLUTION 0.1, Npix 35, thetapix 0.71674, 100 Hz) treated as white velocity noise.
"""
import numpy as np


def ou_int_std(s, tau, T):
    """Std of the integral over [0, T] of a stationary OU process (stationary std s, time constant tau)."""
    return np.sqrt(2 * s**2 * tau**2 * (T / tau - 1 + np.exp(-T / tau)))


def fw_white_std(h, T, std_counts=2.0, dt=0.01):
    """Position random walk if the firmware's assumed flow noise were real and white (velocity-equivalent)."""
    sv = std_counts * 0.1 * 0.71674 * h / (35.0 * dt)  # m/s per 10 ms sample
    return np.sqrt(sv**2 * dt * T), sv


tau = 0.2
print("OU-only per-axis position drift std [cm] (sigma0 = 0.03 nominal; [0.015 .. 0.06] DR range)")
print(f"{'h':>4} {'T':>4} {'nominal':>8} {'lo':>6} {'hi':>6} {'xy-norm rms(nom)':>17} {'fw-R white':>11}")
for h in (0.5, 1.0, 2.0):
    for T in (4, 8, 12):
        k = max(1.0, h / 0.5)
        nom, lo, hi = (100 * ou_int_std(s0 * k, tau, T) for s0 in (0.03, 0.015, 0.06))
        fw, sv = fw_white_std(h, T)
        print(f"{h:4.1f} {T:4d} {nom:8.2f} {lo:6.2f} {hi:6.2f} {nom*np.sqrt(2):17.2f} {100*fw:11.2f}")
print("firmware R velocity-equivalent per 100 Hz sample: %.3f m/s per m of height" % fw_white_std(1.0, 1.0)[1])

print("\nScale term: error = s * distance flown, s ~ N(0, 0.03) clipped +-0.08")
for D in (1.0, 2.0):
    print(f"  D = {D:.0f} m: 1-sigma {100*0.03*D:.1f} cm, clip max {100*0.08*D:.1f} cm "
          f"(a uniform +-3% would give 1-sigma {100*0.03/np.sqrt(3)*D:.1f} cm, max {3*D:.0f} cm)")

print("\nWhich dominates? ratio scale(1 sigma)/OU(nominal) for a D-metre traverse in T seconds")
for h in (0.5, 1.0, 2.0):
    row = []
    for D, T in ((1.0, 4), (2.0, 8), (2.0, 12)):
        row.append(f"D={D:.0f}m,T={T}s: {0.03*D/ou_int_std(0.03*max(1,h/0.5), tau, T):4.2f}")
    print(f"  h={h:.1f}: " + "  ".join(row))

# long-horizon comparison with Friess/Niculescu et al. 2023 (pose RMSE 20-45 cm, h = 0.6 m, minutes of flight)
h, s = 0.6, 0.03 * 0.6 / 0.5
D = 2 * s**2 * tau  # diffusion (m^2/s) per axis for T >> tau
for T in (60, 150, 300):
    rms_xy = np.sqrt(2 * D * T / 2)  # time-averaged RMS of a 2-axis random walk over [0, T]
    print(f"h=0.6 m, T={T:3d} s: OU time-averaged xy RMS = {100*rms_xy:.0f} cm")

# yaw drift cross-track error: sim N(0, 1 deg/min) vs McGuire 2019 ~6 deg/min
for rate, lab in ((1.0, "sim 1-sigma"), (6.0, "McGuire 0.1 deg/s")):
    psi = np.radians(rate / 60 * 12)
    print(f"yaw drift {lab}: heading err after 12 s = {np.degrees(psi):.2f} deg -> "
          f"{100*2.0*psi/2:.1f} cm mean cross-track on a 2 m/12 s traverse")
