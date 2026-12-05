"""gym-pybullet-drones (+ pycffirmware) adapter: command npz -> trajectory npz (common format, refs/refcommon.py).

Run with refs/gpd/.venv/bin/python.

Physics: gym_pybullet_drones CtrlAviary, DroneModel.CF2X (assets/cf2x.urdf), --physics pyb|dyn|pyb_gnd|pyb_drag|
pyb_dw|pyb_gnd_drag_dw, stepped at --pyb-freq (default 1000 Hz, one env.step per physics step).
gpd has NO motor dynamics: the RPM you command is applied instantly. thrust_i = KF*rpm_i^2, yaw torque = KM*rpm_i^2.

Motor level  : per-motor thrust [N] -> rpm = sqrt(T/KF) (KF from the URDF); CtrlAviary clips rpm to [0, MAX_RPM].

Setpoint level (real firmware controller code via pycffirmware, firmware fork of bitcraze ~2021-01 + utiasDSL
wrapper). Emulates the stabilizer loop at 1 kHz (RATE_MAIN_LOOP) with ground-truth state:
  sensors : gyro = true body rates [deg/s] through the firmware lpf2p (80 Hz cutoff @ 1 kHz, as the IMU driver);
            acc = specific force in body frame [g] (finite-diff of velocity) through lpf2p 30 Hz
  state   : attitude roll, -pitch (legacy), yaw [deg]; quaternion; position; velocity (ground truth, no estimator)
  setpoint: command files hold cflib CALLER values (send_setpoint(roll, pitch, yawrate, thrust)); cflib packs
            -pitch, so sp.attitude.pitch = -pitch (legacy frame) => +pitch = nose down / forward.
            crtp_commander_rpyt.c legacy decode RE-IMPLEMENTED IN PYTHON (pycffirmware has no RPYT decoder) with the
            constants of --firmware (2026.08 default: thrust < 1000 -> 0, capped 60000; master: < 7000 -> 0, no
            cap; --rpyt-min-thrust overrides MIN_THRUST); roll/pitch absolute angle mode;
            yaw rate mode with attitudeRate.yaw = -yawrate (legacy inversion) => +yawrate = clockwise); thrust lock assumed released and
            attitudeDesired.yaw pre-aligned to the initial yaw by a zero-thrust tick (as the real "unlock" packet does)
  control : firm.controllerPid(control, setpoint, sensors, state, tick)  (attitude PID 500 Hz, rate PID 500 Hz)
  mixer/motors (--fw-chain):
    current  (default): current-firmware legacy power distribution (int16 r/2, p/2), battery compensation via the
             CF2.1+ VMOTOR2THRUST cubic with THRUST_MAX/THRUST_MIN of --firmware, at --vbat, highest-motor
             capping; the motor then produces thrust = cubic(vbat*PWM/65535)  [so thrust ~= u16/65535*0.12 N per
             motor until saturation] -> rpm = sqrt(T/KF) into gpd.  This chain is a PYTHON RE-IMPLEMENTATION by
             this project (pycffirmware exposes no powerDistribution / motorsCompensateBatteryVoltage); only
             controllerPid and lpf2p below are real firmware C code.
    cfaviary : the removed gym_pybullet_drones CFAviary chain (2021 mixer clamp [0,65535], old quadratic battery
             compensation with SUPPLY_VOLTAGE=3.0 V, PWM clipped to [20000,65535], rpm = 0.2685*PWM + 4070.3).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import refcommon as rc  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commands")
    ap.add_argument("--out")
    ap.add_argument("--physics", default="pyb",
                    choices=["pyb", "dyn", "pyb_gnd", "pyb_drag", "pyb_dw", "pyb_gnd_drag_dw"])
    ap.add_argument("--pyb-freq", type=int, default=1000, help="physics rate [Hz]; multiple of 1000 for setpoint level")
    ap.add_argument("--damping", choices=["native", "zero"], default="zero",
                    help="pybullet applies a default multibody linear/angular damping of 0.04 that gpd never removes "
                         "('native': ~7%%/s decay of velocity AND body rates, unphysical). Default 'zero' removes it "
                         "(only matters for PYB* modes; DYN never had it)")
    ap.add_argument("--fw-chain", choices=["current", "cfaviary"], default="current")
    ap.add_argument("--rpyt-min-thrust", choices=["compensated", "legacy"], default=None,
                    help="override the --firmware MIN_THRUST: 'compensated' = THRUST_MIN/THRUST_MAX*65535 = 7000 "
                         "(master), 'legacy' = 1000 (releases <= 2026.08)")
    rc.add_firmware_arg(ap)
    ap.add_argument("--pid-dterm", choices=["error", "measurement"], default="error",
                    help="'error' = pycffirmware as-is (2021 fork: PID derivative on ERROR); 'measurement' = patched "
                         "copy refs/gpd/pycffirmware_dmeas (derivative on MEASUREMENT with +-180 wrap, as current "
                         "firmware pid.c) to attribute differences to this firmware change")
    ap.add_argument("--vbat", type=float, default=3.8, help="battery voltage for battery compensation [V]")
    ap.add_argument("--log-substeps", action="store_true")
    ap.add_argument("--override", help="JSON (or .json path) overriding physical params, keys: "
                    + ", ".join(rc.OVERRIDE_KEYS) + " (arm_xy: DYN only; motor_tau: unsupported, gpd has no motor lag)")
    ap.add_argument("--print-params", action="store_true")
    args = ap.parse_args()
    ov = rc.parse_override(args.override)

    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    import pybullet as p
    from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
    from gym_pybullet_drones.utils.enums import DroneModel, Physics

    physics = Physics(args.physics)

    def make_env(init_pos, init_rpy):
        return CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1,
                          initial_xyzs=np.asarray(init_pos, float).reshape(1, 3),
                          initial_rpys=np.asarray(init_rpy, float).reshape(1, 3),
                          physics=physics, pyb_freq=args.pyb_freq, ctrl_freq=args.pyb_freq,
                          gui=False, record=False, obstacles=False, user_debug_gui=False)

    def apply_override(env):
        applied = {}
        did_, cid_ = env.DRONE_IDS[0], env.CLIENT
        if "g" in ov:
            env.G = float(ov["g"]); p.setGravity(0, 0, -env.G, physicsClientId=cid_); applied["g"] = env.G
        if "mass" in ov:
            env.M = float(ov["mass"]); p.changeDynamics(did_, -1, mass=env.M, physicsClientId=cid_)
            applied["mass"] = env.M
        if "J_diag" in ov:
            env.J = np.diag(np.asarray(ov["J_diag"], float)); env.J_INV = np.linalg.inv(env.J)
            p.changeDynamics(did_, -1, localInertiaDiagonal=list(np.diag(env.J)), physicsClientId=cid_)
            applied["J_diag"] = list(np.diag(env.J))
        env.GRAVITY = env.G * env.M  # used by DYN
        if "km_over_kf" in ov:
            env.KM = float(ov["km_over_kf"]) * env.KF; applied["km_over_kf"] = ov["km_over_kf"]
        if "arm_xy" in ov:
            if physics == Physics.DYN:
                env.L = float(ov["arm_xy"]) * math.sqrt(2); applied["arm_xy"] = ov["arm_xy"]
            else:
                applied["_ignored_arm_xy"] = "PYB* modes apply rotor forces at the URDF prop-link positions (0.028 m)"
        if "motor_tau" in ov:
            applied["_ignored_motor_tau"] = "gym-pybullet-drones has no motor dynamics"
        for k in ("drag_lin", "prop_inertia"):
            if k in ov:
                if np.any(np.asarray(ov[k], float) != 0):
                    applied["_ignored_" + k] = "not modelled in gpd (use --physics pyb_drag for gpd's own drag)"
                else:
                    applied[k] = ov[k]
        return applied

    if args.print_params:
        env = make_env([0, 0, 1], [0, 0, 0])
        apply_override(env)
        print(json.dumps(param_dict(env)))
        env.close()
        return
    if not args.commands or not args.out:
        ap.error("--commands and --out are required")

    cf = rc.load_commands(args.commands)
    level, dt_cmd, cmds = cf["level"], cf["dt_cmd"], cf["commands"]
    nsub = rc.steps_per_cmd(dt_cmd, args.pyb_freq)

    t_wall = time.time()
    env = make_env(cf["init_pos"], cf["init_rpy"])
    env.reset()
    cid, did = env.CLIENT, env.DRONE_IDS[0]
    if args.damping == "zero":
        p.changeDynamics(did, -1, linearDamping=0.0, angularDamping=0.0, physicsClientId=cid)
    applied_ov = apply_override(env)
    # exact initial state (gpd native: world z-up, quat xyzw, base velocity/ang. velocity in WORLD frame)
    q0 = rc.rpy_to_quat(cf["init_rpy"])
    R0 = rc.quat_to_rotmat(q0)
    p.resetBasePositionAndOrientation(did, cf["init_pos"].tolist(), rc.wxyz_to_xyzw(q0).tolist(), physicsClientId=cid)
    p.resetBaseVelocity(did, cf["init_vel"].tolist(), (R0 @ cf["init_omega"]).tolist(), physicsClientId=cid)
    env._updateAndStoreKinematicInformation()
    if physics == Physics.DYN:
        env.rpy_rates[0] = cf["init_omega"]  # gpd DYN integrates body rates stored here

    KF, KM, MAX_RPM = env.KF, env.KM, env.MAX_RPM

    def read_state():
        pos = np.array(env.pos[0]); vel = np.array(env.vel[0])
        quat = rc.xyzw_to_wxyz(np.array(env.quat[0]))
        R = rc.quat_to_rotmat(quat)
        if physics == Physics.DYN:
            omega = np.array(env.rpy_rates[0])  # body rates (DYN state)
        else:
            omega = R.T @ np.array(env.ang_v[0])  # pybullet base angular velocity is world-frame
        return pos, vel, quat, omega, R

    def thrust2rpm(t):
        return np.sqrt(np.clip(np.asarray(t, float), 0, None) / KF)

    rec = rc.Recorder()
    meta_extra = {}

    def physics_step(rpm):
        env.step(np.asarray(rpm, float).reshape(1, 4))

    if level == "motor":
        T = len(cmds)
        tick = 0
        for k in range(T):
            rpm = thrust2rpm(cmds[k])
            applied = KF * np.clip(rpm, 0, MAX_RPM) ** 2
            for j in range(nsub):
                if args.log_substeps or j == 0:
                    pos, vel, quat, omega, _ = read_state()
                    rec.add(tick / args.pyb_freq, pos, vel, quat, omega, applied, cmds[k], rpm=rpm)
                physics_step(rpm)
                tick += 1
        pos, vel, quat, omega, _ = read_state()
        rec.add(tick / args.pyb_freq, pos, vel, quat, omega, applied, cmds[-1], rpm=rpm)
    else:
        fw = Firmware(args, KF, read_state, env.G)
        meta_extra = fw.meta()
        fw_freq = 1000
        if args.pyb_freq % fw_freq:
            raise SystemExit("--pyb-freq must be a multiple of 1000 Hz for the firmware loop")
        pyb_per_fw = args.pyb_freq // fw_freq
        fw_per_cmd = rc.steps_per_cmd(dt_cmd, fw_freq)
        T = len(cmds)
        # pre-flight: one zero-thrust packet (releases thrust lock, aligns yaw setpoint with current yaw)
        fw.tick_controller(np.array([0.0, 0.0, 0.0, 0.0]), advance=False)
        tick = 0
        rpm = np.zeros(4)
        for k in range(T):
            for j in range(fw_per_cmd):
                rpm, thrust_n, pwm = fw.tick_controller(cmds[k])
                for m in range(pyb_per_fw):
                    if args.log_substeps or (j == 0 and m == 0):
                        pos, vel, quat, omega, _ = read_state()
                        rec.add(tick / args.pyb_freq, pos, vel, quat, omega, KF * np.clip(rpm, 0, MAX_RPM) ** 2,
                                thrust_n, rpm=rpm, pwm=pwm, cmd=cmds[k],
                                ctrl=[fw.control.roll, fw.control.pitch, fw.control.yaw, fw.control.thrust])
                    physics_step(rpm)
                    tick += 1
        pos, vel, quat, omega, _ = read_state()
        rec.add(tick / args.pyb_freq, pos, vel, quat, omega, KF * np.clip(rpm, 0, MAX_RPM) ** 2, thrust_n,
                rpm=rpm, pwm=pwm, cmd=cmds[-1],
                ctrl=[fw.control.roll, fw.control.pitch, fw.control.yaw, fw.control.thrust])

    wall = time.time() - t_wall
    meta = rc.common_meta()
    meta.update({
        "sim": "gym-pybullet-drones" + ("+pycffirmware" if level == "setpoint" else ""),
        "version": "gym-pybullet-drones 2.2.0 (learnsyslab main)",
        "commit": rc.git_commit(HERE / "src"),
        "pybullet": "3.2.7 (built from source)",
        "physics": args.physics,
        "pyb_freq_hz": args.pyb_freq,
        "damping": args.damping,
        "level": level,
        "dt_cmd": dt_cmd,
        "g": env.G,
        "params": param_dict(env),
        "override": applied_ov,
        "native_frames": "world z-up; quat xyzw (reordered); pybullet base angular velocity is WORLD frame -> "
                         "converted to body with R^T (DYN mode stores body rates directly); body FLU, prop0..3 = M1..M4",
        "conversions": {"motor": "N -> rpm = sqrt(T/KF); CtrlAviary clips rpm to [0, MAX_RPM]; no motor lag"},
        "floor": "PYB*: pybullet contact with plane.urdf (collision cylinder r=0.06 m, h=0.025 m centred on CoM); "
                 "DYN: no floor/contact",
        "wall_time_s": wall,
    })
    meta.update(meta_extra)
    env.close()
    rec.save(args.out, meta)
    print(f"gpd: wrote {args.out} ({len(rec.rows['t'])} samples, {wall:.1f} s wall)")


def param_dict(env):
    return {
        "sim": "gym-pybullet-drones", "urdf": "cf2x.urdf", "mass": env.M, "g": env.G, "arm_L": env.L,
        "prop_xy": 0.028, "J_diag": np.diag(env.J).tolist(), "KF": env.KF, "KM": env.KM, "KM_over_KF": env.KM / env.KF,
        "thrust2weight": env.THRUST2WEIGHT_RATIO, "MAX_RPM": env.MAX_RPM, "HOVER_RPM": env.HOVER_RPM,
        "max_thrust_per_motor": env.KF * env.MAX_RPM ** 2,
        "GND_EFF_COEFF": env.GND_EFF_COEFF, "PROP_RADIUS": env.PROP_RADIUS, "GND_EFF_H_CLIP": env.GND_EFF_H_CLIP,
        "DRAG_COEFF": np.asarray(env.DRAG_COEFF).tolist(),
        "DW_COEFF": [env.DW_COEFF_1, env.DW_COEFF_2, env.DW_COEFF_3],
        "collision": {"h": env.COLLISION_H, "r": env.COLLISION_R},
    }


class Firmware:
    """Crazyflie stabilizer emulation around pycffirmware.controllerPid (see module docstring)."""

    GYRO_LPF_HZ = 80.0
    ACC_LPF_HZ = 30.0
    FREQ = 1000

    def __init__(self, args, KF, read_state, g):
        if args.pid_dterm == "measurement":
            sys.path.insert(0, str(HERE / "pycffirmware_dmeas" / "wrapper"))
        import pycffirmware as firm
        self.pycffirmware_path = firm.__file__
        self.firm, self.args, self.KF, self.read_state, self.g = firm, args, KF, read_state, g
        self.gyro_lpf = [firm.lpf2pData() for _ in range(3)]
        self.acc_lpf = [firm.lpf2pData() for _ in range(3)]
        for i in range(3):
            firm.lpf2pInit(self.gyro_lpf[i], self.FREQ, self.GYRO_LPF_HZ)
            firm.lpf2pInit(self.acc_lpf[i], self.FREQ, self.ACC_LPF_HZ)
        self.control = firm.control_t()
        self.setpoint = firm.setpoint_t()
        self.sensors = firm.sensorData_t()
        self.state = firm.state_t()
        firm.controllerPidInit()
        assert firm.controllerPidTest()
        self.fwc = rc.fw_constants(args.firmware)
        self.min_thrust = {"legacy": rc.FW_RPYT_MIN_THRUST_LEGACY, "compensated": rc.FW_RPYT_MIN_THRUST_COMPENSATED,
                           None: self.fwc["min_thrust"]}[args.rpyt_min_thrust]
        self.tick = 0  # even tick -> attitude/rate PID (500 Hz) run on the first tick
        self.prev_vel = None

    def meta(self):
        return {"firmware": {
            "pycffirmware_commit": rc.git_commit(HERE / "pycffirmware"),
            "firmware_base": "bitcraze/crazyflie-firmware master ~2021-01 (last upstream merge b448553, 2021-01-13)",
            "controller": "controllerPid (attitude+rate PID, gains identical to firmware 2026.08 CF2 defaults)",
            "loop": "1 kHz stabilizer tick, attitude/rate PID at 500 Hz (RATE_DO_EXECUTE)",
            "sensors": "ground-truth body rates -> lpf2p 80 Hz; specific force -> lpf2p 30 Hz; no estimator",
            "pid_dterm": self.args.pid_dterm, "pycffirmware_module": self.pycffirmware_path,
            "fw_chain": self.args.fw_chain, "vbat": self.args.vbat, "rpyt_min_thrust": self.min_thrust,
            "firmware_version_constants": self.fwc,
            "real_firmware_code": "controllerPid, lpf2pApply (pycffirmware C)",
            "python_reimplementation": "RPYT decode (MIN_THRUST/cap), legacy mixer, battery compensation, cap "
                                       "(written by this project, NOT independent of cfsim)",
            "setpoint_decode": "cflib caller values (roll, pitch, yawrate, u16); packet pitch = -pitch (cflib); "
                               "sp.attitude.pitch = -pitch, sp.attitudeRate.yaw = -yawrate (firmware legacy)",
            "differences_vs_current_firmware": [
                "no yawMaxDelta clamp / setpointModeChanged reinit (added after 2021)",
                "no supervisor (tumble/lock), no Kalman estimator, no sensor noise/bias",
                "mixer/battery-compensation emulated in Python (fw_chain)"],
        }}

    def _sensors_state(self):
        firm = self.firm
        pos, vel, quat, omega, R = self.read_state()
        if self.prev_vel is None:
            self.prev_vel = vel.copy()
        acc_w = (vel - self.prev_vel) * self.FREQ
        self.prev_vel = vel.copy()
        spec_force_b = R.T @ (acc_w + np.array([0, 0, self.g])) / 9.81  # [g], accelerometer reading
        gyro = np.degrees(omega)
        for i, ax in enumerate("xyz"):
            setattr(self.sensors.gyro, ax, firm.lpf2pApply(self.gyro_lpf[i], float(gyro[i])))
            setattr(self.sensors.acc, ax, firm.lpf2pApply(self.acc_lpf[i], float(spec_force_b[i])))
        rpy = np.degrees(rc.quat_to_rpy(quat))
        st = self.state
        st.attitude.roll, st.attitude.pitch, st.attitude.yaw = float(rpy[0]), float(-rpy[1]), float(rpy[2])
        st.attitudeQuaternion.w, st.attitudeQuaternion.x = float(quat[0]), float(quat[1])
        st.attitudeQuaternion.y, st.attitudeQuaternion.z = float(quat[2]), float(quat[3])
        st.position.x, st.position.y, st.position.z = [float(v) for v in pos]
        st.velocity.x, st.velocity.y, st.velocity.z = [float(v) for v in vel]
        acc_no_g = acc_w / 9.81
        st.acc.x, st.acc.y, st.acc.z = [float(v) for v in acc_no_g]

    def _setpoint(self, cmd):
        """crtpCommanderRpytDecodeSetpoint, default (angle) modes, no alt/pos-hold."""
        firm, sp = self.firm, self.setpoint
        roll, pitch, yawrate, thrust = [float(v) for v in cmd]
        sp.thrust = rc.rpyt_thrust(thrust, self.fwc["version"], self.min_thrust)
        sp.mode.z = firm.modeDisable
        sp.mode.x = firm.modeDisable
        sp.mode.y = firm.modeDisable
        sp.mode.roll = firm.modeAbs
        sp.mode.pitch = firm.modeAbs
        sp.attitudeRate.roll = 0.0
        sp.attitudeRate.pitch = 0.0
        sp.attitude.roll = roll
        # cflib send_setpoint packs -pitch; firmware: setpoint->attitude.pitch = values->pitch (legacy frame,
        # nose-up positive, compared with state.attitude.pitch = -theta) => cflib +pitch = nose DOWN (theta>0)
        sp.attitude.pitch = -pitch
        sp.velocity.x = 0.0
        sp.velocity.y = 0.0
        sp.attitudeRate.yaw = -yawrate  # legacy rate input is inverted
        sp.mode.yaw = firm.modeVelocity
        sp.mode.quat = firm.modeDisable

    def tick_controller(self, cmd, advance=True):
        firm = self.firm
        self._sensors_state()
        self._setpoint(cmd)
        firm.controllerPid(self.control, self.setpoint, self.sensors, self.state, self.tick)
        if advance:
            self.tick += 1
        return self._power_distribution()

    # ---------------------------------------------------------------------------------------
    def _power_distribution(self):
        c = self.control
        thrust, roll, pitch, yaw = float(c.thrust), int(c.roll), int(c.pitch), int(c.yaw)
        if self.args.fw_chain == "current":
            r = int(roll / 2.0)  # int16_t r = control->roll / 2.0f  (truncation toward zero)
            pp = int(pitch / 2.0)
            unc = [thrust - r + pp + yaw, thrust - r - pp - yaw, thrust + r - pp + yaw, thrust + r + pp - yaw]
            unc = [int(u) for u in unc]  # float -> int32 assignment
            vbat = self.args.vbat
            comp = []
            for u in unc:  # motorsCompensateBatteryVoltage
                tn = u / 65535.0 * self.fwc["thrust_max_n"]
                if vbat < 2.0:
                    comp.append(0)
                elif tn < self.fwc["thrust_min_n"]:
                    comp.append(0)
                else:
                    comp.append(int(65535 * rc.thrust_to_vmotor(tn) / vbat))
            highest = max(comp)
            red = highest - 65535 if highest > 65535 else 0
            pwm = np.array([min(max(cv - red, 0), 65535) for cv in comp], dtype=float)  # capMinThrust(idle=0)
            vmot = vbat * pwm / 65535.0
            thrust_n = np.where(pwm > 0, np.clip(rc.vmotor_to_thrust(vmot), 0, None), 0.0)
            rpm = np.sqrt(thrust_n / self.KF)
        else:  # cfaviary
            r, pp = roll / 2.0, pitch / 2.0

            def lim(v):
                return min(max(v, 0.0), 65535.0)

            def bat(th):  # 2021 motorsCompensateBatteryVoltage with SUPPLY_VOLTAGE=3
                th = th / 65536 * 60
                volts = -0.0006239 * th ** 2 + 0.088 * th
                return min(1.0, volts / 3.0) * 65535
            pwm = np.array([bat(lim(thrust - r + pp + yaw)), bat(lim(thrust - r - pp - yaw)),
                            bat(lim(thrust + r - pp + yaw)), bat(lim(thrust + r + pp - yaw))])
            rpm = 0.2685 * np.clip(pwm, 20000, 65535) + 4070.3
            thrust_n = self.KF * rpm ** 2
        return rpm, thrust_n, pwm


if __name__ == "__main__":
    main()
