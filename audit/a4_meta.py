import json, numpy as np, glob, os
for f in sorted(glob.glob("/Users/ezo/cfsim/compare/out/matched/*/m_roll_pulse.npz") + glob.glob("/Users/ezo/cfsim/compare/out/matched/*/sp_roll_p10.npz")):
    d = np.load(f, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    p = meta.get("params", {})
    keys = {k: p.get(k) for k in ("mass", "J_diag", "Ixx", "Iyy", "Izz", "arm", "arm_xy", "arm_L", "prop_xy", "kappa", "KM_over_KF", "km_over_kf", "tau_up", "tau_down", "motor_tau", "drag_x", "DRAG_COEFF", "rotor_J", "prop_inertia", "g")}
    keys = {k: v for k, v in keys.items() if v is not None}
    print(f.split("/out/")[1], "| override:", meta.get("override"), "\n   params:", json.dumps(keys)[:400], "| g:", meta.get("g"))
