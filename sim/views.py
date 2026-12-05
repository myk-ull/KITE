"""Raw, age-zero per-side views for a policy observation builder."""

import torch

from contracts.api import room_to_game, track


def raw_views(cfg, timeout_tick, state, fw, quad, slots, terrain):
    fw_track = track(fw.pos, fw.vel, ~fw.nonfinite)
    quad_track = track(
        quad.truth_pos, quad.truth_vel, torch.isfinite(quad.truth_pos).all(-1) & torch.isfinite(quad.truth_vel).all(-1)
    )
    quad_est_track = track(
        quad.est_pos, quad.est_vel, torch.isfinite(quad.est_pos).all(-1) & torch.isfinite(quad.est_vel).all(-1)
    )
    room = cfg.world.room
    shared = {
        "marker": state.marker,
        "time_left_s": (timeout_tick - state.tick).clamp_min(0) * cfg.clock.dt,
        "quad_half_width_m": room_to_game(room.half_width_m),
        "quad_band_m": (room_to_game(room.min_z_m), room_to_game(room.max_z_m)),
        "no_go_radius_m": cfg.rules.start_nogo_m,
    }
    views = {
        "fixedwing": dict(
            shared,
            self=fw_track,
            other=quad_track,
            last_goal=state.fw_goal,
            quat=fw.quat,
            airspeed=fw.speed,
            alpha=fw.alpha,
            beta=fw.beta,
            rates=fw.rates,
            agl=fw.agl,
            battery_used=fw.battery_used,
            design=slots.design.clone(),
        ),
        "quad": dict(shared, self=quad_est_track, other=fw_track, last_goal=state.quad_guarded),
    }
    if hasattr(terrain, "normal"):
        views["fixedwing"]["terrain_normal"] = terrain.normal(fw.pos[:, :2])
    return views
