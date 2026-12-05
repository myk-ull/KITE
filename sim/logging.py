"""Optional device ring buffers and background Parquet export."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from contracts.api import game_to_room, game_velocity_to_room, log_schema
from contracts.api import messages as msg
from fixedwing.api import GATE_NAMES

TRACK_FIELDS = (
    ("fixedwing", "truth"),
    ("quad", "truth"),
    ("quad", "estimate"),
    ("marker", "truth"),
    ("fixedwing", "goal_raw"),
    ("quad", "goal_raw"),
    ("quad", "goal_guarded"),
)
TRACK_WIDTH = len(TRACK_FIELDS) * msg.GOAL_SIZE
QUAT_SIZE = 4
FW_METRICS = ("airspeed", "alpha", "beta", "n", "battery_used")
EXTRA_WIDTH = QUAT_SIZE + len(FW_METRICS) + 7  # Six deck surfaces and throttle, §6.7.
EVENT_FIELDS = ("airspeed", "alpha", "beta", "n", "agl", "battery_used", "model_exit_axes", "off_map")


class _Ring:
    def __init__(self, n, capacity, width, dtype, device):
        self.data = torch.zeros((n, capacity, width), dtype=dtype, device=device)
        self.tags = torch.full((n, capacity, 2), -1, dtype=torch.int64, device=device)
        self.cursor = torch.zeros(n, dtype=torch.int64, device=device)
        self.lanes = torch.arange(n, device=device)
        self.capacity = capacity

    def write(self, active, episode, tick, value):
        index = self.cursor % self.capacity
        tag = torch.stack((episode, tick), -1)
        self.data[self.lanes, index] = torch.where(active[:, None], value, self.data[self.lanes, index])
        self.tags[self.lanes, index] = torch.where(active[:, None], tag, self.tags[self.lanes, index])
        self.cursor = self.cursor + active

    def read(self, lane, end, count, episode):
        index = torch.arange(end - count, end, device=self.cursor.device) % self.capacity
        tags = self.tags[lane, index].cpu()
        rows = self.data[lane, index].cpu()
        if len(tags) and (not (tags[:, 0] == episode).all() or (tags[:, 1] < 0).any()):
            raise RuntimeError("episode log ring was overrun before export")
        return tags[:, 1], rows


class DeviceLog:
    def __init__(self, env, mask, output):
        self.env = env
        self.indices = torch.nonzero(mask).flatten()
        self.run_dir = Path(output) if output is not None else Path("runs") / uuid.uuid4().hex
        self.run_id = self.run_dir.name
        self.root = self.run_dir / "episodes"
        self.stride = env.cfg.clock.hz // env.cfg.logging.hz
        self.dt = env.cfg.clock.dt
        # Spec §12: room for one whole episode of each stream. A second window
        # lets the async writer stage a terminal episode while its lane restarts.
        samples = (env.timeout_tick + self.stride - 1) // self.stride + 1
        self.samples = _Ring(len(self.indices), 2 * samples, TRACK_WIDTH + EXTRA_WIDTH, torch.float32, env.device)
        self.events = _Ring(len(self.indices), 2 * env.timeout_tick, len(msg.EVENT_NAMES), torch.bool, env.device)
        self.event_values = _Ring(
            len(self.indices), 2 * env.timeout_tick, len(EVENT_FIELDS) + 2, torch.float32, env.device
        )
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-log")
        self.jobs = []
        self.provenance = env.manifest()

    def record(self, env, mask, fw_input):
        i, s, fw, q = self.indices, env.state, env.fw.state, env._quad_out
        values = torch.cat(
            (
                fw.pos[i],
                fw.vel[i],
                q.truth_pos[i],
                q.truth_vel[i],
                q.est_pos[i],
                q.est_vel[i],
                s.marker[i],
                torch.zeros_like(s.marker[i]),
                fw_input[i],
                s.quad_raw[i],
                s.quad_guarded[i],
                fw.quat[i],
                fw.speed[i, None],
                fw.alpha[i, None],
                fw.beta[i, None],
                fw.load[i, None],
                fw.battery_used[i, None],
                fw.controls[i],
            ),
            -1,
        )
        self.samples.write(mask[i], s.episode[i], s.tick[i], values)

    def record_events(self, env, mask, events):
        i, s, fw = self.indices, env.state, env.fw.state
        self.events.write(mask[i], s.episode[i], s.tick[i], events[i])
        values = torch.cat(
            (
                fw.speed[i, None],
                fw.alpha[i, None],
                fw.beta[i, None],
                fw.load[i, None],
                fw.agl[i, None],
                fw.battery_used[i, None],
                fw.exit_axes[i].to(torch.float32),
                fw.off_map[i, None].to(torch.float32),
            ),
            -1,
        )
        self.event_values.write(mask[i], s.episode[i], s.tick[i], values)

    def finish(self, env, ended, info):
        if not len(self.indices):
            return
        i = self.indices
        ended = ended[i]
        if env.device.type == "cpu" and not ended.any():
            return
        marker = None
        if env.device.type == "cuda":
            marker = torch.cuda.Event()
        rows = {
            "ids": info["episode_id"][i],
            "pool": info["design"]["pool_row"][i],
            "raw": env.slots.raw[i],
            "flags": env.state.design_flags[i],
            "tick": info["tick"][i],
            "outcome": info["outcome"][i],
            "outcome_est": info["outcome_est"][i],
            "reason": info["reason"][i],
            "winner": info["winner"][i],
            "samples": self.samples.cursor,
            "events": self.events.cursor,
            "stats": {key: value[i] for key, value in info["episode_stats"].items()},
        }
        if marker is not None:
            marker.record(torch.cuda.current_stream(env.device))
        self.jobs.append(self.writer.submit(self._export, ended, rows, marker))
        self.poll()

    def poll(self):
        while self.jobs and self.jobs[0].done():
            self.jobs.pop(0).result()

    def close(self):
        self.writer.shutdown(wait=True)
        self.poll()

    def _export(self, ended, rows, marker):
        if marker is not None:
            marker.synchronize()
        for lane in ended.cpu().nonzero().flatten().tolist():
            episode_id = rows["ids"][lane].cpu().tolist()
            tick = int(rows["tick"][lane])
            pool_row = int(rows["pool"][lane])
            episode = episode_id[1]
            stats = {key: value[lane].item() for key, value in rows["stats"].items()}
            provenance = self.provenance
            header = {
                "sim_version": provenance["sim_version"],
                "contract_version": provenance["contract_version"],
                "manifest_hash": provenance["manifest_hash"],
                "seed": self.env.seed,
                "episode_id": episode_id,
                "design": rows["raw"][lane].cpu().tolist(),
                "design_hash": self.env.pool.hashes[pool_row],
                "gate_flags": dict.fromkeys(GATE_NAMES, True),
                "quad_version": provenance["quad_version"],
                "quad_hash": provenance["quad_sha256"],
                "pilot_version": provenance["pilot_version"],
                "pilot_hash": provenance["pilot_sha256"],
                "terrain_id": provenance["terrain_id"],
                "terrain_hash": provenance["terrain_sha256"],
                "terrain_datum_m": provenance["terrain_datum_m"],
                "config_hash": provenance["config_hash"],
                "outcome": msg.OUTCOME_NAMES[int(rows["outcome"][lane])],
                "winner": msg.WINNER_NAMES[int(rows["winner"][lane])],
                "reason": msg.REASON_NAMES[int(rows["reason"][lane])],
                "t_end": tick * self.dt,
                "min_sep": stats["min_sep"],
                "outcome_est": msg.OUTCOME_NAMES[int(rows["outcome_est"][lane])],
                "episode_stats": stats,
                "manifest": provenance,
                "rejected_gate_flags": dict(zip(GATE_NAMES, rows["flags"][lane].tolist(), strict=True)),
            }
            count = (tick + self.stride - 1) // self.stride + 1
            times, values = self.samples.read(lane, int(rows["samples"][lane]), count, episode)
            event_end = int(rows["events"][lane])
            event_times, flags = self.events.read(lane, event_end, tick, episode)
            _, details = self.event_values.read(lane, event_end, tick, episode)
            key = f"{episode_id[0]}-{episode}"
            self._write(key, header, times, values, event_times, flags, details)

    def _write(self, key, header, ticks, values, event_ticks, event_flags, event_values):
        import pyarrow as pa
        import pyarrow.parquet as pq

        streams = []
        for tick, row in zip(ticks.tolist(), values, strict=True):
            tracks = row[:TRACK_WIDTH].view(len(TRACK_FIELDS), msg.GOAL_SIZE)
            extras = row[TRACK_WIDTH:].tolist()
            for (body, kind), six in zip(TRACK_FIELDS, tracks, strict=True):
                for frame in ("game", "room"):
                    pos, vel = six[:3], six[3:]
                    if frame == "room":
                        pos, vel = game_to_room(pos), game_velocity_to_room(vel)
                    record = dict.fromkeys(log_schema.STREAM_COLUMNS)
                    record.update(
                        run_id=self.run_id,
                        source="sim",
                        episode=key,
                        t=tick * self.dt,
                        body=body,
                        kind=kind,
                        frame=frame,
                    )
                    record.update(zip(log_schema.TRAJECTORY_COLUMNS[1:], [*pos.tolist(), *vel.tolist()], strict=True))
                    if frame == "game" and (body, kind) == ("fixedwing", "truth"):
                        record.update(
                            zip(
                                ("qw", "qx", "qy", "qz", *FW_METRICS),
                                extras[: QUAT_SIZE + len(FW_METRICS)],
                                strict=True,
                            )
                        )
                        record["controls"] = extras[QUAT_SIZE + len(FW_METRICS) :]
                    streams.append(record)
        ids = event_flags.nonzero().tolist()
        events = []
        for line, event_id in ids:
            event = msg.EVENT_NAMES[event_id]
            body = "fixedwing" if event.startswith("fw_") or event == "reached" else None
            if event.startswith("quad_") or event == "tagged":
                body = "quad"
            values = None
            if body == "fixedwing":
                numbers = event_values[line].tolist()
                values = dict(zip(EVENT_FIELDS[:6], numbers[:6], strict=True))
                values["model_exit_axes"] = [bool(value) for value in numbers[6:-1]]
                values["off_map"] = bool(numbers[-1])
            events.append({"t": event_ticks[line].item() * self.dt, "body": body, "event": event, "values": values})
        target = self.root / key
        target.mkdir(parents=True, exist_ok=True)
        tables = (("header", [header]), ("streams", streams), ("events", events))
        for name, records in tables:
            if name == "events":
                value_type = pa.struct(
                    [
                        *[(key, pa.float32()) for key in EVENT_FIELDS[:6]],
                        ("model_exit_axes", pa.list_(pa.bool_())),
                        ("off_map", pa.bool_()),
                    ]
                )
                schema = pa.schema(
                    [("t", pa.float64()), ("body", pa.string()), ("event", pa.string()), ("values", value_type)]
                )
                table = pa.Table.from_pylist(records, schema=schema)
            elif records:
                table = pa.Table.from_pylist(records)
            tmp = target / f".{name}.parquet.partial"
            pq.write_table(table, tmp)
            tmp.replace(target / f"{name}.parquet")
