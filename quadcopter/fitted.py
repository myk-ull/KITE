"""Room-frame QuadModel backed by a controller, reduced plant and Flow estimate."""

from dataclasses import dataclass, fields, replace
from hashlib import file_digest, sha256
from pathlib import Path

import torch

from .estimate import DEFAULT_ESTIMATE_PATH, EstimateModel, EstimateParams
from .mlp import TorchMLPPolicy
from .model import EpisodeRandom, QuadOut
from .plant import NONFINITE, OK, Plant, PlantParams, decode_rpyt, hover_thrust_u16

_MODELS = Path(__file__).with_name("models")


@dataclass(frozen=True)
class QuadConfig:
    mlp: str | Path = _MODELS / "mlp2.mlp.pt"
    plant: str | Path = _MODELS / "fitted_v1.plant.pt"
    estimate: str | Path = DEFAULT_ESTIMATE_PATH
    estimate_entry: str = "cfsim_prior"
    device: str | torch.device = "cpu"
    randomize_plant: bool = True


class FittedQuad:
    """One 100 Hz tick per step. Positions and velocities use room metres and m/s.

    The takeoff frame is translated to the reset position on all three axes.
    Its heading is zero, so velocities already share the room axes. The controller
    accounts for the landed ToF datum in its absolute-height features.
    """

    telemetry_source = "fitted"

    def __init__(
        self,
        config: QuadConfig,
        n: int,
        device=None,
        *,
        plant_params: PlantParams | None = None,
        estimate_overrides=None,
        perfect_voltage=None,
    ):
        self.device = torch.device(config.device if device is None else device)
        self.n = n
        self.config = config
        self.policy = TorchMLPPolicy.load(config.mlp, n, self.device)
        explicit_plant = plant_params is not None
        if plant_params is None:
            plant_params = PlantParams.load(config.plant, self.device)
        self.plant = Plant(plant_params, n, self.device)
        self.estimate = EstimateModel(
            n,
            self.device,
            EstimateParams.load(config.estimate, scale_prior=config.estimate_entry),
            perfect_voltage=perfect_voltage,
        )
        self._estimate_overrides = {
            name: torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for name, value in (estimate_overrides or {}).items()
        }
        self._randomize_plant = config.randomize_plant and not explicit_plant
        self._zero_yaw = self.plant.state.rpy[:, 2]
        self._height_offset = self._zero_yaw

        self.file_hashes = {}
        for part in ("mlp", "plant", "estimate"):
            with Path(getattr(config, part)).open("rb") as handle:
                self.file_hashes[part] = file_digest(handle, "sha256").hexdigest()
        hashes = "/".join(f"{name}={digest}" for name, digest in self.file_hashes.items())
        self.version = f"fitted-1.0+telemetry/{hashes}/entry={config.estimate_entry}"
        identity = sha256(f"{self.version}/randomize_plant={self._randomize_plant}/voltage={perfect_voltage}".encode())
        if explicit_plant:
            # Validation can bind explicit per-episode physical rows to the checkpoint.
            for field in fields(plant_params):
                value = getattr(plant_params, field.name)
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().tolist()
                if field.name != "metadata":
                    identity.update(f"{field.name}={value}".encode())
        for name, value in sorted(self._estimate_overrides.items()):
            identity.update(f"{name}={value.detach().cpu().tolist()}".encode())
        self.hash = identity.hexdigest()
        log = self.estimate.log
        self._tick_sample_age = log.new_full((n,), self.estimate.telemetry_delay_s)
        self.out = self._output(log, self.policy.last_action.clone(), log.new_zeros((n,)))

    def _output(self, telemetry, last_action, sample_age):
        state = self.plant.state
        log = self.estimate.log
        return QuadOut(
            state.pos, state.vel, log[:, :3] + self.estimate.takeoff_pos, log[:, 3:6], state.status, state.rpy,
            telemetry=telemetry, last_action=last_action, sample_age=sample_age, telemetry_source=self.telemetry_source,
        )

    @torch.no_grad()
    def reset(self, mask, start_pos, start_vel, rng: EpisodeRandom) -> QuadOut:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device).reshape(self.n)
        state = self.plant.reset(mask, start_pos, start_vel, self._zero_yaw, rng, randomize=self._randomize_plant)
        log = self.estimate.reset(
            mask,
            state.pos,
            state.rpy[:, 2],
            rng,
            truth_vel=state.vel,
            thrust=state.thrust,
            takeoff_pos=state.pos,
            overrides=self._estimate_overrides,
        )
        self._height_offset = self.estimate.takeoff_pos[:, 2] - self.estimate.episode_params["z_rest"]
        # Respect firmware 2026.08 thrust packing and decode when seeding the held command.
        hover = torch.cat((torch.zeros_like(state.rpy), hover_thrust_u16(self.plant.params)[:, None]), dim=1)
        self.policy.warm_hover(mask, log, decode_rpyt(hover)[:, 3], height_offset=self._height_offset)
        rows = mask[:, None]
        self.out = self._output(
            torch.where(rows, log, self.out.telemetry),
            torch.where(rows, self.policy.last_action, self.out.last_action),
            torch.where(mask, 0.0, self.out.sample_age),
        )
        return self.out

    def _step_plant(self, action, active):
        plant = self.plant
        if active is None:
            return plant.step(action)

        # Park paused lanes using the plant's terminal-state path. Preserve
        # lag buffers and draft state too, so a resumed lane sees no elapsed time.
        rows = active[:, None]
        status = plant.state.status
        delayed = tuple(plant._delay)
        draft_rng = plant._draft_rng
        if draft_rng is not None:
            air, counter = plant._air, draft_rng.state
        plant.state = replace(plant.state, status=torch.where(active, status, NONFINITE))
        state = plant.step(action)
        plant.state = replace(state, status=torch.where(active, state.status, status))
        for index, old in enumerate(delayed):
            plant._delay[index] = torch.where(rows, plant._delay[index], old)
        if draft_rng is not None:
            plant._air = torch.where(rows, plant._air, air)
            draft_rng.state = torch.where(active, draft_rng.state, counter)
        return plant.state

    @torch.no_grad()
    def step(self, target, active=None) -> QuadOut:
        target = torch.as_tensor(target, dtype=torch.float32, device=self.device).reshape(self.n, 6)
        local_target = torch.cat((target[:, :3] - self.estimate.takeoff_pos, target[:, 3:]), dim=1)
        running = self.plant.state.status == OK
        if active is not None:
            active = torch.as_tensor(active, dtype=torch.bool, device=self.device).reshape(self.n)
            running = running & active
        log = self.estimate.log
        action = self.policy.act(log, local_target, active=running, height_offset=self._height_offset)
        state = self._step_plant(action, active)
        self.estimate.step(state, action[:, 3], active=running)
        # The runner pairs the input log and raw policy action before commander packing.
        rows = running[:, None]
        self.out = self._output(
            torch.where(rows, log, self.out.telemetry),
            torch.where(rows, action, self.out.last_action),
            torch.where(running, self._tick_sample_age, self.out.sample_age),
        )
        return self.out
