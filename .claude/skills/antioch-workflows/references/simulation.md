# Simulation in tasks

What is specific to running a simulator in a task. The simulator code itself
belongs to the [Isaac Sim](../../isaac-sim-6/SKILL.md),
[Isaac Lab](../../isaac-lab-3/SKILL.md) and [ROS 2](../../ros2/SKILL.md)
skills.

## Isaac Sim and Isaac Lab

`antioch.Image.isaac_sim()` and `antioch.Image.isaac_lab()` are Antioch's
Isaac Sim 6.0.1 and Isaac Lab 3.0 engine images at your SDK's version
(`version=` picks another release Antioch ships). In a project with
`antioch-isaac-sim` or `antioch-isaac-lab`, each is NVIDIA's Isaac Sim 6.0.1
or Isaac Lab 3.0.0 image with your project's SDK installed; Lab 3.0.0 runs
on Isaac Sim 6.2.0.
Give the task a GPU, and import Isaac modules only inside the function,
after the simulator has started. Start it one of two ways:

- Add `antioch-isaac-sim` to the project
  (`uv run antioch extension add isaac-sim`, or `isaac-lab` for
  `isaac_lab()`), which the image then installs at the project's version,
  and call
  `start_isaac_sim(IsaacSimConfig(stream=True))` to start Kit and stream the
  viewport to the console, imported with
  `from antioch.extensions.isaac_sim import IsaacSimConfig, start_isaac_sim`.
- `SimulationApp({"headless": True})` from `isaacsim` starts Kit without a
  window, enough for datasets and physics.

```python
GPU = antioch.Resources(gpu="rtx-pro-6000", cpu=8, memory="32Gi")
KIT_CACHE = "/cache"


@antioch.function(image=antioch.Image.isaac_sim(), resources=GPU, volumes={KIT_CACHE: antioch.Volume("render-kit-cache")})
def render(shard: int, frames: int = 10) -> antioch.Artifact:
    from antioch.extensions.isaac_sim import start_isaac_sim

    start_isaac_sim(kit_cache=KIT_CACHE)
    import tempfile

    out = antioch.Artifact(tempfile.mkdtemp()) / f"shard-{shard}"
    with antioch.Scenario("render", params={"shard": shard}):
        ...  # build the stage and write frames into out
    return out
```

Map it over shards (`render.map(range(shards))`) for one GPU each, and
gather the folders in a CPU task ([tasks](tasks.md)). For an Isaac release
Antioch doesn't ship, run NVIDIA's image with `python=` ([images](images.md))
and start it with `SimulationApp`.

## Keep the Kit cache on a volume

A fresh node spends minutes compiling the renderer's pipelines before the
first frame. `start_isaac_sim(kit_cache=path)` keeps that work on a volume:
it loads the cache saved in `path` before Kit starts and saves the task's
cache there when the task returns. A task that fails or is stopped saves
nothing. Kit started with `SimulationApp`, or a daemon's Kit, which never
returns, calls `antioch.load_kit_cache(path)` before it starts and
`antioch.save_kit_cache(path)` once it has rendered what later runs render
again. Give each kind of workload its own cache volume, since the last save
wins. A save keeps Kit's shaders and the CUDA, OptiX and Warp caches,
about 200-300 MB that barely grow; the textures and materials Kit derives
for each scene rebuild as fast as the scene loads, so it keeps them only
with `KIT_CACHE_SCENES=1` in the task's `env`. Kit in a task on an Isaac
image keeps only the newest 4 GiB of those, and a save of them over 2 GiB
keeps only the shaders and says why: every GiB loaded adds about 1.7 s to
each start.

## Scenario runs in tasks

`antioch.Scenario` works in a function task as it does anywhere: each is a
scenario run of the workflow run, with results, checks, files and Rerun
telemetry. Stack the decorators to make a task one scenario run and map it to
sweep:

```python
@antioch.function(resources=antioch.Resources(cpu=1, memory="1Gi"))
@antioch.scenario(config=None)
def bounce(run: antioch.ScenarioRun, height: float = 2.0) -> None:
    run.add_result("rebound_m", 0.7 * height)
    run.check("rebound above 1 m", 0.7 * height > 1.0)


@antioch.workflow
def sweep(heights: list[float]) -> list[dict[str, object]]:
    return bounce.map(heights)
```

`config=None` starts no simulator. To record many scenario runs in one warm
Kit, open `with antioch.Scenario(name, params=...)` in a loop inside one task.
A failed check is recorded and the task returns the scenario's results. A
failed `assert` or `run.fail()` records the scenario run as failed and fails
the task, so the tasks that depend on it don't run and `retries=` tries it
again. A run exits 1 when any of its scenario runs failed, saying how many,
and `antioch workflow compare` diffs two runs' scenario runs. Use
[scenario design](../../scenario-design/SKILL.md) for checks and telemetry.

## ROS 2

Put a node where its traffic goes:

- **A sidecar of the simulator's task** shares its localhost; Fast DDS uses
  UDP there, since the containers run as different users.
- **Another task of a group or session** runs on its own node, CPU or GPU,
  and reaches the others by task name as ROS 2 static peers.
- **A discovery server task** in the group, with
  `ROS_DISCOVERY_SERVER=discovery:11811` on the others.

Run stock ROS 2 from `ros:jazzy-ros-base` pinned by digest, with
`env={"HOME": "/tmp"}` since ROS 2 writes its logs under `HOME`. Inside Isaac
Sim, enable `isaacsim.ros2.bridge` after the app starts.

## Other engines

Any engine runs from an image you build: Newton with `newton`, `warp-lang`
and `viser` on `python:3.12-slim` as a GPU container task, its Viser viewer
declared as a stream ([services](services.md#streams)). A GPU image needs
only the driver the node mounts; install CUDA libraries and frameworks such
as PyTorch in the image.
