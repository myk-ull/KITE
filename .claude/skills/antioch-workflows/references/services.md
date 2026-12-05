# Services

Tasks that serve rather than return: a warm simulator later steps call, a
ROS 2 node, a policy server, a viewer. Choose by who calls it:

| Shape | Use it when | Lives until |
|---|---|---|
| Daemon, `daemon=True` | Later steps of the workflow call it | The body that started it ends |
| Group, `antioch.Group` | Pods must start together and reach each other by name ([tasks](tasks.md#groups)) | Its ending tasks end |
| Session, `antioch.Session` | A person or agent works in it ([sessions](sessions.md)) | Nothing uses it for its idle timeout |
| Sidecar, `sidecars={...}` | A helper shares one task's localhost and `/dev/shm` | Its task ends |
| HTTP task, `antioch.HTTP(...)` | One request, with no pod | The answer arrives |

## Ports and probes

`ports={"call": 8765}` names what a container listens on (lowercase names up
to 15 characters). `ready=` says when it serves:
`antioch.Probe.with_http("/ready", 8765)`, `with_tcp(8765)` or
`with_exec([...])`. Pick a probe that proves the service works, not only that
it started: Kit accepts TCP before it has booted. `health=True` keeps probing
and fails the task after three misses; it then reads `was stopped by
SIGTERM, which its health probe sends once it fails`.

## Daemons

```python
import scene  # beside this file: load_cubes and read_cube_heights run inside Kit

import antioch


@antioch.function(
    image=antioch.Image.isaac_sim().add_local_python_source("scene"),
    resources=antioch.Resources(gpu="rtx-pro-6000"),
    ports={"call": 8765},
    ready=antioch.Probe.with_http("/ready", 8765),
    daemon=True,
)
def warm_isaac_sim() -> None:
    from isaacsim import SimulationApp

    from antioch.workflows.kit_call import KitServer

    app = SimulationApp({"headless": True})
    KitServer(app).serve(8765)


@antioch.workflow
def measure(cubes: int = 5) -> list[float]:
    sim = warm_isaac_sim()  # starts the daemon, returns a handle
    sim.call(scene.load_cubes, cubes)  # runs inside Kit's process
    return sim.call(scene.read_cube_heights)
```

A daemon call returns a handle: `handle.url` is `http://<address>:<port>` at
its first port, for a later task to take as a `str`, and `depends=handle`
waits until its probe passes. `handle.call(fn, *args)` runs a module-level
function inside the daemon, one call after another; ship that function's
module with `add_local_python_source`. A daemon is annotated `-> None`, has
no `timeout`, and is stopped when the body that started it ends, so a
workflow can't return its address. A task that uses it fails if it ends.

`KitClient(url).call(fn, *args)` from `antioch.workflows.kit_call` calls the
same `KitServer` from a sidecar, or from your computer through
`port_forward` ([sessions](sessions.md#a-gpu-dev-box)).

## Sidecars

```python
web = antioch.Container(
    command=["python", "-m", "http.server", "8099", "--directory", "/dev/shm"],
    resources=antioch.Resources(cpu=0.1, memory="128Mi"),
    ready=antioch.Probe.with_tcp(8099),
)


@antioch.function(sidecars={"web": web})
def fetch(text: str) -> str: ...
```

A sidecar shares its task's localhost, `/dev/shm` and project folder, asks
for its own `resources` (a GPU among them) and takes no inputs or outputs.
The task's code waits for its probe, and a sidecar that exits with an error
fails its task. Its logs and ports are `RUN/TASK/SIDECAR`.

## HTTP tasks

`page = antioch.HTTP(method="GET")` declares a request the cluster sends with
no pod; `page(web.url)` returns the body as a `str` and succeeds on a 2xx.

## Streams

A stream is a live view the console plays beside the task: an Isaac Sim or
Isaac Lab scene, a Viser scene, a scenario's Rerun telemetry. A task with a
GPU on an Isaac image serves an Isaac stream, and a function task streams the Rerun telemetry
of the scenarios it runs, with no code. Declare a viewer of your own with
`streams=`:

```python
viewer = antioch.Container(
    image=viewer_image(),
    command=["python", "scene.py", "8080"],
    resources=antioch.Resources(gpu="rtx-pro-6000"),
    streams=[antioch.Stream(protocol="viser", port=8080)],
)
```

A task serves one stream per protocol, and one you declare replaces the
engine's of the same protocol. WebRTC, which the Isaac stream speaks, also
names its media port,
`antioch.Stream(protocol="kit-webrtc", port=49100, media=47998)`. Watch a
stream in the console, or forward it here:
`antioch workflow port-forward RUN/TASK viser`, or `--rerun` to open your own
Rerun viewer, which reaches Rerun's port 9876 on a task that declares no
`rerun` stream. A forward ends when its run ends. A forward of `kit-webrtc`
carries its signaling alone, so watch an Isaac stream in the console.
