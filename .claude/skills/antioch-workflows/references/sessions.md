# Sessions and work by hand

How to get compute that stays up while a person or an agent works in it,
how it ends on its own, and the commands that reach a running task.

## Start a session

```python
import antioch

GPU = antioch.Resources(gpu="rtx-pro-6000")  # leave out gpu= for CPU work
sim = antioch.Container(image=antioch.Image.isaac_sim(), resources=GPU)
ros = antioch.Container(
    image=antioch.Image.from_registry("docker.io/library/ros:jazzy-ros-base"), resources=antioch.Resources(cpu=1, memory="1Gi"), env={"HOME": "/tmp"}
)

box = antioch.Session(sim=sim, ros=ros, idle_timeout=30 * 60)

if __name__ == "__main__":
    box.start()  # returns once every task is running
    box.sim.exec(["nvidia-smi"])  # box.<task> is the task's handle
    box.ros.exec(["getent", "hosts", "sim"])
    box.stop()  # cancels it
```

`antioch.Session` takes functions and Containers as they are, not called,
under the names the tasks reach each other at. A function is called with no
arguments, and no task may return a value. `with antioch.Session(...) as
box:` starts it and stops it when the block ends. `start(region=, cloud=,
sync=True)` picks the region and the cloud, and keeps the tasks' files in sync
with yours while this process lives. `box.run` is its `antioch.Run` (`box.run.id`). `stop()` returns
once the cancel is asked: the run reads `cancelling` for a few seconds, then
`cancelled`. Tasks reach each other's ports by name (`http://sim:8765`) with no
`ports=`, which is for forwarding a port by name and for probes. A file that
starts a session should do it under `if __name__ == "__main__":`, since the
CLI imports the file to trace it.

From the shell, bind it to a module-level name and submit that:

```bash
antioch workflow submit box.py::box
antioch workflow exec latest/sim -- nvidia-smi
antioch workflow status latest          # each task says when it ends unless used
antioch workflow cancel latest
```

Its runs are listed with workflow runs under its `name=` (`session` unless
given), marked as a session. One that ended idle reads `succeeded`; one
stopped reads `cancelled`.

## When idle compute ends

A session ends once nothing has used any of its tasks for `idle_timeout`
seconds, 15 minutes unless given; `None` keeps it up until it is stopped or
its `timeout` passes. Use is a connected client: an open shell, `exec`, copy,
sync or `port-forward` connection, a command an `exec` started that still
runs, or a console tab playing one of its streams. Reading status or logs
doesn't count, and a task's own command never counts, since a session's
tasks are services. At the timeout every task ends together.

The same clock works elsewhere:

- `antioch.Group(..., idle_timeout=N)` gives a group one clock. Its tasks
  end together and the run goes on; a task that returns a value and is
  stopped before writing it fails, so give such a group tasks that return
  nothing.
- `idle_timeout=` on a function or Container ends a single task's wait for a
  person: a container with no command (it succeeds), a held task (it fails
  without running its code and isn't retried) or a kept-alive one (it goes
  on as `resume` would). A task's running code is never cut.

## Hold or keep a run's task

`--hold TASK` on `run` or `submit` (`hold=["TASK"]` in Python) starts the
task's container and keeps its code waiting; `--keepalive TASK`
(`keepalive=["TASK"]`) pauses it after its code ran, with its inputs under
`/antioch/inputs` and outputs under `/antioch/outputs`.
`antioch workflow resume RUN/TASK` (`task.resume()`) lets it go on. Hold a
task to sync your latest files in before its code starts; keep one alive to
inspect what a failed task left. Both keep their compute until resumed,
cancelled or idle.

## Open Jupyter in a session

```python
@antioch.function(image=antioch.Image.isaac_sim(), resources=GPU, ports={"lab": 8888})
def lab() -> None:
    antioch.serve_jupyter()


notebook = antioch.Session(lab=lab)
```

```bash
antioch workflow submit notebook.py::notebook
antioch workflow port-forward latest/lab lab       # opens Lab in the browser, signed in
```

The Lab runs the Antioch kernel. With `antioch-isaac-sim` in the project,
`start_isaac_sim()` starts Kit there as it does in any notebook. Only a
forward reaches the Lab, and it asks for a token the task minted as it
started, which `port-forward` reads through the task's agent: it prints an
owner-only launch page that opens Lab signed in, never the token. For an agent to run its cells, add
the Jupyter extension with `uv run antioch extension add jupyter` and put it
in the image (`.pip_install("antioch-jupyter")`); its jupyter skill shows how,
and its `jupyter_connect(task=...)` tool arrives in the next agent session.
The extension also gives `antioch jupyter lab --task latest/lab`, which
forwards the port and opens the browser signed in, in one step, and a Container serves
the same Lab with `command=["antioch", "jupyter", "serve"]`. An
open Lab tab keeps the session up; a cell left running with no tab open ends
at the idle timeout, so keep long work in a run's task instead. Kit's first
start in a new pod compiles the renderer's pipelines for minutes: mount a
volume, start Kit with `start_isaac_sim(kit_cache=path)` and call
`antioch.save_kit_cache(path)` once the scene has rendered, since a session
ends without returning ([simulation](simulation.md)); later sessions skip
that work.

The task gets only the file `lab` is defined in, or that file's top-level
package; to work on the whole project in the notebook, run
`antioch workflow sync latest/lab .:/workspace/project`.

## A GPU dev box

A Container whose command serves Kit calls, kept up as a session, gives a
warm Isaac Sim to iterate against:

```python
import scene

# antioch.Session(sim=isaac_sim): a Container whose command runs KitServer on
# 8765 and whose image adds the files to sync, as
# antioch.Image.isaac_sim().add_local_python_source("scene")
from devbox import box

from antioch.workflows.kit_call import KitClient

with box, box.sim.sync(watch=True), box.sim.port_forward(8765) as forward:
    kit = KitClient(forward.url, timeout=15 * 60)
    kit.wait_ready(30 * 60)
    kit.call(scene.load_cubes, 5)
    print(kit.call(scene.read_cube_heights))
```

Sync changes files on disk, not a running process: `KitServer` keeps a
module it imported, so give the module a function that reloads it and call
that after an edit. A task syncs the files its image adds; for a Container
that adds none, name the folder: `box.sim.sync(".", "/workspace/project")`.

## Reach a running task

Name a task as `status` lists it: `RUN/TASK`, a mapped item `RUN/TASK.N`, a
group's task `RUN/GROUP/TASK` (or `RUN/TASK` while unique), and a sidecar
`RUN/TASK/SIDECAR` for `logs` and `port-forward`. `RUN` is an ID, a unique
prefix of one of yours, or `latest`. A command aimed at a task that hasn't
started waits for it.

```bash
antioch workflow exec RUN/TASK -- python -c "import torch; print(torch.cuda.is_available())"
antioch workflow shell RUN/TASK
antioch workflow cp RUN/TASK:/antioch/outputs/frames ./frames
antioch workflow sync RUN/TASK --watch                  # the files the task started with, kept current
antioch workflow sync RUN/TASK .:/workspace/project --exclude data/
antioch workflow port-forward RUN/TASK 8080 7447/udp     # prints each local address
```

`sync` deletes what your copy no longer holds, and never reads edits made
inside the container back. `port-forward` and `sync --watch` run until
Ctrl-C, so start them in their own shell or in the background. Each has a
task method: `task.exec([...])`, which prints the output and returns the exit
status, `task.shell()`, `task.cp(src, dst)` with the
task's side written `:/path`, `with task.sync(watch=True):`,
`with task.port_forward(8080) as forward:` (`forward.url`), `task.logs()`, whose
bytes arrive as you iterate it, and `task.resume()`.
