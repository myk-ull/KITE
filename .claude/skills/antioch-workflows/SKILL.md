---
name: antioch-workflows
version: "1.1.10"
description: Use for Antioch Workflows - writing `@antioch.function`, `antioch.Container` and `@antioch.workflow` Python that runs on cloud GPUs and CPUs, starting an `antioch.Session` to work on compute by hand, and running, reaching, rerunning or debugging runs with `antioch workflow` or the Python API. Covers tasks, fan-out, groups, services, images, volumes and Isaac Sim's Kit cache, secrets, streams, Jupyter and idle timeouts. Setup, sign-in, extensions, projects with antioch.yaml, and scenario and suite dispatch belong to antioch-platform; simulator code inside a task to the Isaac and ROS 2 skills.
---

# Antioch Workflows

A workflow is Python that Antioch runs on cloud compute. Each call of an
`@antioch.function` or an `antioch.Container` is a **task**: one pod on the
compute it declares. The `@antioch.workflow` body runs once on your computer
and only records which task feeds which; Antioch freezes that graph with the
source and images, and a **run** executes it. An `antioch.Session` is a run
of tasks that stay up while you work in them; it is not the session that
`antioch session new` starts for a project with `antioch.yaml`, which
antioch-platform covers. Nothing here needs `antioch.yaml`: compute, images
and files are declared in Python.

## Ground rules

- Run every command in the project as `uv run antioch ...`, which uses the
  project's environment; there is nothing to activate.
- A run uses paid compute. `list`, `history`, `status` and `logs` only read;
  `run`, `submit`, `rerun` and `Session.start()` start compute, so use them
  when the user asked for a run, and cancel what you started once it is no
  longer needed.
- `antioch workflow list` checks access. If it answers "Workflows Alpha isn't
  enabled for this organization", report the organization that
  `antioch auth whoami` names. Don't switch organizations or rewrite the work
  as a session project unless the user asks.
- Isaac Sim, Isaac Lab and the agent's Jupyter tools come from extensions.
  Add the one the work needs yourself, without asking, before you write that
  code: `uv run antioch extension add isaac-sim` (or `isaac-lab`, `jupyter`).
  A task's Isaac image installs the extension only when the project has it
  ([simulation](references/simulation.md)).
- `help(antioch.function)`, `help(antioch.Session)` and
  `antioch workflow COMMAND --help` are the authority for options, defaults
  and limits. A refusal names what to change, so read it before guessing.

## Write and run a workflow

```python
import antioch

CPU = antioch.Resources(cpu=0.25, memory="256Mi")


@antioch.function(resources=CPU)
def numbers(n: int) -> list[int]:
    return list(range(n))


@antioch.function(resources=CPU)
def square(x: int) -> int:
    return x * x


@antioch.function(resources=CPU)
def total(values: list[int]) -> int:
    return sum(values)


@antioch.workflow
def squares(n: int = 4) -> int:
    return total(square.map(numbers(n)))
```

`antioch workflow run main.py::squares -p n=4` waits, prints each task as it
goes, and ends with `14` and the run's console link. `submit` takes the same
arguments and returns the run ID at once. In Python, `squares.submit(n=4)`
returns an `antioch.Run` and `run.wait()` its value. Report the run ID and
the console link.

## Start a session

```python
import antioch

GPU = antioch.Resources(gpu="rtx-pro-6000")
sim = antioch.Container(image=antioch.Image.isaac_sim(), resources=GPU)  # no command: a box to work in

box = antioch.Session(sim=sim)

if __name__ == "__main__":
    with box:
        box.sim.exec(["nvidia-smi"])
```

A session's tasks start together and reach each other's ports by name, with
no `ports=` needed. It ends once
nothing has used any of them for its `idle_timeout`, and a connected client
counts as use: a shell, an `exec`, a sync, a `port-forward` connection or a
console stream. From the shell, `antioch workflow submit box.py::box` starts
a session bound to a module-level name, and
`antioch workflow exec latest/sim -- nvidia-smi` reaches its task.

## Best practices

- Import simulators (`isaacsim`, `omni`, `pxr`, `carb`, `isaaclab`) and do
  heavy work only inside task functions. The file is imported on your
  computer to trace it, where no simulator is installed.
- Define each `antioch.Resources` once as a module constant. Give CPU work
  its own small task, and fan out one task per GPU with `.map` rather than
  asking one task for many GPUs.
- Annotate every return. JSON values pass as themselves, files as
  `antioch.Artifact`, anything else pickled. Write outputs under `/tmp`,
  never in the task's working folder, which a sync overwrites.
- Ship sibling modules with `Image.add_local_python_source`, and install
  packages in the image, not at run time.
- Give each task and the workflow a `timeout` in seconds that fits the work,
  such as `timeout=2 * 3600`, and `retries=` to tasks whose command can fail
  for a passing reason, such as a drained node; a pod lost with its node is
  never retried.
- Store credentials with `antioch secret create` and name them with
  `antioch.Secret.from_name`; never put a value in code.
- Start Isaac Sim with `start_isaac_sim(kit_cache=path)` on a volume, so
  later tasks skip minutes of shader compilation
  ([simulation](references/simulation.md)).
- Work by hand in a session, or in a run's task held with `--hold` or kept
  with `--keepalive`, never in a pod left over after its task ended.
- Prefer `exec` to `shell` as an agent: it prints the command's output and
  exits with its status (`task.exec()` returns it). Use the run ID rather
  than `latest` once you have it.
- Start a session or a run under `if __name__ == "__main__":` in a file the
  CLI may also import, since `antioch workflow submit` imports it to trace it.

## When a run fails

1. `antioch workflow status RUN` names the first task that failed and why.
   Start there, not at the last task to fail.
2. `antioch workflow logs RUN/TASK` prints that task's log and traceback;
   `antioch workflow build-log RUN` prints an image build that failed.
3. Fix the code and submit again. `rerun` reuses the frozen source and
   images, so it never picks up an edit.
4. To look inside a task, submit with `--keepalive TASK` (after its code) or
   `--hold TASK` (before it), then `exec` into it.

## References

| Load when you need to | Reference |
|---|---|
| Pass values and files, fan out, order, branch, group, compose workflows; ask for GPUs, timeouts, retries, regions | [Tasks](references/tasks.md) |
| Pick or build an image; choose which local files a task gets | [Images](references/images.md) |
| Keep outputs, volumes and build caches in them, the data bucket and secrets | [Data](references/data.md) |
| Run daemons, sidecars and HTTP calls; declare ports, probes and streams | [Services](references/services.md) |
| Start a session, end idle compute, hold or keep a task, open Jupyter, reach a task by hand | [Sessions](references/sessions.md) |
| Start, follow, rerun, cancel and compare runs from the CLI or Python; read failures | [Running](references/running.md) |
| Run Isaac Sim, Isaac Lab, ROS 2 or another engine in a task; record scenario runs | [Simulation](references/simulation.md) |

Use [antioch-platform](../antioch-platform/SKILL.md) for projects with
`antioch.yaml`, scenario and suite dispatch, assets and sign-in;
[Isaac Sim](../isaac-sim-6/SKILL.md), [Isaac Lab](../isaac-lab-3/SKILL.md) and
[ROS 2](../ros2/SKILL.md) for the code a task runs; and
[scenario design](../scenario-design/SKILL.md) for checks, results and
telemetry a task records.
