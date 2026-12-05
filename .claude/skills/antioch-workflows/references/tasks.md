# Tasks

How a workflow's tasks pass values, fan out, order and group, and what
compute each one asks for.

## The body traces once

The workflow's body runs on your computer before anything is sent. A call
returns a placeholder for its task's value, and each workflow input is a
placeholder too, so the body can pass values from call to call, compare them
in `antioch.when` and return them, but can't compute with them. Do the work
inside tasks. One exception: an `int` input is known at submission, so
`render.map(range(shards))` works, and a rerun keeps that count. Build a list
in a task instead, as `numbers(n)` does in the skill's example, when a rerun
should be able to change it.

A task starts as soon as the tasks whose values it takes have ended, so tasks
that pass nothing to each other run side by side.

## Values

Every function needs a return annotation, which decides how its value
travels:

| Annotation | Travels as |
|---|---|
| JSON types, dataclasses, Pydantic models | Themselves, up to 256 KiB; `antioch.when` and `.map` can read them |
| `antioch.Artifact`, `list[...]` or `dict[str, ...]` of them | Files or folders; a `pathlib.Path` inside the function |
| Anything else: arrays, tensors, DataFrames, your classes | Pickled; only another function task can read it |

Return a `tuple[...]` or a `NamedTuple` for several outputs. Return files a
person will download as `antioch.Artifact` in an open format (`.npy`,
`.parquet`, `.mp4`); keep pickles for Python passing to Python, and give both
tasks the packages and the `memory=` and `disk=` the object needs.

## Fan out, order and branch

```python
shards = render.map(range(n), kwargs={"frames": 20}, parallelism=8)  # one pod per item
dataset = combine(shards)  # gets every item's value, in order
report(depends=dataset)  # waits without taking a value
with antioch.when(score(dataset) > 0.9):  # compares a JSON value
    publish(dataset)
```

Items are `render.0`, `render.1` and so on. A map over a function that
returns `antioch.Artifact` hands the next function task a
`list[antioch.Artifact]`. Only a function task can take a map's gathered
files or pickles, so gather them in one and return its value. A skipped task
counts as finished for anything that waits on it. No parameter may be named
`depends`.

## Container tasks

```python
controller = antioch.Container(
    image=antioch.Image.from_dockerfile("ros/Dockerfile", context="ros"),
    command=["ros2", "run", "cube_ctrl", "pid", "--gain", "{gain}"],
    inputs={"gain": float},  # also at /antioch/inputs/gain
    outputs={"log": antioch.Artifact},  # written to /antioch/outputs/log
    resources=antioch.Resources(cpu=2, memory="2Gi"),
)
```

Bind it to a module-level name and call it like a function. `{name}` in the
command is an input's value or an output's path, and a command that exits 0
without writing a declared output fails. A container task gets none of your
source unless its image adds it ([images](images.md)). With no `command` it
runs nothing and stays up for work by hand ([sessions](sessions.md)).

## Groups

```python
web = server()
pair = antioch.Group(web=web, app=client(web.url))
return pair.app
```

`antioch.Group` makes calls already made start together, as one gang, and
reach each other by their keyword names as hostnames and ROS 2 static peers.
The group is named after the variable it is assigned to (`pair`), and its
tasks are addressed `RUN/pair/app`, or `RUN/app` while that name is unique.
A task that isn't a daemon waits for each daemon's probe; the group ends
when those tasks end, and stops its daemons. A group of services with no
ending task runs until the run is cancelled, or until its `idle_timeout`
([sessions](sessions.md)). One failed task stops the others. A group has one
`timeout` for all its tasks, no retries, and its tasks can't read each
other's outputs inside it.

## Workflows calling workflows

A workflow called inside another is a task that runs its body, so a large
run can be built from workflows that also run alone, and
`evaluate_one_episode.map(seeds)` runs one per seed. A workflow calling
itself must sit inside an `antioch.when` that ends it.

## Compute, time and retries

```python
GPU = antioch.Resources(gpu="rtx-pro-6000", cpu=8, memory="32Gi")
NODE = antioch.Resources(gpu="h200:8", memory="512Gi", disk="200Gi")  # a whole eight-GPU node


@antioch.function(resources=GPU, timeout=1800, retries=2)
def evaluate(seed: int) -> float: ...


@antioch.workflow(timeout=8 * 3600)
def evaluate_all(seeds: list[int]) -> list[float]:
    return evaluate.map(seeds, parallelism=4)
```

- `gpu="TYPE"` asks for one GPU and `"TYPE:COUNT"` for several. A GPU is
  never shared, except as staging's MIG slices below. A type or count a
  region lacks is refused at submission, naming what it has; trust that
  over any list.
- Staging only, once it offers them: `gpu="rtx-pro-6000-24gb"` asks for a
  quarter of an RTX PRO 6000, a MIG slice with 24 GB and its own share of
  the cores, with a
  quarter of the node's CPUs and memory; four tasks share one GPU, none
  seeing another's. Fan light Isaac Sim tasks out over slices; give a
  scene that needs more than 24 GB or full speed `rtx-pro-6000`. Slices
  are new: if Isaac Sim's RTX renderer fails to start in one, report it
  and use `rtx-pro-6000`. A region without slices, production among
  them, refuses the type at submission.
- `disk` is the container's scratch space. Unset fields take the node's
  defaults, and a GPU task gets its GPUs' share of the node.
- A task's `timeout` is seconds per attempt, one hour by default. The
  workflow's `timeout` bounds the whole run and counts from when its images
  are ready; `help(antioch.workflow)` gives its default and ceiling.
- `retries=N` retries an attempt whose command failed, a drained node's stop
  included, but not a pod lost with its node, which Argo marks an error, and
  never a held task that has an `idle_timeout`. Map items retry on their own.
  `antioch.context().attempt` counts from 0, so a task can resume from a
  checkpoint it kept on a volume; the CLI counts from 1, so
  `logs --attempt 1` is the try that read `attempt` 0.
- `--region us-central` (`region=` in Python) picks where a run starts, and
  `--cloud gcp` (`cloud=`) picks the cloud; together, both must match.
  Otherwise it starts in your organization's default region, never your
  own, else where your organization's runs already go. The data bucket and
  each copy of a volume belong to the place a run ran in: a run in another
  place reads that place's bucket and its own copy of each volume, empty
  until a run there writes it. A rerun that pins another place than its
  run's is refused, not moved.

`@antioch.workflow(name="nightly-eval")` files runs under that name;
otherwise the function's name. Runs are filed under the project folder's
name, which `ANTIOCH_PROJECT` overrides.
