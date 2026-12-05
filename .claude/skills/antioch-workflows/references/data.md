# Data

A task's scratch files go with its pod, so anything worth keeping leaves
through one of these:

| Data | Keep it in |
|---|---|
| A result the next task or the person who started the run needs | An output: the function's return value |
| Datasets, weights, caches and assets many runs reuse | A volume, `antioch.Volume` |
| Files a later task or run reads by path | The data bucket, `antioch.context().bucket` |
| API keys and tokens | A stored secret, `antioch.Secret.from_name` |

## Outputs

A run's value is its workflow's return value. JSON values show in
`antioch workflow status` and come back from `run.wait()`. A file or folder
output stays in the run's store: `antioch workflow download RUN out/` saves
every one, and in Python `run.wait()` returns each as an
`antioch.RemoteArtifact` whose `.download("out")` saves it. These are the
workflow's own file outputs; return an intermediate file, such as a
checkpoint, from the workflow to keep it. A pickled output is unpickled only
by `run.wait()`, which runs its code, so wait only on runs you trust.

## Volumes

```python
scenes = antioch.Volume("scenes")


@antioch.function(volumes={"/scenes": scenes})
def render(n: int) -> int: ...


@antioch.function(volumes={"/scenes": scenes.read_only()})
def count() -> int: ...
```

A volume is a directory tree your organization's runs share and keep. A run
that mounts a missing volume writable creates it empty. It is a cache first,
kept in the data bucket under `.antioch/volumes/`. Each task gets its own
copy on its disk before its code starts, whole, so keep it bounded: nothing
evicts old files, and one larger than the task's free disk fails the task
before its code starts. A writable mount saves each file
as it closes and the rest before the task ends, so later tasks on any node
see it. Of a file two tasks change at once, the later one wins. Each region
keeps its own copy, empty where no run wrote it, and a volume never decides
where a run goes. To fill one, mount it writable in a session's container,
copy files in (`antioch workflow cp ./scenes latest/loader:/scenes`) and end
that task.
`antioch workflow volume list` lists volumes, and
`antioch workflow volume delete scenes --yes` deletes one and every file in
it for everyone, so ask the user first.

### A build cache

A build tree in a volume makes a later run's colcon, CMake or make build
incremental, if three things hold:

- **A fixed mount path.** CMake writes absolute paths into the tree, so mount
  the volume at the same path (`/ros_ws`) in every run, and keep the path out
  of the name.
- **A name keyed by what the objects depend on.** For ROS:
  `ros-<distro>-<ubuntu>-<arch>-<deps>-<workspace>`, such as
  `ros-jazzy-noble-amd64-3f9c2a1e-nav2`, where `<deps>` is a short hash of
  the base image's digest (pin it: a tag can move) and the image steps that
  install the compiler and build dependencies, not of the whole image. ROS headers come in through `-isystem`, which make's
  dependency files leave out, so an image with newer headers would otherwise
  link stale objects against them. The hash covers the steps' text, not
  what they install, so pin the compiler and dependency packages to
  versions in them. GPU, driver and kernel don't belong in
  it. Names are at most 40 characters.
- **Source copied in by content, with ccache inside the volume.** Every file
  a run ships (its source, `add_local_dir`, `add_local_file`) is dated when
  it lands, so a build straight from `/workspace` recompiles everything.
  `rsync -rlpc --delete /workspace/src/ /ros_ws/src/` (no `-t`, no `-a`)
  rewrites only changed files; then build in the volume with
  `CCACHE_DIR=/ros_ws/.ccache`, `CCACHE_BASEDIR=/ros_ws` and
  `-DCMAKE_<LANG>_COMPILER_LAUNCHER=ccache`. `rsync --delete` cleans only `src`, so
  a removed or renamed package needs its `build/<package>` and
  `install/<package>` folders deleted too.

Two runs building into one volume at once overwrite each other's tree; give
concurrent builds their own volumes. The workflows guide's "Keep a build in
a volume" has a complete example.

## The data bucket

Each run has its own folder in the organization's bucket for its region,
`runs/<run id>/`, which all its tasks share.
`antioch.context().bucket.filesystem()` opens it as an fsspec filesystem;
the image needs `s3fs`. `antioch.Bucket("curated/robot-arms")` opens a
shared path, and `antioch.Bucket("samples", run_id=earlier)` another run's
folder. Write files whole: render locally, then `put`.

## Secrets

```bash
antioch secret create openai OPENAI_API_KEY="$OPENAI_API_KEY"   # each key becomes an environment variable
antioch secret create wandb --from-dotenv .env.wandb
antioch secret list                                             # names and keys, never values
antioch secret delete wandb --yes
```

```python
@antioch.function(secrets=[antioch.Secret.from_name("openai")])
def ask(prompt: str) -> str:
    import os

    key = os.environ["OPENAI_API_KEY"]
    ...
```

A stored secret is encrypted and given only to the pods of the runs that
name it, so a run reads it whoever starts it: the CLI, Python, `rerun` or a
saved workflow in the console. A run naming a secret nobody created is
refused with the command that creates it. `--force` replaces a secret, and
runs started afterwards read the new values. For a value that should
travel with one run and be kept nowhere, use
`antioch.Secret.from_dict({"TOKEN": token})`; such a run can't be saved for
the console. The task imports the file again, where your shell's variables
don't exist, so read `token` with `os.environ.get("TOKEN", "")`, never
`os.environ["TOKEN"]` at module scope. `rerun` makes the secret again from
the file, so it needs the same value in its shell. Never print a secret or
write its value into a file.

## The run a task belongs to

Inside a task, `antioch.context()` gives `run_id`, `attempt` (from 0) and
`bucket`, the run's bucket folder; outside a task it raises. A task's pod is
deleted soon after it succeeds, so save what you need as an output, in a
volume or in the bucket.
