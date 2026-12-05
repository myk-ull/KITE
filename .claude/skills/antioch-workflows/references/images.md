# Images and files

Which image a task runs and which of your files it gets. `help(antioch.Image)`
lists every method and parameter.

## Pick an image

A function task needs Python with the Antioch SDK, which it gets four ways:

- **The default image.** With no `image`, a task runs `antioch-engine/base`
  at your SDK's version, with `git`, `git-lfs`, `curl`, `rsync` and `uv`.
  Once the project has an Antioch extension, it runs Python's official image
  instead, with the project's SDK and extensions and nothing else; a task
  that needs a tool names an image that adds it with `.apt_install(...)` or
  `.pip_install(...)`.
- **`antioch.Image.isaac_sim()` and `antioch.Image.isaac_lab()`**, Antioch's
  Isaac engine images at your SDK's version ([simulation](simulation.md)).
  When your project has `antioch-isaac-sim` or `antioch-isaac-lab`, each is
  NVIDIA's image instead, with your project's SDK and that package installed
  beside NVIDIA's packages, so a task runs the engine your project has and
  you never name it in `pip_install`. An Isaac image is
  tens of gigabytes, which a node pulls the first time a task lands on it,
  so give CPU-only work a smaller image.
- **An image you build with `.pip_install("antioch-sim")`**, which installs
  your project's SDK version.
- **Any other image that names its interpreter**, such as
  `antioch.Image.from_registry("nvcr.io/nvidia/isaac-sim:6.1.0", user=1234, python="/isaac-sim/python.sh")`.
  The task then imports the SDK the platform's agent carries.

A function task on any other image, such as plain `python:3.12`, is refused.
A container task runs any image, since it runs the image's own command.
Containers run as user 65532 unless the image names another with `user=`;
`user=0` is refused.

## Build one

```python
def tools_image() -> antioch.Image:
    return antioch.Image.from_registry("python:3.12-slim").pip_install("antioch-sim", "open3d==0.19.0")
```

`from_dockerfile(path, context=...)` builds from a Dockerfile, with paths
relative to the declaring file. Either way the image is built when a run
that uses it is submitted, once per recipe and region, and each tag and
`FROM` image is pinned to a digest, so a rerun uses the same bytes. Build
images in a small function called where a task names it rather than in a
module constant. An Antioch package the project has installed is named
without a version, `.pip_install("antioch-thermal")`, and the image gets the
project's version; on NVIDIA's image, which `isaac_sim()` and `isaac_lab()`
are with their extension, it installs with the SDK, in the SDK's own folder,
so it replaces nothing NVIDIA's image has.
The one exception is Rerun on `isaac_lab()`: the SDK's imports ahead of the
older one Lab ships, so live telemetry reaches the console's viewer. A
Dockerfile reads Antioch's package index from the
build's `antioch-index` secret:
`RUN --mount=type=secret,id=antioch-index,env=PIP_INDEX_URL pip install ...`,
or `env=UV_DEFAULT_INDEX` before `uv pip install --system`. A Dockerfile of
your own installs the SDK itself and loses the environment `isaac_sim()`
sets, so pass `env=dict(antioch.Image.isaac_sim().env)`. A
private registry's image needs a login stored with
`antioch auth registry login HOST`. Read a failed build with
`antioch workflow build-log RUN`.

## Choose which files ship

A function task gets the file it is defined in (or that file's whole
top-level package) and the workflow's file, under `/workspace/project`,
which is its working folder and import path. Import a sibling by its path
from the project root: `lab/diagnose.py` imports `lab/train.py` as
`from lab.train import …`, never `from train import …`. A container task
gets none.
Everything else comes from the image, and each `add_local_*` returns a new
image, so they chain:

```python
image = (
    antioch.Image.isaac_sim()
    .add_local_python_source("scene")  # /workspace/project/scene.py
    .add_local_file("box.py", "/workspace/project/")  # keeps its name
    .add_local_dir("../robots", "/workspace/robots", ignore=["**/*.blend"])
)
```

- Submitting names each sibling module a task imports but doesn't ship,
  with the line that adds it.
- Remote paths live under `/workspace`, in a folder that already exists or
  that an earlier addition made.
- Local paths are relative to the declaring file. `.gitignore` doesn't
  apply, but bytecode and dot-named paths (`.git`, `.venv`, `.env`) never
  ship unless a `!` pattern brings one back.
- Add local files last: they are added as the task starts, not built in.
  Install third-party packages in the image; `add_local_python_source`
  refuses a module that isn't pure Python.

`antioch workflow sync` later replaces exactly these files in a running task
([sessions](sessions.md)).
