# Project environment

## Select and inspect

Read the owning `antioch.yaml`, Python dependencies/lock, Dockerfile, and
ignore rules. Use the project's virtual environment for the SDK and CLI, and
preserve deliberate dependency and engine pins.

`antioch version --json` reports component versions, including the
deployment and API host the CLI talks to. Setup's MCP servers start with
`uv run` in a uv project and from the agent's launch PATH elsewhere. An
agent starts them when a session starts, so a running server keeps the
environment it started in.

Private source-image credentials use `antioch auth registry login HOST`.

## Create a project

A new project is a uv project with the SDK and one run of setup. The SDK is
the package `antioch-sim`; `antioch-py` on PyPI is Antioch's previous SDK and
is not this one. In an empty directory:

```bash
uv init
uv add antioch-sim
uv run antioch setup
uv run antioch workflow run hello.py
```

Setup signs in through the browser, declares Antioch's package index in
`pyproject.toml`, adds the MCP server and skills of every installed Antioch
package (`antioch-research` and `antioch-jupyter` from the SDK, and
`antioch-<name>` from each extension) for the coding agents it finds, and
writes `hello.py`, a first workflow, for an organization that has workflows,
which are in alpha. It asks nothing and needs no activated environment.
[Antioch platform](../SKILL.md#set-up-a-project) covers installing uv,
signing in and adding extensions. This project has no `antioch.yaml` and
needs none.

### A session project

A project that runs its services in sessions keeps them in `antioch.yaml`.
Create one only when asked for sessions or `antioch.yaml`, or when setup says
workflows are not on for the organization: a session holds paid compute
until it is released.

For authorized authoring in an empty directory, choose the selected SDK
release and package source. This public uv example uses Python 3.12:

```bash
uv init --bare --python ">=3.12,<3.13"
uv python pin 3.12
uv add --compile-bytecode "antioch-sim[isaac-sim]==<sdk-version>"
uv run antioch init --engine isaac-sim-6.0.1 --json
uv run antioch setup
```

Use `antioch-sim[isaac-lab]` and engine `isaac-lab-3.0` for Lab; with one
engine extra, init can infer the engine. Use the existing package manager and
private wheel/source when supplied; do not substitute public latest.

`antioch init --help` lists supported engine identifiers. A different Isaac
version requires a compatible runtime image, not just a Python dependency
change; [research](../../antioch-research/SKILL.md) indexes versions, but
that is not an engine availability list.

Init writes the manifest, Dockerfile, ignore files, starter source, and
example suites. It does not install dependencies, register a remote project,
or start compute. Existing scaffold files are preserved; an owning manifest in
this directory or an ancestor causes refusal, and there is no force/repair
mode, so repair existing files directly. Remove unneeded generated examples
from the deliverable.

## Validate locally

These SDK calls need no authentication or simulator:

```python
from antioch.transport.project import load_manifest
from common.models import ProjectManifest

manifest = load_manifest()
schema = ProjectManifest.model_json_schema()
```

Validate the manifest and import source with the project interpreter.
Inspect schema fields and installed API docstrings rather than guessing keys.

## Images and source

An engine image is `antioch-engine/<engine>`, such as
`antioch-engine/isaac-sim-6.0.1`; the simulator version is part of the name.
Write it untagged, as init does: a Dockerfile `FROM` or service `image` with
no tag uses the SDK of the CLI that saves the revision, so the project's
lockfile is the one pin. Add `:<sdk-version>` only when the user wants one SDK
release held. Engine services in one session must share an SDK, so tag all of
them or none. Scenario capability follows verified image metadata, not the
service name.

External Dockerfile `FROM` tags resolve to immutable digests before Antioch computes the build key; use `@sha256:` when you want to choose the digest yourself. A moved tag can affect a newly prepared revision, never an existing session or saved rerun. Antioch supplies the Dockerfile frontend, so a leading `# syntax=` directive is refused. Build context uses the platform exclusions and `.dockerignore`, not `.gitignore`; source sync uses its separate [mapping rules](manifest.md#source-sync).

A generated Dockerfile sets `ANTIOCH_PROJECT_DIR` and uses
`/workspace/project`; project files reach that directory through the
manifest's `sync` mapping, not the image. Install custom dependencies in the
Dockerfile:

```dockerfile
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project --output-file /tmp/requirements.txt \
    && uv pip install --system --no-cache --requirements /tmp/requirements.txt
```

The generated `.dockerignore` ignores everything, so admit each copied file
with a `!pyproject.toml` or `!uv.lock` line. Keep credentials out of build
inputs. Registry images are mirrored to immutable digests; recorded reruns
use those digests, saved parameters and the saved bundle.

## Install and update

[Antioch platform](../SKILL.md#set-up-a-project) shows how to add, remove
and upgrade the SDK and extensions, which files change and when the agent
needs a new session. Setup changes nothing when nothing changed;
`--dry-run` shows what it would do. Read each row setup prints even when the
command fails.

Upgrade only when asked: `uv lock --upgrade-package antioch-sim`, then
`uv run antioch setup`, keeps the user's engine extra and pins. A project
that pins an exact version needs `uv add` with the new exact version
instead. An untagged engine image follows in
the next new session; a tagged one stays on its tag, which you change only
when asked. A live session keeps its image.

## Builds and revisions

`antioch session new` builds changed images and freezes one immutable service
graph before it starts the session; an unchanged build is a cache hit. See
[sessions](sessions.md) for execution.

Build inputs determine whether a later submission rebuilds images; [source mappings](manifest.md#source-sync) determine which files can change without rebuilding. An unchanged build key reuses existing images, so editing only mapped source does not require a new image.

Continue with [sessions](sessions.md) to run a script, [scenario design](../../scenario-design/SKILL.md) to author a recorded evaluation, or [the Python client](python-client.md) to automate the same workflow. [Authentication](auth.md) owns sign-in and private registry access; [Antioch platform](../SKILL.md#capability-guides) is the task index.
