---
name: antioch-platform
version: "1.7.2"
description: Use to set up Antioch (uv, `antioch setup`, sign-in), to add or remove Antioch extensions, to learn how Antioch's skills, MCP servers, CLI commands and Python packages connect and when the agent needs a new session, and for session projects with antioch.yaml - sessions, services, builds, source sync, streams, assets, scenarios, suites, run history and authentication. Workflows and `antioch.Session` belong to antioch-workflows, native engine code to the Isaac skills, and ROS 2 stacks to ros2.
---

# Antioch

Antioch runs your Python on cloud GPUs. The local SDK supplies the CLI,
Python APIs, and editor types; remote images contain the simulator. No local
Isaac installation or GPU is needed. Keep native engine APIs in the project.
The package is `antioch-sim`. `antioch-py` on PyPI is Antioch's previous SDK
and is not this one; never install it, and remove it where you find it.

## Set up a project

Antioch needs [uv](https://docs.astral.sh/uv/). If `uv --version` fails,
install it with `curl -LsSf https://astral.sh/uv/install.sh | sh` (on
Windows, `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`),
then run `source $HOME/.local/bin/env` so the same shell finds it. In an
empty folder:

```bash
uv init
uv add antioch-sim
uv run antioch setup
uv run antioch workflow run hello.py
```

Setup signs the person in when they are not: it prints a link and a code and
waits, so show them both. It then adds Antioch's package index, the MCP
servers and the skills to the project and writes `hello.py`, a first
workflow, which the last command runs. Run every command as
`uv run antioch ...`, with no environment to activate, and run setup without
asking whenever it is needed: it writes only project files and uv's
credential.

`workflow run` comes with `antioch-sim` 0.5.440, and `setup --env`, the
`extension` commands and the `hello.py` setup writes with 0.6. When
`uv run antioch --version` prints a version older than a command needs, run
`uv lock --upgrade-package antioch-sim`, then `uv run antioch setup`, before
using them.

Workflows are in alpha and turned on per organization. When setup says they
are not on for the person's organization and writes no `hello.py`, make a
session project in the same folder with `uv run antioch init` instead and
follow [A session project](references/environment.md#a-session-project).

For Antioch's staging deployment, replace the middle two commands with:

```bash
uv add --raw --index https://packages.staging.antioch.com/simple/ "antioch-sim>=0.6"
uv run antioch setup --env staging
```

The `>=0.6` also moves a project that already has a 0.5 SDK, whose
`setup` has no `--env`.

The project then remembers staging, so every later command in it, and the
agent's servers, use staging with nothing else set;
`uv run antioch setup --env prod` moves it back.

Add an extension with `uv run antioch extension add NAME` and remove one
with `uv run antioch extension remove NAME`, without asking; NAME may carry
a version and extras, as `thermal==1.2.0`. `uv run antioch extension list`
shows what the project has and what the account can add. These are
shorthand for `uv add antioch-NAME` or `uv remove antioch-NAME` followed by
`uv run antioch setup`, which work too. Upgrade the SDK or an extension with
`uv lock --upgrade-package antioch-sim` (or `antioch-NAME`), then
`uv run antioch setup`. uv changes `pyproject.toml` and `uv.lock`, and setup
changes `.mcp.json`, `.codex/config.toml`, `.claude/skills` and
`.agents/skills`. Extensions run on your computer and
in workflow tasks. A session from `antioch session new` runs only the SDK,
with its built-in Isaac Sim, Isaac Lab and Jupyter.

## How Antioch reaches the agent

Each Antioch package brings Python code, `uv run antioch` commands, skills
and an MCP server. The SDK brings the `antioch` library and command, these
skills, and the `antioch-research` and `antioch-jupyter` servers. An
extension `antioch-NAME` brings `antioch.extensions.NAME`, its own skill,
and usually `uv run antioch NAME` commands and an `antioch-NAME` server.
Code and commands work as soon as uv installs the package. Setup copies the
skills into `.claude/skills` and `.agents/skills` and adds each server to
`.mcp.json` and `.codex/config.toml`, started with `uv run`.

An agent loads its MCP servers and its list of skills only when its session
starts. After setup adds or removes a package, keep working: read the skill
files setup names and use the package's commands. Tell the person to start a
new agent session in the project folder when you need a tool that is not
loaded yet, such as a research or Jupyter tool, and pass on what setup says
they will be asked when it starts. A command or a skill file never needs a
new session.

## Find the project

For a workflow (`@antioch.workflow`, `antioch.Session` or `antioch workflow`),
load the antioch-workflows skill instead when it is installed (SDK 0.6 and
later): it declares its compute in Python and needs no `antioch.yaml`. The rest of this skill is for session projects,
which keep their services in `antioch.yaml` and run them in sessions from
`antioch session new`. Session code starts Isaac Sim with
`antioch.start_simulation(antioch.SimulationConfig(...))`
([simulation code](references/simulation-code.md)); a workflow task starts
it with the Isaac Sim extension's `start_isaac_sim` instead.

Use the nearest `antioch.yaml` in the current directory or its parents.
Preserve its identity, engine, dependencies, and user changes. Run commands
from that root. Installed `--help` and SDK models are the authority for
options. `antioch version --json` reports component versions and the
deployment; `ANTIOCH_TRACE=1` explains command timing.

A project with no `antioch.yaml` is not broken: it runs workflows, and
`hello.py` is a first one. Do not run `antioch init` or
`antioch session new` there unless asked, since a session holds paid GPU
compute until it is released. The one exception is init for an organization
without workflows, as [Set up a project](#set-up-a-project) says.

Work within the request. A question needs no compute; an access error does
not authorize changing identity. Continue useful local work when remote
access is blocked and report which checks remain unrun.

## Choose how to work

A **project** is a source directory with `antioch.yaml`, Python dependencies, and image recipes. Its **services** are containers for the simulator and supporting software. Antioch builds their images remotely and saves them for reuse across the organization. A **revision** freezes the images and manifest. A **session** runs that revision on temporary compute. Organization identity scopes shared assets and run history; sessions belong to the person using them.

| Need | Start here |
|---|---|
| Run a script in an existing session | `antioch service exec -- python src/main.py` |
| Iterate without restarting the simulator | [Jupyter kernel](../agentic-simulation/references/jupyter.md) |
| Record inputs, checks, results, and artifacts | `antioch scenario run NAME`; [scenario design](../scenario-design/SKILL.md) |
| Run a named selection of scenarios and cases | `antioch suite run NAME`; [suite YAML](references/suites.md) |

`antioch session new` builds when needed and adds a session. Direct commands
never allocate compute: use `--session SESSION_ID`, `--run RUN_ID` for a
session a run used while that session remains live, or your only running session of this project that you
started. Ambiguous selection is refused. Scenario and suite dispatch can
obtain compute or target a session explicitly. Without a target, Antioch reuses sessions it started for your runs, never one you started yourself. Both count toward the same session quota. See [sessions](references/sessions.md) for selection, concurrency, and release.

A **scenario** is a typed Python evaluation; a **case** supplies parameter
values. A **suite** selects scenarios and cases in YAML. Each execution
creates run records and uploaded evidence that survive the session.
A plain script creates no run history unless it calls a scenario;
`antioch.Telemetry` saves and streams its Rerun data without one.

## Keep code and compute in sync

Image or dependency changes need a new session. Source edits use the
manifest's `sync` mappings to `/workspace/project`: scripts, shells, and
notebooks copy local files before starting and keep syncing while attached. Submitted runs
carry a frozen source bundle and apply it when they start; reruns reuse the
saved images and bundle. A command can overwrite files even while a run is
executing, so avoid concurrent edits when preserving its inputs matters.

Keep simulator imports inside functions or `TYPE_CHECKING` blocks so local
discovery works without Isaac. Closing Python or an MCP connection does not
release compute; save remote outputs before releasing a session you own.

## Share results

Share a run by its console link. `antioch scenario show SCENARIO_RUN_ID` and
`antioch suite show SUITE_RUN_ID` print it on the `console` row, with the
organization it belongs to. The console serves only these record links:

| Share | Link |
|---|---|
| A scenario run | `<console>/scenarios/<scenario_run_id>` |
| A suite run | `<console>/suites/<suite_run_id>` |
| A project's scenario runs | `<console>/scenarios?project=<project_id>` |
| A project's suite runs | `<console>/suites?projectFilter=<project_id>` |

There is no project page. Never compose any other console path.

## Capability guides

Load the guide for the operation you need:

| Task | Guide |
|---|---|
| `init`, `setup`, `version`: install tools, create projects, inspect versions, change images | [Environment](references/environment.md) |
| Services, resources, routes, source mappings | [Manifest](references/manifest.md) |
| `session`, `service`, `jupyter`: inspect/use/release compute, sync files, forward ports, open streams | [Sessions](references/sessions.md) |
| `scenario`: collect, dispatch, filter, download, cancel, delete, or rerun evaluations | [Scenarios](references/scenarios.md) |
| `suite`: collect, run, summarize, compare, cancel, delete, or repeat groups | [Suites](references/suites.md) |
| `asset`: find, load, publish, verify, or repair reusable content | [Assets](references/assets.md) |
| `auth`, including `auth registry`: identity and image access | [Authentication](references/auth.md) |
| `secret`: store API keys and tokens that services read | [Manifest](references/manifest.md#secrets) |
| ROS bridge and cross-service traffic | [ROS 2](references/ros2.md) |
| ROS 2 nodes, tf2, Nav2, MoveIt 2, ros2_control against the simulator | [ROS 2](../ros2/SKILL.md) |
| Script startup, native state, and rendering configuration | [Simulation code](references/simulation-code.md) |
| Automate sessions, commands, submissions, and history in Python | [Python client](references/python-client.md) |
| Diagnose a session or scenario failure | [Troubleshooting](references/troubleshooting.md) |
| Write or run a workflow, start a session on workflows | the antioch-workflows skill, when installed (SDK 0.6 and later) |

Use [agentic simulation](../agentic-simulation/SKILL.md) for the experiment
loop, [research](../antioch-research/SKILL.md) for native APIs,
[Isaac Sim](../isaac-sim-6/SKILL.md) or [Isaac Lab](../isaac-lab-3/SKILL.md)
for engine code, and [scenario design](../scenario-design/SKILL.md) for
measured verdicts and telemetry.
