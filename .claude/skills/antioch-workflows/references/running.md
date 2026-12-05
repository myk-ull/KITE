# Running

Start, follow, rerun and compare runs, from the CLI or Python, and read what
went wrong. `antioch workflow COMMAND --help` lists every flag.

## From the CLI

```bash
antioch workflow list                                     # the project's workflows and newest runs
antioch workflow run main.py::squares -p n=4              # submit and wait for the value
antioch workflow submit main.py::squares -p n=8 --run-name "n sweep" --region us-central
antioch workflow status RUN --follow                      # watch without the power to cancel
antioch workflow logs latest -f                           # every task's log as one stream
antioch workflow history squares                          # one workflow's runs
antioch workflow download RUN out/
antioch workflow cancel RUN
```

`FILE.py::NAME` names a workflow or a session in a file, relative to the
folder you are in; `FILE.py` alone names the file's only one. Put `uv run`
in front of each command, as `uv run antioch workflow run ...`; there is
nothing to activate. `-p NAME=VALUE` takes JSON, plain text for
a string, or `@FILE`. Ctrl-C during `run` cancels the run. `run` exits 0 when
the run succeeded and none of its scenario runs failed, 2 when an input, the
code or the compute it asks for was refused before anything started, and 1
otherwise. `--json` gives any reading command's answer as data.

`run --sync` keeps each running task's files up to date with yours while it
waits, best effort. To be sure a task starts on your latest files, add
`--hold TASK`, sync, then resume it ([sessions](sessions.md)).

## From Python

```python
from main import squares

run = squares.submit(n=4, run_name="n sweep")  # region=, cloud=, hold=[...], keepalive=[...], sync=True
print(run.id)
value = run.wait()  # raises antioch.RunFailed
```

`squares(n=4)` is `squares.submit(n=4).wait()`. A `Run` has `status()`,
`logs(follow=True)`, `cancel()`, `download("out")`, `task(name)` and
`scenario_runs()`. `antioch.Client().workflow` has a method for each CLI
command, such as `submit("main.py::squares", ["n=8"])` and
`rerun(run_id, ["n=9"])`.

## Rerun, compare and save

`antioch workflow rerun RUN -p n=6` runs the same frozen source and images
again with new inputs, in the run's region and under its name. Every task
runs again, and source edits need a new `submit`. `antioch workflow compare
RUN_A RUN_B` pairs two runs' scenario runs and says which flipped; it exits
1 when one regressed, is gone or is new and didn't pass, or `RUN_B` didn't
succeed. In the console, a completed run's **Save** lets anyone
in the organization start it again with new inputs from **Saved**, as a
rerun.

## Read a failure

A run fails in one of three places:

- **At submission.** Nothing started and nothing needs cancelling; the
  refusal says what to change.
- **While its images are made** (`preparing`). The error names the image and
  the failing instruction; `antioch workflow build-log RUN` prints the whole
  build. Fix the recipe and submit again.
- **In a task.** `status` names the first task that failed; read its log
  with `antioch workflow logs RUN/TASK` (`--attempt N` for an earlier try).
  In a group, the other tasks' failures that follow are consequences.

Failures worth knowing on sight:

- A JSON value over 256 KiB: return an `antioch.Artifact` instead.
- A task's attempt passed its `timeout`, one hour unless set.
- A daemon or sidecar ended: read its own log; its task failed with it.
- Isaac Sim's first frame takes minutes on a fresh node: keep the Kit cache
  on a volume ([simulation](simulation.md)).
- A long queued phase in `status` is the run waiting for nodes, usually
  GPUs.

Shrink a reproduction with smaller inputs before spending GPUs on another
full run, and keep the failed run's ID as evidence.
