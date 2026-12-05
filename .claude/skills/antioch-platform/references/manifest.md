# The project manifest

`antioch.yaml` is a closed, Compose-inspired schema for identity, services,
scenario discovery, source sync, and suites. Start from `antioch init` and
validate with the installed `ProjectManifest` model; unknown fields are
rejected.

## Services and images

```yaml
schema_version: 6
id: warehouse-sim-0123456789abcdef
name: warehouse-sim
scenario_paths: ["src/scenarios.py"]
services:
  sim:
    build:
      context: .
      dockerfile: Dockerfile
    resources:
      gpu: rtx-pro-6000
    sync:
      - source: .
        target: /workspace/project
```

Preserve an existing ID. A top-level `organization_id: org_...` binds the
checkout to one organization: remote commands refuse while another is signed
in. At least one service is required, each with exactly one `image` or
`build`. Antioch image metadata identifies scenario-capable services, not
service names; with several eligible services, select the target with
`service=` in the scenario decorator.

Supporting services can declare commands, environment, working directory, profiles, dependencies, health checks, resources, restart policy, routes, and sync mappings. Commands and health checks must include any required image environment setup. Services without profiles always run; a service with profiles runs only when one is selected. Start with repeated `--profile` options when several profiles are needed. If all services have profiles, select one explicitly; an empty selection does not enable everything.

## Secrets

```yaml
services:
  sim:
    secrets: [openai]
```

A service reads API keys and tokens from the organization's stored secrets
it lists under `secrets:`, never from `environment:`: antioch.yaml is public
configuration, and a credential-named value there is cleared before
submission. Each secret is a named set of environment variables that every
process of the service reads in each new session, later-listed secrets
winning a shared name. A session naming a secret nobody created is refused
before it starts.

```bash
antioch secret create NAME KEY=VALUE
antioch secret create NAME --from-dotenv .env
antioch secret list --json
antioch secret delete NAME --yes
```

Each key is the environment variable your code reads its value from; write
`KEY="$KEY"` to take the value from the shell, or `KEY=-` to type it in an
editor. `create` refuses a name that is already taken; `--force` replaces the whole secret, and the console's
Settings page edits one key and keeps the rest. Values are never shown
again, and a running session keeps the values it started with, so start a
new session after changing one.
Never print, log, or commit a secret's value, and ask the user to create one
rather than inventing a value.

## Dependencies and resources

`depends_on` supports `service_started` (default), `service_healthy`, or
`service_completed_successfully`. Dependencies must exist, be active in the
selected profiles, and form no cycle. Health checks establish readiness, not a
liveness kill loop. `restart: true` on an entry restarts the dependent after
that dependency restarts and meets the condition again, whether `antioch
service restart` or a scenario's `restart_services` restarted it; without it
the dependent keeps running.

One GPU class applies to the session; conflicting service classes are
refused. Engine services default to their engine's recommended class, and
non-engine projects without a GPU request use CPU capacity. Every
application container of a GPU session sees the session's GPUs, though a
helper can still hide them from its own processes (`CUDA_VISIBLE_DEVICES`),
so check CUDA access in the helper that needs it. There are no fractional
or cross-user allocations.

All of a session's services share the same compute; `with:` placement groups
are accepted and ignored. A top-level `region: uk` (or `us-central`) pins every
session of the project there, including the ones Antioch starts for runs,
and `resources.region` still works as its spelling; a region Antioch does not
serve is refused. A top-level `cloud: gcp` (or `nebius`), or `resources.cloud`,
pins the cloud the same way, and combines with `region`. Without a pin, placement prefers compute that is free now over compute that can grow to hold the session, and within each ranks regions by measured latency in 10 ms bands. If compatible compute is temporarily unavailable, the session waits; if no region supports the requested resources, Antioch refuses the request. Inspect the selected session's region rather than assuming every session lands in the same place.

Omitted CPU/memory means no request or limit; declared values reserve and cap
that service's resources (cores or milli-units, quantities such as `4Gi`).

Use the schema for `stop_grace_period`, `shm_size`, `tmpfs`, `user`, and
permitted `ipc`, `cap_add`, and `devices` values. Restart defaults to `never`;
`on-failure` permits three retries, and `always` restarts after any exit.

## Routes

```yaml
ports:
  - name: viewer
    port: 8080
    protocol: tcp
    direction: client-to-service
```

Ports are named mappings, not Compose port strings. TCP is default; UDP is
supported. `client-to-service` exposes a service to the connected client;
`service-to-client` forwards to a registered client listener. Service names
resolve declared service routes; there is no public service IP. Names and
endpoints must be unique and platform routes are reserved. Use
[sessions](sessions.md) to bind and serve routes.

Isaac services show the native WebRTC stream in Mission Control. To show a
Viser app instead, declare its TCP `client-to-service` port and select it
with `viewer: {type: viser, port: PORT_NAME}` on the service. Use `viewer: {type: omniverse}` to explicitly choose the native stream without a port. Each service has one selected viewer, and Mission Control's **Viewer service** picker can follow active work or pin a service. Base compute has no implicit native video viewer.

A Viser service must start a Viser 1.1-or-later server on the declared port. Its scene and controls belong to that app; Antioch does not add simulation controls automatically. Access is restricted to the session owner. A five-minute viewer ticket refresh can reconnect the browser while the service keeps running. Rerun telemetry is separate from this interactive viewer.

For old manifests, move `x-antioch.viewer` onto the service and remove the retired `runner` field. History remains readable, but revisions using the removed extension need a new valid revision before running again.

## Source sync

```yaml
sync:
  - source: src
    target: /workspace/project/src
  - source: assets
    target: /workspace/project/assets
    exclude: ["*.tmp", "cache/**"]
```

A mapping copies one project-relative `source` (`.` for the project root)
onto an absolute `target` at or below `/workspace/project`; targets must not
overlap within a service. A source may start with `../` to reach code beside
the project, such as `source: ../robot_src`; it must exist where the command
runs. Files your `.gitignore` excludes are skipped even when a mapping names
them, reading ignore files as git does in the repository holding each source,
as are the built-in floor (VCS metadata, virtual environments, caches,
`outputs/`) and the mapping's own `exclude` patterns;
`.dockerignore` does not filter a mapping. Mapping exclusions do not support `!` negation. A symlink is copied as a link only when its target remains inside that mapping; other symlinks are skipped with a warning. If a remote folder conflicts with a local file, sync displaces it to `NAME.antioch-displaced-ID` instead of deleting the folder. Interrupted sync keeps completed transfers; the next command sends what remains.

Mappings copy files one way and never change images or revision identity;
[sessions](sessions.md) says when commands copy them. A service with no
mapping runs from its image alone, so put files a service command needs at
start in the image or under a mapping, and restart the service after editing
them. The generated `.dockerignore` is the reverse allowlist: `*` keeps synced
source out of the build, and a line such as `!requirements.txt` admits a file
the Dockerfile copies. Editing anything the build does not admit keeps the
image and the running session.

A schema 5 manifest's `watch` rules are read as mappings of the whole watched
path; their restart and exec actions are dropped with a coded notice. For
named scenario/case selections, use [suite YAML](suites.md).

Use [environment setup](environment.md) for build recipes, [sessions](sessions.md) for live sync and routes, and [scenario design](../../scenario-design/SKILL.md#inputs-and-execution-policy) for decorator service/profile/restart policy. [Antioch platform](../SKILL.md#capability-guides) links the other capabilities.
