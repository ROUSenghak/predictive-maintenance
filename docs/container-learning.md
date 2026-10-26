# Learn container packaging and integration CI

This milestone packages the existing frozen model and replay into two runnable
services. You can build, inspect, test, and stop them using the same commands
locally and in GitHub Actions. Training and archived research results remain separate.

## What the pieces do

| Piece | What you learn in this project |
| --- | --- |
| `Dockerfile` | A recipe with a shared Python runtime and two final targets: `api` and `ui`. |
| Image | The built filesystem containing code, dependencies, and the files that service needs. |
| Container | A running instance of an image, with its own processes and network address. |
| `compose.yaml` | Starts the two containers together and supplies ports, service networking, and startup ordering. |
| `.dockerignore` | Allows only necessary inputs into the build context, excluding virtual environments, secrets, and unrelated experiments. |
| Health check | Periodically asks whether a service responds; Compose waits for the API before starting the UI. |
| Container CI | Builds and exercises the packaged system after a code change; it complements the existing Python and MLflow tests. |

Your browser connects to `localhost:8501`. Streamlit's Python process connects
to `http://api:8000` inside the Compose network. Here `api` is the service name;
`localhost` inside the UI container would refer to the UI container itself.

The API loads the model once in a single worker. It contains all source files
listed in the freeze manifest because startup checks their hashes, even though
many of those modules are not needed for serving. The UI contains the original
FD001 training-fleet file for historical replay and only the data-loading part of
the package. It has no model artifacts. Both images reuse the existing inference
requirements, so some shared packages are unnecessary for an individual service;
this keeps one tested dependency definition for this first container milestone.

## First run on your Mac

1. Install Docker Desktop using the [official Mac instructions](https://docs.docker.com/desktop/setup/install/mac-install/).
   Choose the installer matching your Mac's chip. Open Docker Desktop and finish
   its first-run setup. The setup may require interaction on your computer.
2. Open a terminal in the repository root. Confirm the engine is reachable:

   ```sh
   docker version
   docker compose version
   ```

   `docker version` should report both a client and a server. A client alone is
   insufficient to build or run containers.
3. Build and start the application:

   ```sh
   docker compose up --build
   ```

   The first build downloads the base image and dependencies. Later builds reuse
   cached layers. Open <http://localhost:8501> for Streamlit and
   <http://localhost:8000/docs> for the API.

No host virtual environment activation is needed. The image supplies Python
3.13.15 and the inference dependencies. Ports are bound to the host's loopback
interface for this local demonstration.

## Verify the packaged release

For a detached run that exits with failure if readiness takes too long:

```sh
docker compose up --build -d --wait --wait-timeout 180
docker compose ps
python3 scripts/smoke_containers.py --check-compose
```

The host needs Python 3.10+ for this standard-library-only checker. It reads the
raw engine-4 observations, frozen hashes, and archived replay predictions from
the checkout. It never loads a model or calculates expected predictions by
calling the service under test.

The checks cover:

- API identity and health, Streamlit health, frozen bundle and source hashes.
- Predictions at cycles 30, 70, and the final endpoint, compared with archived
  values using absolute tolerance `1e-10` and zero relative tolerance.
- Every returned prediction and warning through those endpoints, with no missing
  or future cycles; early-history padding at cycles 1 and 29.
- Identical predictions and warnings when selecting a different sensor.
- HTTP 422 for empty histories, histories starting late, and retrospective labels
  included among measurements.
- A real `ReplayClient` call from inside the UI container to `http://api:8000`,
  checked against the host's independent archive.
- Non-root execution and package boundaries in both containers.
- Streamlit AppTest inside the UI image, using the real API across early,
  intermediate, and final cycles, different sensors/engines, and evaluation mode.

Omitting `--check-compose` lets the same checker target ordinary running Python
services. It explicitly reports that container checks were not performed.

AppTest verifies application execution and its component state. It does not
render a browser page. Review the charts at desktop and narrow widths separately:
check cycles 1, 29, 30, 70, and the final cycle; change the sensor and engine;
enable and disable retrospective evaluation; confirm chart labels, window shading,
and navigation remain readable. A successful health endpoint alone cannot show this.

## Logs, rebuilding, and shutdown

```sh
docker compose logs --tail=100 api ui
docker compose logs -f api
docker compose up --build -d --wait --wait-timeout 180
docker compose down --timeout 20
```

The rebuild command incorporates source changes because this deployment does not
bind-mount your checkout. `Ctrl+C` stops attached execution; `docker compose down`
removes this project's containers and network. It retains built images for reuse
and does not change the repository, data, or model artifacts. No persistent data
volumes are created by this Compose file.

For a clean build that bypasses cached layers:

```sh
docker compose build --pull --no-cache
docker compose up -d --wait --wait-timeout 180
python3 scripts/smoke_containers.py --check-compose
docker compose down --timeout 20
```

## Troubleshooting

| Symptom | What to inspect |
| --- | --- |
| `docker: command not found` | Install Docker Desktop and ensure its CLI is on your PATH; reopen the terminal if necessary. |
| Cannot connect to Docker daemon | Open Docker Desktop and wait for its engine to start. |
| Port already allocated | Stop the previously started local service, or use alternate host ports below. |
| Build cannot find a compatible wheel | Read the package/platform error. The build deliberately requires wheels and retains the frozen dependency versions; do not loosen pins to hide the failure. |
| API unhealthy | Read `docker compose logs api`; hash mismatch, missing files, or incompatible numerical dependencies intentionally prevent startup. |
| UI cannot connect to API | Check API health and the UI's `PREDICTIVE_MAINTENANCE_API_URL`; it should be `http://api:8000` within Compose. |
| Golden prediction mismatch | Inspect model hash, architecture, and dependency versions. Do not update expected values or increase tolerance just to make CI pass. |

Alternate host ports leave internal service networking unchanged:

```sh
API_PORT=8001 UI_PORT=8502 docker compose up --build -d --wait --wait-timeout 180
python3 scripts/smoke_containers.py --api-url http://127.0.0.1:8001 --ui-url http://127.0.0.1:8502 --check-compose
API_PORT=8001 UI_PORT=8502 docker compose down --timeout 20
```

Open <http://localhost:8502> in that case. Keep any unrelated running services intact.

## What GitHub Actions does

The **Container checks** workflow runs on pull requests, pushes to `main`, and
manual dispatch. Each matrix job uses a fresh native Linux runner: AMD64 on
`ubuntu-24.04` and ARM64 on `ubuntu-24.04-arm`. It validates Compose configuration,
builds both images, waits up to 180 seconds for health, and executes the smoke
checker with container probes. Failures print bounded service logs; cleanup runs
even if a preceding step fails. The overall job has a 25-minute timeout.

The existing research and MLflow workflows remain separate. This workflow needs
no deployment credentials and does not publish images. After committing and
pushing the change, inspect both architecture jobs in the repository's Actions
tab before describing container CI as verified on your resume.

The base is the multi-platform digest for `python:3.13.15-slim-bookworm`, verified
against Docker Hub on 2026-10-26. The manifest includes AMD64 and ARM64. Docker
selects the host architecture; no AMD64 emulation is forced on Apple Silicon.
Existing direct package versions are pinned, but transitive dependencies and the
Debian package repository are not completely locked. This packaging is not a
claim of bit-for-bit rebuilds or cross-hardware training reproducibility.

References: [Compose readiness ordering](https://docs.docker.com/compose/how-tos/startup-order/),
[bounded Compose startup](https://docs.docker.com/reference/cli/docker/compose/up/),
and [GitHub runner architectures](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).

## Verification status at implementation

- Registry inspection confirmed the pinned image digest and its AMD64/ARM64 manifests.
- Pip dependency-resolution dry runs succeeded for CPython 3.13 Linux AMD64 and
  ARM64 with the existing pins and binary wheels only. Resolution is not a Linux
  installation or execution test.
- Local tests passed: **92 passed**, using
  `.venv/bin/python -m pytest -q tests/test_container_smoke.py tests/test_api.py tests/test_api_client.py tests/test_app.py tests/test_replay_state.py`.
- The smoke command passed against locally launched FastAPI and Streamlit services
  on ports 18000/18501. The UI AppTest probe also passed against that real API.
  These were Python processes on the host, not containers.
- Compose validated against the official Compose JSON schema; the workflow passed
  actionlint 1.7.7. BuildKit's Dockerfile parser accepted the Dockerfile, and Moby's
  ignore matcher confirmed inclusion of 27 required paths and exclusion of 14
  representative unwanted paths. These static checks do not substitute for a build.
- Frozen model, preprocessing, configuration, source hashes, and numerical package
  versions passed the existing inference-bundle verifier. `git diff --check` passed.
- Docker Desktop/CLI was unavailable in the implementation session. A clean
  Docker build, local container execution, shutdown, and native Apple Silicon
  runtime behavior still require the commands above.
- GitHub Actions has not been triggered by this local implementation. Its Linux
  build and execution results remain pending an actual workflow run.
- Browser automation was unavailable; desktop and narrow browser rendering
  remain a manual acceptance check.
