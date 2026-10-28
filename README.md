# Compact temporal features for engine remaining life

**Research question:** How much useful degradation information can compact temporal features capture, and when are engine remaining-life predictions reliable enough to support a maintenance warning?

This repository studies NASA C-MAPSS FD001 with **uncapped RUL targets**. The frozen benchmark and demonstration use 30-cycle windows; subsequent development studies compare 30-, 50-, and 70-cycle histories on matched endpoints. It preserves the six original notebooks, reproduces Notebook 06, separates reusable code from research narratives, and evaluates accuracy, uncertainty, and an illustrative warning rule. It is a simulated-data research project, not a maintenance safety system.

## FD001 verified findings

Five-fold engine-level development evaluation, 100 engines and 17,731 eligible endpoints; all errors below are cycles. Neural values average three initialization-seed scores.

| Model | Mean fold RMSE | Pooled RMSE | Equal-engine MAE | MAE at RUL ≤30 |
|---|---:|---:|---:|---:|
| Latest-reading HGB | 37.75 | 38.06 | 25.53 | 7.25 |
| Full-summary HGB | 33.11 | 33.37 | 20.67 | 4.01 |
| **Means-and-slopes HGB** | **32.75** | **33.01** | **20.41** | **4.00** |
| Summary MLP | 32.24 | 32.45 | 20.24 | 6.51 |
| Original LSTM | 37.99 | 38.37 | 25.08 | 5.65 |
| LSTM + summaries | 33.60 | 33.94 | 21.07 | 5.75 |

- Chronological slopes improve this fixed HGB configuration. Shuffling earlier observations while preserving the latest reading, means, and SDs worsens full-summary pooled RMSE to **39.02–39.08** across three shuffle seeds. Means alone are insufficient: RMSE 43.94.
- The MLP has the best observed equal-engine MAE. The predeclared **0.5-cycle simplicity tolerance** selects means-and-slopes HGB; its near-failure error and training cost are lower. The MLP is faster at inference and smaller on disk. The tolerance is an engineering choice, not proof of equivalence.
- RUL >100 accounts for **43.05% of windows but 80.18% of squared error** for means-and-slopes HGB. Good near-failure averages do not imply reliable long-horizon predictions.
- In a separate 60/20/20 fit/calibration/evaluation split, a nominal 90% trajectory band covers **19/20 engines** but is **315.26 cycles wide**. A sampled-endpoint band covers **17/20** and is **75.29 cycles wide**. Historical development reuse prevents a clean coverage guarantee. The app therefore displays **no calibrated interval**.
- The illustrative warning rule triggers 17–36 cycles before failure on all 20 complete replay engines (median 22.5), with no observed misses or premature warnings under the stated definitions. This small reused simulation sample cannot establish safety or savings.

**Frozen official endpoint test:** MAE **20.11**, RMSE **30.71**, NASA asymmetric score **1,312,520.04** (sum, uncapped targets). The poor asymmetric score matters: two severe overestimates contribute **99.15%** of it. The model was not changed after this result. This test uses one last observed window per engine and cannot support an observed full-life warning replay.

Read the [technical report](reports/technical_report.md), [interview explanation and résumé bullets](reports/portfolio_notes.md), and [complete metric table](reports/development_comparison.csv). The [freeze record](artifacts/frozen/freeze.json) precedes the [official access record](artifacts/official_test/access_record.json).

![Temporal ablation](reports/figures/temporal_ablation.png)

## Subsequent FD001 development: Notebooks 12–13

These studies follow the frozen official test and do not replace its model or results. Notebooks 02–05 were exploratory single-split comparisons; Notebooks 06–10 used engine-level development evaluation; Notebook 11 records the frozen official endpoint benchmark. Later development scores answer separate questions.

- **Error diagnosis (12):** means-and-slopes HGB MAE is 4.00 cycles at RUL 0–30, 16.52 at 31–100, and 33.49 above 100. Intermediate-life overestimation and pooled long-horizon underestimation are hidden by the overall average bias. These retrospective stages are not inputs available at prediction time.
- **Age and nested tuning (13):** on the original 17,731 endpoints, equal-engine MAE is 20.41 for the baseline, 21.04 with age, 20.50 with tuning, and 20.81 with joint age/tuning selection. None improves the primary point estimate.
- **Longer history (13):** on **13,731 matched training/evaluation endpoints at cycle ≥70**, 50-cycle history reduces equal-engine MAE **15.07 → 12.79** and pooled RMSE **25.85 → 21.86** versus the matched 30-cycle reference. Near-failure MAE changes **3.76 → 3.56**. The primary improvement appears in all five folds and 76/100 engines; its conditional paired interval is −2.91 to −1.67 cycles.

The matched 15.07-cycle reference must not be replaced by the full-population 20.41-cycle baseline when quoting the history benefit. These reused development engines support a promising candidate, not fresh confirmation. The local Streamlit demonstration retains the frozen 30-cycle, 60-training-engine model.

Inspect [Notebook 12](notebooks/12_error_analysis.ipynb), [Notebook 13](notebooks/13_hgb_improvement_experiments.ipynb), and [saved improvement metrics](artifacts/hgb-improvements-v1/summary.csv).

## FD003 replication: Notebook 14

**The fixed replication supports the longer-history benefit, with less consistency across engines and folds than FD001.** Both procedures are retrained on FD003, using five engine folds and identical fitting/evaluation endpoints at cycle ≥70. This is a representation replication on related simulated data, not direct transfer of the FD001 model.

| FD003: 100 engines, 17,820 matched endpoints | Equal-engine MAE | Pooled RMSE | Near-failure MAE |
|---|---:|---:|---:|
| 30-cycle means/slopes HGB | 22.79 | 45.10 | 4.46 |
| 50-cycle means/slopes HGB | 21.53 | 42.61 | 3.76 |

The primary difference is **−1.26 cycles**, conditional 95% paired-engine interval **[−2.07, −0.46]**. Near-failure MAE improves by 0.70 cycles, passing the predeclared +0.5-cycle allowance. Improvement occurs in **58/100 engines and 3/5 folds**, not uniformly. Long-horizon error remains substantial: above 100 RUL, 50-cycle MAE is 45.69 cycles and this group contributes 92.76% of squared error.

The timestamped protocol fixes both configurations before fitting. Official FD003 test files remain reserved; the runner rejects their file-open attempts. No app replacement, new uncertainty calibration, or maintenance-safety claim follows from this result. See [executed Notebook 14](notebooks/14_fd003_history_replication.ipynb), [protocol](artifacts/fd003-replication-v1/protocol.json), and [decision](artifacts/fd003-replication-v1/decision.json).

Reproduce into new directories, using the pinned runtime:

```sh
.venv/bin/python scripts/run_fd003_replication.py --out artifacts/repeat-fd003-smoke --diagnostic
.venv/bin/python scripts/run_fd003_replication.py --out artifacts/repeat-fd003
```

The diagnostic uses 10 engines, two folds, and five iterations and cannot produce a research conclusion. The full run fits exactly ten models, without tuning. To rebuild and execute Notebook 14 from the archived `fd003-replication-v1` results:

```sh
.venv/bin/python scripts/build_fd003_replication_notebook.py
.venv/bin/python scripts/execute_fd003_replication_notebook.py
```

Validation: **34 tests passed**, Notebook 14 executed with three inspected figures, and all 655 preserved preexisting files retained their hashes. See the [replication validation record](reports/fd003_replication_validation.json).

## Live deployment

The replay is deployed to Azure Container Apps:

- **Streamlit replay:** <https://predictive-maintenance-ui.graypond-c545f000.swedencentral.azurecontainerapps.io>
- **API health:** <https://predictive-maintenance-api.graypond-c545f000.swedencentral.azurecontainerapps.io/health>
- **Interactive API documentation:** <https://predictive-maintenance-api.graypond-c545f000.swedencentral.azurecontainerapps.io/docs>

The public deployment is a portfolio demonstration on simulated NASA C-MAPSS
data. It is not a production maintenance service or a safety recommendation.

### Deployed architecture

```text
Browser
  -> predictive-maintenance-ui (Streamlit, target port 8501)
  -> predictive-maintenance-api (FastAPI, target port 8000)
  -> verified frozen model and preprocessing artifacts
```

Both apps run in the `predictive-maintenance-env` Container Apps environment in
Sweden Central and are organized under the `predictive-maintenance-rg` resource
group. Each app uses the Consumption workload profile with a minimum of zero and
a maximum of one replica. Idle apps can therefore scale to zero; the first
request after inactivity may have a cold-start delay.

The UI learns the API location at runtime from:

```text
PREDICTIVE_MAINTENANCE_API_URL=https://predictive-maintenance-api.graypond-c545f000.swedencentral.azurecontainerapps.io
```

This Azure setting is intentionally not embedded in the image. Local Compose
supplies `http://api:8000`, where `api` is the Compose service name. Azure
supplies the deployed API address through the Container App revision. This keeps
one UI image usable in both environments.

### Container release flow

Every push to `main` runs research/inference checks, native AMD64 and ARM64
container integration checks, and the **Publish container images** workflow.
The publishing workflow builds the two Dockerfile targets and pushes public
Linux AMD64 images to GitHub Container Registry:

- `ghcr.io/rousenghak/predictive-maintenance-api:latest`
- `ghcr.io/rousenghak/predictive-maintenance-ui:latest`

It also publishes immutable tags using the full Git commit SHA. After both image
publishes and the separate data/inference and container workflows succeed, the
same workflow authenticates to Azure with GitHub OIDC and a user-assigned managed
identity scoped to this resource group. It deploys the API SHA image first,
checks `/health` and `/model-info`, deploys the UI SHA image while preserving
`PREDICTIVE_MAINTENANCE_API_URL`, and finally checks the public UI. A failed CI
or health check stops the deployment. No long-lived Azure password is stored in
GitHub.

## Run locally

### Docker Compose

With Docker Desktop installed and running, start both services from the repository root:

```sh
docker compose up --build
```

Open the replay at <http://localhost:8501> and API documentation at
<http://localhost:8000/docs>. The two images share the pinned inference runtime;
the API contains the frozen model and the UI contains the replay data. Both run
as non-root users, without mounting a host Python environment or source directory.

For a background run with a bounded readiness check:

```sh
docker compose up --build -d --wait --wait-timeout 180
python3 scripts/smoke_containers.py --check-compose
docker compose down --timeout 20
```

The smoke command uses only Python's standard library on the host. It compares
served predictions with archived evidence, checks validation and warning behavior,
and exercises the actual Streamlit client and AppTest from inside the UI container.
The **Container checks** workflow builds and tests both images on native Linux
AMD64 and ARM64 runners. It is separate from **Publish container images**, which
publishes GHCR packages but does not deploy a new Azure revision.

See the [container learning guide](docs/container-learning.md) for Docker Desktop
setup, the purpose of each component, logs, port conflicts, troubleshooting, and
the distinction between executed checks and pending container/browser verification.

### Python virtual environment

The verified Linux CPU runtime uses Python **3.13.15**, NumPy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, and PyTorch 2.14.1+cpu. `environment/baseline-runtime-freeze.txt` preserves the environment before adding tooling; `environment/requirements-lock.txt` pins the research and Streamlit dependencies. `requirements-dev.txt` additionally specifies FastAPI and the HTTP test client. The original unpinned requirements are in `provenance/`.

For API inference and the Streamlit replay on macOS, install the separate
cross-platform runtime. The frozen deployment model is the scikit-learn
`mean_slope` model, so PyTorch is not required for inference:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
PYTHONPATH=src python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```sh
source .venv/bin/activate
PYTHONPATH=src python -m streamlit run app/streamlit_app.py
```

The Linux research environment is still required for neural training and for
strict verification of every training dependency.

From a checkout with Python 3.13.15:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pytest -q
```

The replay uses two services. From the repository root, start FastAPI in one terminal:

```sh
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Start Streamlit in a second terminal, also from the repository root:

```sh
.venv/bin/python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit (or its VS Code forwarded URL). Streamlit sends HTTP requests from its Python server, so `http://127.0.0.1:8000` works when both services run in this workspace, even when your browser is on another computer. To use another API address, set the variable in the terminal starting Streamlit:

```sh
PREDICTIVE_MAINTENANCE_API_URL=http://127.0.0.1:9000/ .venv/bin/python -m streamlit run app/streamlit_app.py
```

The API must already be running at that address. Requests use a 3-second connection timeout and a 30-second read timeout. Connection failures, rejected input, and incompatible responses display an error and a **Retry** button; the UI clears prediction results and does not fall back to local inference. Metadata and replay results are fetched on each rerun; only the local data are cached.

Use **Previous**, **Next**, or the synchronized cycle slider to reveal an
engine's history progressively. The sensor chart highlights the exact observed
portion of the current 30-cycle feature window; before cycle 30 it also explains
the frozen first-observation padding policy. The default inference view hides
failure-derived values. Enable **Retrospective evaluation** to reveal actual RUL,
signed error (`prediction - actual`), and the historical true-RUL curve without
changing the API request, model prediction, or warning state.

FastAPI loads and verifies the included frozen model once at startup; retraining is not required. Streamlit retains local FD001 data for selecting observed histories and displaying retrospective truth, but model loading, normalization, predictions, and warning calculations happen in FastAPI. Only load the repository's trusted serialized model artifacts. CPU inference is intentional; CUDA is not needed. Paths are resolved from the repository or `PREDICTIVE_MAINTENANCE_ROOT`, with no personal Drive paths.

### API and replay checks

Open `http://127.0.0.1:8000/docs` for the interactive schema. `/` redirects there, `/health` reports availability, and `/model-info` identifies the model and its replay configuration.

- `POST /predict` retains its existing contract: one engine's complete observed prefix, 30–10,000 rows, returning the endpoint prediction. `scripts/call_api.py` demonstrates it.
- `POST /replay` accepts `{"history": [...], "sensor": "sensor_11"}`. Each row must contain exactly `engine_id`, `cycle`, `setting_1`–`setting_3`, and `sensor_1`–`sensor_21`. Supply 1–10,000 finite observations, with cycles starting at 1 and consecutive, for one engine. Choose the sensor from `/model-info` → `replay.sensor_names`.
- Replay returns `engine_id`, `observed_through_cycle`, `predicted_rul_cycles`, `padded_cycles`, and `model_sha256`, plus `warning_active`, `sensor`, `prediction_history` (`cycle`, `prediction`, `warning`), and `sensor_history` (`cycle`, `value`, in training-standardized units).
- Before cycle 30, the endpoint uses first-observation padding, the prediction-history list is empty, and warnings remain inactive. Later replay returns every prediction from cycle 30 through the supplied endpoint. No future measurements or retrospective labels are sent to the API.

Run the endpoint example against your running server, or run the automated checks without starting either service:

```sh
.venv/bin/python scripts/call_api.py
.venv/bin/python -m pytest -q tests/test_api.py tests/test_api_client.py tests/test_app.py
.venv/bin/python -m pytest -q
```

API tests use the real frozen model in process. Client and Streamlit tests use controlled HTTP responses, including outages and retry recovery. The frozen model and research artifacts are unchanged by this integration.

## Learn experiment tracking with MLflow

An optional, separate MLflow environment can import the archived matched FD001
30/50/70-cycle history study without loading models or changing the frozen
research runtime. The importer checks artifact hashes, matched endpoints and
metric arithmetic before recording parameters, metrics, evidence and provenance.
Follow the [step-by-step learning exercise](docs/mlflow-learning.md). This adds
historical experiment tracking; model registration and deployment are not part
of this exercise.

The same guide includes an optional diagnostics step: attach comparison charts,
engine trajectories, prediction/error plots, and supporting CSVs to the existing
runs with `scripts/enrich_mlflow_runs.py`. These appear under **Artifacts**, not
the **Model metrics** tab, and require no retraining.

## Reproduce experiments

Output directories must be new: the runner refuses to overwrite results. First run the small smoke experiments, then the full sequence. The commands below preserve the archived runs.

```sh
.venv/bin/python -m fd001.cli temporal --config configs/smoke.json --out artifacts/repeat-smoke-temporal
.venv/bin/python -m fd001.cli neural --config configs/smoke.json --out artifacts/repeat-smoke-neural
.venv/bin/python -m fd001.cli temporal --out artifacts/repeat-temporal
.venv/bin/python -m fd001.cli neural --out artifacts/repeat-neural
.venv/bin/python -m fd001.cli reliability --temporal artifacts/repeat-temporal --neural artifacts/repeat-neural --out artifacts/repeat-reliability
.venv/bin/python -m fd001.cli freeze --procedure artifacts/repeat-reliability --out artifacts/repeat-frozen
.venv/bin/python -m fd001.cli test --procedure artifacts/repeat-frozen --out artifacts/repeat-official-test
```

Measured original run durations: temporal **88.8 seconds**, neural **455.5 seconds**, reliability **2.85 seconds**, official endpoint evaluation **0.32 seconds**, excluding installation. Timing is approximate and host dependent. Temporal runs fit 55 HGB models; neural runs perform 45 inner selections and 45 fresh outer fits. Do not run these concurrently when comparing timings. A rerun after knowing the test scores is a repeatability check, not a new untouched test.

Rebuild figures and execute the saved-result narratives:

```sh
.venv/bin/python scripts/analyze_results.py
.venv/bin/python scripts/execute_notebooks.py
```

These scripts read the archived completed runs, not `repeat-*` directories. The notebook executor uses the invoking Python interpreter, executes only 07–11, and also writes HTML to `reports/notebook-html/`. Each notebook states its question, method, result, and limitations. `scripts/build_notebooks.py` recreates their source narratives; it is not necessary for normal use.

## Original FD001 evaluation protocol

Engine identity determines partitions before any normalization. Five outer folds use seed 42; each outer training fleet has a separate 64/16 inner split for neural epoch selection. Scaling and the near-constant feature filter are fitted only on the relevant training partition. Labels, engine ID, age, and future measurements are excluded from predictor features. Full-trajectory development windows use cycles `t−29..t` and target `T−t`.

Mean fold RMSE, pooled RMSE, equal-engine MAE, and near-failure MAE are distinct reported metrics. Paired bootstrap intervals resample engines within fitted folds; they omit retraining and selection uncertainty. These are reused development folds. The final model uses 60 training engines, retaining 20 for calibration and 20 for complete trajectory replay; it is not refitted on calibration engines.

The warning triggers after three consecutive predictions ≤30 cycles, latches thereafter, and requires 30 real observations. Lead 10–60 cycles is labelled timely, >60 premature, 1–9 late, and no warning before failure missed. For endpoint histories shorter than 30, repeat the first observation on the left; none of the official FD001 test histories required padding. Synthetic tests cover the policy, not its predictive accuracy.

The official test is evaluated only after a timestamped hash-checked freeze, with predictions saved before opening RUL labels. Original Notebook 01 had historically loaded test files to inspect shapes; the audit found no prior modeling use. Do not describe the test labels as never opened historically.

## Repository map

| Location | Purpose |
|---|---|
| `notebooks/01*`–`06*` | Original notebooks, byte-for-byte preserved |
| `notebooks/07*`–`11*` | Executed audit, temporal, neural, reliability, and final-test narratives |
| `notebooks/12*`–`13*` | Post-freeze FD001 error diagnosis and age/tuning/history experiments |
| `notebooks/14*`, `artifacts/fd003-replication-v1/` | Fixed FD003 replication, protocol, fitted models, predictions, and executed findings |
| `src/fd001/` | Validation, splitting, preprocessing, features, models, evaluation, uncertainty, warnings, artifacts, CLI |
| `configs/` | Fixed development and smoke configurations |
| `artifacts/baseline-audit/` | Preserved Notebook 06 reproduction and audit checkpoint |
| `artifacts/temporal/`, `neural/` | Configs, folds, engine/cycle-keyed predictions, fitted models, metrics, histories, timings, hashes |
| `artifacts/reliability/`, `frozen/`, `official_test/` | Final split, calibration, replay, frozen procedure, separate official results |
| `provenance/investigation/` | Unchanged exploratory package, kept separate from new results |
| `api/`, `app/`, `Dockerfile`, `compose.yaml` | FastAPI inference service, Streamlit replay, deployable images, and local two-service orchestration |
| `tests/`, `.github/workflows/` | Automated research, inference, container integration, diagnostic-training, and image-publishing workflows |
| `reports/` | Technical report, figures, diagnostics, résumé/interview notes, validation evidence |

## Colab and remaining limits

Upload or clone the repository into Colab, change to its root, and run `!python scripts/colab_setup.py`. Then prefix the documented `.venv/bin/python ...` commands with `!`. The helper installs an isolated Python 3.13.15 environment through uv instead of changing the hosted kernel's numerical packages; run `!.venv/bin/python scripts/execute_notebooks.py` to execute narratives in that interpreter. See [uv's environment documentation](https://docs.astral.sh/uv/pip/environments/). Hosted Colab execution and a fresh remote package installation have not been verified in this session; local execution is verified. A machine with the exact pinned Python/runtime remains the reference.

The project now includes a fixed retraining-based replication on FD003. It does not cover FD002/FD004 modeling, real engines, direct model transfer, distribution-shift guarantees, a broad architecture search, cost-optimal warnings, or maintenance savings. No prior FD003 modeling was found in the inspected repository; historical non-use elsewhere is unknown. The Streamlit and FastAPI demonstration is deployed to Azure Container Apps, and the documented GitHub Actions checks and image publication have run successfully. Cloud availability demonstrates packaging and integration; it does not expand the model's evidential or safety scope.
