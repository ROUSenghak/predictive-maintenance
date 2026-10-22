# First MLOps exercise: experiment tracking

The research pipeline already writes configurations, metrics, predictions and
provenance. This exercise puts the existing matched FD001 history comparison in
MLflow so you can inspect those records together. It does not train a model.

## 1. Understand the records before importing

| Question | Source | MLflow concept |
|---|---|---|
| What settings were used? | Each fold's model `config.json` | Parameters |
| How well did it perform? | `summary.csv`, checked against `predictions.csv` | Metrics |
| Where is the supporting evidence? | Predictions, folds, per-engine errors, configuration files | Artifacts |
| Which data/code produced this? | `manifest.json` | Provenance tags and archived manifest |

One parent run represents the archived study. Three child runs represent the
30-, 50-, and 70-cycle procedures. Each child summarizes five validation folds;
it does **not** represent a single deployable model. The shared evidence on the
parent includes the wider archived study; candidate metrics are filtered to these
three comparable procedures only.

## 2. Use a separate environment

The frozen research runtime pins a Linux PyTorch build. This importer only reads
JSON and CSV and never loads the serialized predictors. It can run on macOS in a
separate Python 3.12 environment. Do not install the project itself into this
environment: its dependency metadata describes the frozen research runtime.

From the repository root, on the current Mac, for initial setup only:

```sh
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv-mlflow
.venv-mlflow/bin/python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -r environment/requirements-mlflow.txt
```

On another machine, use its Python 3.12 executable for the first command. The
tracking dependency is pinned separately. This is not a cross-platform lock of
all transitive packages. Both `.venv-mlflow/` and `.mlflow-local/` are git-ignored.
Using this environment's `python -m pip` ensures package architecture matches
its interpreter. On the current Mac, the existing Intel `uv` selected Intel
packages for a Python that normally runs as Apple Silicon; those imports failed.
The command above avoids that mixed-architecture installation. If an environment
already has those incompatible packages, rerun it with `--force-reinstall`.

## 3. Preview what will be imported

```sh
.venv-mlflow/bin/python scripts/import_mlflow_runs.py --dry-run
```

This step makes no tracking writes and does not require MLflow. It:

1. Verifies the archived manifest's artifact hashes.
2. Checks the three candidates have identical engine/cycle keys, labels and folds.
3. Recalculates the summary metrics from the predictions.
4. Checks the saved estimator settings agree across folds within each candidate.

Expected comparison (errors in cycles):

| History | Endpoints | Equal-engine MAE | Pooled RMSE | Near-failure MAE |
|---|---:|---:|---:|---:|
| 30 | 13,731 | 15.07 | 25.85 | 3.76 |
| 50 | 13,731 | 12.79 | 21.86 | 3.56 |
| 70 | 13,731 | 13.06 | 21.35 | 3.72 |

All candidates use endpoints at cycle >=70. The original 20.41-cycle baseline
MAE used a different population and is not the reference for this comparison.
The primary metric here is equal-engine MAE; choosing by pooled RMSE would give
a different ranking. These are reused development results, not fresh test evidence.

## 4. Import into local MLflow

```sh
.venv-mlflow/bin/python scripts/import_mlflow_runs.py
```

No server is required for this step. The script writes metadata to
`.mlflow-local/mlflow.db` and files to `.mlflow-local/artifacts/`, with absolute
artifact URIs. `import_kind` marks these as historical imports. Original execution
dates and the original environment remain in the tags/manifest; the MLflow run
time is the import time. Fold-specific model configurations are uploaded to the
children. Serialized model binaries remain in the source archive and are not
registered or deserialized by this exercise.

The script intentionally supports only this FD001 history-study format. It is
not a generic importer for the temporal, neural, FD003 or diagnostic runs.

## 5. View and explain the comparison

From the repository root:

```sh
.venv-mlflow/bin/mlflow server --host 127.0.0.1 --port 5001 --workers 1 --backend-store-uri sqlite:///.mlflow-local/mlflow.db --no-serve-artifacts
```

Open <http://127.0.0.1:5001>, choose `fd001-history-comparison`, expand the parent
study, and compare its three children. Display `history_length`, `endpoint_min`,
`equal_engine_mae`, `pooled_rmse` and `near_failure_mae`.

Find a parameter, a metric, an artifact and a provenance tag, and explain what
each contributes. Then answer: why does 50 cycles win on the primary metric even
though 70 cycles has lower pooled RMSE?

This is a local setup: the server and importer access the same files. For a future
remote server, use a new experiment with server-managed artifact storage and
`--tracking-uri`; existing local file URIs are not automatically migrated.

## 6. Check that your tracking is reliable

Run the import command again. It should return `already_imported` with the same
parent run ID. Run one importer at a time; the duplicate check is not a concurrent
job lock. Failed attempts stay visible and are retried as new attempts.

Stop the server with Ctrl+C and restart it with the same command. The records
should still be there. These files are your local tracking store; do not delete
them when recreating the virtual environment.

Run the focused tests:

```sh
.venv-mlflow/bin/python -m unittest discover -s tests -p test_mlflow_import.py -v
```

The tests cover tampering, incomparable endpoints, incorrect scores, import
failure/retry, stored provenance, and duplicate prevention using real temporary
SQLite tracking stores. They do not execute the Linux research test suite.

## 7. Read the implementation in learning order

Open `scripts/import_mlflow_runs.py`:

1. `read_study()` explains how source evidence becomes trustworthy run data.
2. `parameters` and `metrics` show what will be displayed for each candidate.
3. `import_study()` creates the study and candidate runs.
4. `log_param`, `log_metric`, and `log_artifact` send each kind of information.
5. Tags preserve original provenance; status and duplicate checks handle retries.

Once this is clear, the next exercise is to restore the compatible research
runtime, run one new diagnostic experiment, and add an adapter for that run's
format. Model registry, serving changes and deployment are later exercises.

## 8. Explain the results with diagnostic charts

This optional exercise uses the predictions already in the archive. It does not
train or load a model, create runs, or change the six original metrics. The new
charts are PNG **artifacts**, not new panels in **Model metrics**.

Install/update only the separate tracking environment if necessary:

```sh
.venv-mlflow/bin/python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -r environment/requirements-mlflow.txt
```

Validate the archive and the matching parent/child runs without writing anything
to the tracking store or rendering charts:

```sh
.venv-mlflow/bin/python scripts/enrich_mlflow_runs.py --dry-run
```

Then generate, attach, and verify the diagnostic package:

```sh
.venv-mlflow/bin/python scripts/enrich_mlflow_runs.py
```

The command prints the run links and a versioned path such as
`diagnostics/v1/<bundle-id>/START_HERE.txt`. Open the links in **Safari or Chrome
outside VS Code**, choose **Artifacts**, and expand that directory. The actual
bundle ID is printed by the command; do not paste the placeholder literally.
The run tag `diagnostics.latest_path` also records the latest successfully
attached package. Keep the MLflow server running while browsing.

### Read the charts in this order

On `archived-matched-history-study`, open `START_HERE.txt`, then `charts/`:

| File | What to look for | Learning exercise |
|---|---|---|
| `01_compare_history.png` | Three methods on common scales, with distinct metric definitions. | Explain why the lowest MAE and lowest RMSE need not select the same method. |
| `02_engine_*.png` | Actual and predicted RUL against cycle for selected engines. | Find a point where a method predicts too much remaining life. |
| `03_predicted_actual.png` | All saved predictions, with an exact-prediction diagonal. | Explain dots above and below the line. |
| `04_signed_errors.png` | The distribution of prediction minus actual RUL. | Explain what zero, negative, and positive errors mean. |
| `05_rul_bands.png` | Error by actual RUL band, with prediction and engine counts. | Why is this different from dividing by predicted RUL? |
| `06_engine_comparison.png` | Per-engine errors compared with 30-cycle history. | Check whether a lower average means every engine improved. |

The default trajectory examples are the lowest-error, lower-middle-ranked, and
highest-error engines under `history_50` MAE; ties are ordered by engine ID and
duplicate selections are removed for tiny fixtures. These examples are chosen
using observed errors, **not a representative sample**. View other engines with:

```sh
.venv-mlflow/bin/python scripts/enrich_mlflow_runs.py --engine-ids 1,20,50
```

Changing the selection creates another content-addressed package, preserving
the earlier package. The individual candidate runs contain their own prediction
scatterplot, signed-error histogram, RUL-band chart, and filtered data tables.

### Inspect the data behind each chart

Open or download CSVs in `tables/`:

- `summary.csv`: the same six scores, independently recomputed, plus counts.
- `predictions.csv`: every matched prediction, actual RUL, engine, cycle, fold,
  signed error, absolute error, and actual-RUL band; no downsampling or clipping.
- `engine_metrics.csv` and `fold_metrics.csv`: error and sample counts by engine
  and validation fold. Each fold's validation engines were excluded from its fit.
- `rul_bands.csv`: groups `[0,30]`, `(30,60]`, `(60,90]`, and `(90,infinity)`.
  Empty groups have blank error cells and zero counts, not a fabricated zero MAE.
- `engine_differences.csv`: candidate MAE minus `history_30` MAE for each engine.
  Negative means improvement; absolute differences <= 1e-9 cycles count as ties.
  This table is omitted from the reference candidate because it has no comparison
  against itself.

**Signed error = predicted RUL − actual RUL.** Positive means the model predicts
more life than actually remained. This is not itself a measured maintenance
incident. Error magnitudes are in cycles, not percentages or guaranteed bounds.

All methods use the same 13,731 engine/cycle pairs across 100 engines and five
folds, starting at cycle 70. These are reused development results, not a fresh
test or deployment claim. Repeated observations from an engine are dependent;
the diagnostic charts do not add significance tests or confidence intervals.

### Safe reruns and troubleshooting

- Repeating the identical command verifies the uploaded file hashes and returns
  `already_enriched`, without uploading duplicates or updating scores.
- A failed upload marks only a namespaced diagnostic tag as failed. The original
  run remains finished. Retry the same command to repair missing/corrupt package
  files and verify all four runs before marking the package complete.
- Run one enrichment process at a time per tracking store. Source validation,
  local rendering, and target checks happen before artifact uploads.
- Local rendering uses temporary directories inside the git-ignored
  `.mlflow-local/diagnostics/`; successful and failed attempts clean these up.
  MLflow retains the attached artifacts. Never delete your tracking database
  merely to rerender a chart.
- `manifest.json` lists file hashes, source/generator hashes, definitions, engine
  selection, and rendering versions. `provenance/` includes the source manifest,
  generator, and validator code. New code or rendering versions get a new bundle.
- If no matching parent exists, import first. If more than one matches, choose
  the intended study using `--parent-run-id <actual-parent-id>`. Incomplete,
  mismatched, or ambiguous children are rejected; the tool never guesses a run.
- `--storage`, `--source`, `--experiment`, and HTTP(S) `--tracking-uri` have the
  same purposes as in the importer. The default SQLite metadata client initially
  opens the existing database read-only; no database is created by a dry-run.
- If an old package cannot pass verification because it contains unexpected
  extra files, stop and inspect that package; the tool does not delete evidence.

To compare original scores interactively, return to **Runs**, expand the parent,
select only `history_30`, `history_50`, and `history_70`, and use MLflow's compare
view. Include `history_length`, `equal_engine_mae`, `pooled_rmse`, and
`near_failure_mae`. Do not compare the parent as if it were another model.

Run all tracking tests (separate from the frozen Linux research tests):

```sh
.venv-mlflow/bin/python -m unittest discover -s tests -p 'test_mlflow*.py' -v
```

## 9. Record one genuinely fresh diagnostic training run

The historical comparison above is an import. To learn the full tracking flow,
the repository also has a manually dispatched GitHub Actions workflow that runs
one new, small training execution in the pinned Linux research environment. It
uses only one development fold and the `mean_slope` procedure, so it is a
diagnostic execution—not a new model-selection or test result.

In GitHub, open **Actions → Fresh diagnostic training → Run workflow**. The
workflow verifies the frozen model before and after training, then uploads an
artifact named `fd001-diagnostic-<workflow-run-id>`. Download and unzip that
artifact. It contains `diagnostic-output/` and `diagnostic-training.log`.

Validate it locally without writing to MLflow:

```sh
.venv-mlflow/bin/python scripts/record_mlflow_training_run.py \
  --source path/to/diagnostic-output \
  --training-log path/to/diagnostic-training.log \
  --dry-run
```

Then record exactly that execution:

```sh
.venv-mlflow/bin/python scripts/record_mlflow_training_run.py \
  --source path/to/diagnostic-output \
  --training-log path/to/diagnostic-training.log
```

The command prints a direct run link. In that run:

- **Parameters** are the training choices, such as the window, representation,
  one-fold limit, and histogram-gradient-boosting settings.
- **Metrics** are numerical summaries calculated by the research pipeline.
- **Artifacts → execution** contains the complete configuration, predictions,
  per-fold/per-engine tables, and the newly fitted serialized predictor.
- **Artifacts → logs** contains the console training log.
- **Tags** connect the record to its original Git commit, training-data hash,
  source timestamps, and diagnostic scope.

The recorder validates every source hash before writing, downloads and hashes
every uploaded artifact before marking the run finished, and returns
`already_recorded` for an identical verified execution. It never imports or
loads the predictor. The frozen predictor under `artifacts/frozen/` is only
verified; it is not overwritten, registered, or promoted.

For UI acceptance, open the parent's comparison PNG and a candidate's diagnostic
PNG **inside MLflow**, then download a CSV and inspect its headers and rows.
An HTTP 200 or a successful upload alone does not establish that the browser
preview works. If the embedded VS Code browser remains blank, use the separate
browser; no re-import is required.

Official references: [Tracking](https://mlflow.org/docs/latest/ml/tracking/),
[Client API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html),
and [database storage](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/).
