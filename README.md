# Compact temporal features for engine remaining life

**Research question:** How much useful degradation information can compact temporal features capture, and when are engine remaining-life predictions reliable enough to support a maintenance warning?

This repository studies NASA C-MAPSS FD001 with **30-cycle windows and uncapped RUL targets**. It preserves the six original notebooks, reproduces Notebook 06, separates reusable code from research narratives, and evaluates accuracy, uncertainty, and an illustrative warning rule. It is a simulated-data research project, not a maintenance safety system.

## Verified findings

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

## Run locally

The verified Linux CPU runtime uses Python **3.13.15**, NumPy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, and PyTorch 2.14.1+cpu. `environment/baseline-runtime-freeze.txt` preserves the environment before adding tooling; `environment/requirements-lock.txt` pins the 92-package dependency closure used for research, tests, and the app. The original unpinned requirements are in `provenance/`.

From a checkout with Python 3.13.15:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pytest -q
.venv/bin/python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. The included frozen model is sufficient; retraining is not required to run the app. Only load the repository's trusted serialized model artifacts. CPU inference is intentional; CUDA is not needed. Paths are resolved from the repository or `PREDICTIVE_MAINTENANCE_ROOT`, with no personal Drive paths.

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

## Evaluation protocol

Engine identity determines partitions before any normalization. Five outer folds use seed 42; each outer training fleet has a separate 64/16 inner split for neural epoch selection. Scaling and the near-constant feature filter are fitted only on the relevant training partition. Labels, engine ID, age, and future measurements are excluded from predictor features. Full-trajectory development windows use cycles `t−29..t` and target `T−t`.

Mean fold RMSE, pooled RMSE, equal-engine MAE, and near-failure MAE are distinct reported metrics. Paired bootstrap intervals resample engines within fitted folds; they omit retraining and selection uncertainty. These are reused development folds. The final model uses 60 training engines, retaining 20 for calibration and 20 for complete trajectory replay; it is not refitted on calibration engines.

The warning triggers after three consecutive predictions ≤30 cycles, latches thereafter, and requires 30 real observations. Lead 10–60 cycles is labelled timely, >60 premature, 1–9 late, and no warning before failure missed. For endpoint histories shorter than 30, repeat the first observation on the left; none of the official FD001 test histories required padding. Synthetic tests cover the policy, not its predictive accuracy.

The official test is evaluated only after a timestamped hash-checked freeze, with predictions saved before opening RUL labels. Original Notebook 01 had historically loaded test files to inspect shapes; the audit found no prior modeling use. Do not describe the test labels as never opened historically.

## Repository map

| Location | Purpose |
|---|---|
| `notebooks/01*`–`06*` | Original notebooks, byte-for-byte preserved |
| `notebooks/07*`–`11*` | Executed audit, temporal, neural, reliability, and final-test narratives |
| `src/fd001/` | Validation, splitting, preprocessing, features, models, evaluation, uncertainty, warnings, artifacts, CLI |
| `configs/` | Fixed development and smoke configurations |
| `artifacts/baseline-audit/` | Preserved Notebook 06 reproduction and audit checkpoint |
| `artifacts/temporal/`, `neural/` | Configs, folds, engine/cycle-keyed predictions, fitted models, metrics, histories, timings, hashes |
| `artifacts/reliability/`, `frozen/`, `official_test/` | Final split, calibration, replay, frozen procedure, separate official results |
| `provenance/investigation/` | Unchanged exploratory package, kept separate from new results |
| `app/`, `tests/`, `.github/workflows/` | Streamlit replay, local checks, basic CI configuration |
| `reports/` | Technical report, figures, diagnostics, résumé/interview notes, validation evidence |

## Colab and remaining limits

Upload or clone the repository into Colab, change to its root, and run `!python scripts/colab_setup.py`. Then prefix the documented `.venv/bin/python ...` commands with `!`. The helper installs an isolated Python 3.13.15 environment through uv instead of changing the hosted kernel's numerical packages; run `!.venv/bin/python scripts/execute_notebooks.py` to execute narratives in that interpreter. See [uv's environment documentation](https://docs.astral.sh/uv/pip/environments/). Hosted Colab execution and a fresh remote package installation have not been verified in this session; local execution is verified. A machine with the exact pinned Python/runtime remains the reference.

The project does not cover new fleets, other C-MAPSS subsets, real engines, distribution-shift guarantees, a broad architecture search, cost-optimal warnings, or maintenance savings. Cloud deployment is optional and has not been performed. CI configuration is included; only local checks, not a remote CI service run, have been verified.
