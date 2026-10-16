# FD001 audit and baseline reproduction

Status: **read-only source audit and baseline reproduction completed; repository implementation pending the missing investigation package.** The six original notebooks and saved experiments have not been modified. Official test inputs and labels were not read during this audit.

## Scope and missing evidence

Read all source cells in Notebooks 01–06, the available experiment configurations and prediction tables, Notebook 06's embedded audit record, the project proposal PDF, and the raw dataset README. The proposal is a research plan, not an investigation results package. No separate investigation package was found in the workspace, local repository history, or accessible local attachment locations. Its filename/location has been requested. Therefore its implementation, environment differences, and slope/shuffle results cannot yet be verified. The hypotheses in the task are not treated as established results.

The audit evidence is in this separate directory; the project repository remains unchanged. This is a checkpoint, not delivery of the requested seven-stage portfolio project.

## Audit findings

| Check | Evidence and implication |
|---|---|
| Raw training data | 20,631 rows, 100 engines, 26 columns; lifetimes 128–362 cycles; no missing values or duplicate engine/cycle keys. Training-file hash agrees with Notebook 06. |
| Engine separation | The original 80/20 split and all five outer 80/20 folds are disjoint. Each outer training group splits into 64 inner training and 16 inner validation engines. |
| Preprocessing | Recomputed Notebook 01's feature rule and StandardScaler from its training engines. Saved scaler mean and scale match exactly. All ten Notebook 06 preprocessing records match their allowed inner or outer training engine sets and the raw data. |
| Features | 17 retained measurements comprise 15 sensors and 2 settings. Engine ID, age, failure cycle, and RUL are excluded from the baseline model inputs. Feature selection uses float64 population SD > 1e-8; scaling fits float32 rows. |
| Windows and targets | Reconstructed every saved training and validation window: zero difference in all 14,207 training and 3,524 validation windows. Metadata and uncapped targets agree exactly. Each window contains cycles t−29 through t and uses target T−t. |
| Future information | Lifetime is used to construct retrospective labels. Predictor construction uses only measurements through the endpoint; full-lifetime scaling used in exploratory plots is not the model preprocessing. |
| Prediction identifiers | Notebook 06 contains exactly 17,731 unique engine/endpoint pairs, with one outer fold per engine and labels matching raw lifetimes. Earlier prediction files contain 3,524 unique pairs. |
| Saved provenance | Every recorded source hash in the available Notebook 02–05 experiment configurations matches. Notebook 06's recorded upstream notebook hashes match. |
| Metrics | Independently recalculated saved overall MAE, RMSE, and equal-engine MAE for available Notebook 02–05 runs; no mismatch. Reconciled Notebook 06 pooled metrics. Mean fold RMSE and pooled RMSE are distinct. Neural seed aggregation averages scores, not predictions. |
| Epoch selection | Notebooks 02 and 03 select checkpoints on the same validation engines used to report performance. This is exploratory selection bias, not engine-overlap leakage. Notebook 06 uses inner engine validation and refits on all outer training engines for the selected epoch count. |
| Development reuse | The 100 training engines have already informed exploratory choices. New cross-validation on them is development evidence, not an untouched confirmation study. |
| Official test history | Notebook 01 loads test inputs and the RUL file and displays their shapes; no identified modeling path uses their labels. Later notebooks do not read official test files. Do not describe the labels as never opened historically. This audit did not open them. |
| Dependencies | requirements.txt is unpinned. The available project .venv matches the notebooks' recorded core versions. The separate investigation environment is unavailable for comparison. |
| Artifact persistence | Notebook 06 embeds predictions, configurations, preprocessing statistics, and histories but does not persist fitted estimators. Reusable inference artifacts must be added in the implementation stage. |

## Newly reproduced baseline

Executed copied source cells from Notebook 06 in a separate process, without executing notebook file-writing cells or changing original notebooks. A first-fold, one-seed, two-epoch smoke test passed before full execution. Then ran all five folds and three LSTM initialization seeds, retaining the original architecture, optimizer, early-stopping rule, fold memberships, and HGB configuration. Full execution took approximately **2.82 minutes** on the current CPU runtime, compared with the original embedded record's 218.45 seconds. Timing differences are not an algorithmic speed claim.

HGB settings: squared-error loss, 200 iterations, learning rate 0.05, 15 leaves, minimum leaf size 20, L2 regularization 1.0, random state 42, automatic early stopping disabled. LSTM: one 32-unit layer, 16-unit ReLU head, Adam 0.001, batch 64, maximum 40 epochs, patience 7, gradient norm limit 1, training-only target normalization, initialization seeds 42/43/44 and fixed batch-order seed 42. Epochs are selected on inner engines and transferred to a fresh outer-training fit.

| Procedure | Mean fold RMSE | Pooled RMSE | Equal-engine MAE | Near-failure MAE |
|---|---:|---:|---:|---:|
| Latest-reading HGB | 37.746 | 38.062 | 25.527 | 7.251 |
| Full-summary HGB | 33.107 | 33.373 | 20.670 | 4.014 |
| LSTM seed 42 | 37.485 | 37.760 | 24.510 | 5.572 |
| LSTM seed 43 | 38.859 | 39.245 | 25.152 | 6.219 |
| LSTM seed 44 | 37.628 | 38.112 | 25.567 | 5.168 |

All values are cycles. Targets are uncapped; predictions are unclipped. Near failure means actual RUL 0–30 inclusive. Maximum prediction difference from the original embedded values is below 6e-14 cycles for both HGB models and all three LSTMs after CSV serialization. All 15 selected LSTM epochs agree with the original record. The incidental Ridge reproduction differs by at most 7.7e-6 cycles; it is not central to the requested baseline.

**What was tested:** repeatability of the inherited implementation in the available environment. **Supports:** the recorded HGB and LSTM baseline results are reproducible here, and summaries improve this HGB configuration over latest readings. **Does not establish:** which summary components cause the improvement, universal superiority over neural models, new-data confirmation, or maintenance safety. **Decision:** retain these folds and settings as the explicit reference for the controlled ablations.

## Diagnostics calculated from the original predictions

For summary HGB, actual RUL >100 comprises 7,633 windows (43.05%) and 79.72% of total squared error. MAE is 33.62 cycles in this range versus 4.01 at RUL≤30. Mean signed error is −12.39 cycles at >100 and +1.73 near failure. Positive signed error means overestimating life.

**Supports:** long-horizon observations dominate squared error for this fitted model. **Does not establish:** irreducible error or that capping the target is warranted. **Decision:** keep the uncapped task and report stage-specific error and squared-error contributions.

An explicitly uncalibrated diagnostic using the mean of the three original LSTM predictions ±1.96 times their sample standard deviation covers 43.35% of windows; mean width is 37.04 cycles. Equal-engine coverage is 44.29%. These are descriptive overlapping-window statistics; 1.96 is a diagnostic convention, not a justified 95% prediction-interval construction.

**Supports:** this particular seed-disagreement band is not adequate as a nominal 95% interval. **Does not establish:** failure of every ensemble uncertainty method, an independent coverage estimate, or the contents of the missing investigation package. **Decision:** use independent engine calibration and specify the prediction target before selecting an uncertainty method.

## Implementation sequence after the source-reading prerequisite is satisfied

1. Add a portable Python package for data validation, splits, preprocessing, windows/features, models, evaluation, uncertainty, and experiment records. Preserve Notebooks 01–06. Pin dependencies and record source/data hashes, seeds, configurations, membership, runtime, predictions, and fitted artifacts.
2. Add focused tests for engine isolation, training-only preprocessing, endpoint alignment, future-invariance, feature arithmetic, shuffled-history invariants, and inference reload. Run a small complete smoke experiment.
3. Compare all eight requested HGB representations on the inherited five folds. Repeat the earlier-29-cycle shuffle for three fixed seeds, applying one permutation across sensors per window, preserving the latest reading, mean, and population SD, and recomputing slopes. Retrain each representation. Use paired engine differences and conditional bootstrap intervals that omit refitting uncertainty.
4. Compare the inherited LSTM, means-and-slopes MLP, and hybrid LSTM with the same inner engine memberships, three initialization seeds, fixed limited search budgets, training-only normalization, and early stopping. Measure selection plus refit time, warmed inference under a documented batch/thread policy, and artifact size.
5. Define an uncertainty estimand before calibration: a single prespecified endpoint per engine and simultaneous trajectory coverage are different tasks. Use disjoint parameter-training, calibration, and evaluation engines. Account explicitly for historical development reuse; report empirical performance if a formal guarantee is not defensible. Never calibrate on overlapping windows as independent units.
6. Select the final procedure using a stated primary development metric and accuracy/reliability/computation tradeoffs. Save a timestamped freeze of features, training, uncertainty, warning rule, metrics, and short-history policy before official test evaluation. Score one last observed window per test engine. Implement NASA's asymmetric score with prediction minus truth, denominator 13 for negative errors and 10 for nonnegative errors.
7. Replay complete held-out development trajectories for warning lead time, premature warnings, and misses. Build a small Streamlit app that exposes only observations up to the selected cycle to inference. Label true RUL as retrospective evaluation information. Add executed narrative Notebooks 07 onward, CI, a technical report, README, and verified résumé/interview material.

These stages are **pending**, not completed experiments. The official test has not been evaluated or used to choose any procedure in this audit.

## Evidence files and reproduction

- audit_manifest.json: original hashes and available dependency versions.
- notebook06_record.json: decoded original embedded record, including original configurations and folds.
- reproduction_comparison.csv: original-versus-new comparison and newly computed metrics.
- reproduced_original06_predictions.csv: fresh engine/cycle-keyed predictions.
- reproduced_original06_durations.csv, reproduced_original06_learning.csv, reproduced_original06_timings.csv: fresh training records.
- saved_artifact_checks.json: saved-source and metric checks.
- original06_error_ranges.csv: explicitly original-prediction diagnostics.
- smoke_original06_predictions.csv and reproduction.log: smoke/full execution evidence.

From the project root, using its existing environment:

```sh
.venv/bin/python ../fd001-audit/reproduce_original06.py . ../fd001-audit/repeat
```

This audit script reuses the original notebook source and is not the reusable production pipeline requested for Stage 2. As in the original Notebook 06, fitted estimators are discarded after prediction; the final artifact-saving implementation remains pending.

## Method references for the next stage

Split conformal uses a calibration-score order statistic corrected for finite sample size. Its marginal coverage statement needs suitable exchangeability and separation from fitting; it does not automatically ensure life-stage conditional coverage or coverage for every point of a trajectory. [Angelopoulos and Bates, Sections 1.1 and 3](https://arxiv.org/html/2107.07511v6).

The NASA score penalizes overestimation more strongly than an equal-sized underestimation. Its value is a benchmark loss, not an observed maintenance cost. [Saxena et al., Section VII](https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf).
