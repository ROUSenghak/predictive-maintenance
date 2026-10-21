# Compact temporal information and prediction reliability

The completed experiments support a narrow conclusion: chronological trends carry useful information for this fixed boosted-tree setup, and a compact means-and-slopes representation is competitive with more complex models. Subsequent FD001 development favors longer history on matched endpoints; a fixed FD003 replication with retraining also supports a 50-cycle benefit, with heterogeneous engine and fold effects. Reliability is substantially weaker than average accuracy suggests. The frozen FD001 procedure has moderate official endpoint MAE but severe overestimation failures under NASA's asymmetric score. Its demonstration is a research replay, not a maintenance decision system.

## 1. Audit, provenance, and repeatability

All six original notebooks and the newly supplied investigation package were read before extracting implementation. The package was located as `FD001_Research_Investigation.zip`, safely extracted, and archived unchanged under `provenance/investigation/`. Its archive SHA-256 is `c4631fe75ae7728f3ba9f5dadebdc0196abce00154795feb26dbb903fac95b58`. File-level hashes are in `provenance/investigation-manifest.json`.

The training data contain 20,631 rows, 100 engines, and 26 columns. There are no missing measurements or duplicate engine/cycle keys; cycles are consecutive within engines. Lifetimes range from 128 to 362 cycles. The training file hash, matching Notebook 06 and the investigation package, is `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8`.

| Audit question | Finding and consequence |
|---|---|
| Training/evaluation engine overlap? | None in the original 80/20 split or the five Notebook 06 outer folds. Inner partitions are 64/16 engines within each outer-training set. |
| Preprocessing fitted outside training? | No identified violation in the model path. Reconstructed training scalers and feature filters match the saved records. Exploratory full-lifetime plotting transformations are not predictor preprocessing. |
| Future measurements in features? | Windows contain exactly cycles `t−29..t`; labels use eventual failure time, features do not. Predictor APIs discard label columns. |
| Window/target/identifier alignment? | All 14,207 saved training and 3,524 validation windows were reconstructed exactly. Notebook 06 has 17,731 unique engine/endpoint pairs, with correct labels and one outer fold per engine. |
| Model selection leakage? | Notebooks 02/03 reuse validation engines for checkpoint selection and reporting. Notebook 06 uses separate inner engines and a fresh outer-training refit. Earlier scores remain exploratory. |
| Metric weighting? | Recalculation agrees with stored metrics. Pooled, fold-averaged, and equal-engine metrics are explicitly distinguished below. |
| Historical test access? | Notebook 01 loads official test files to display shapes. No identified modeling path used those labels. We do not claim they had never been opened historically. |
| Saved models? | Original Notebook 06 stores embedded predictions/configuration/history, not fitted estimators. New runs persist fitted preprocessing and estimators. |

Notebook 06 was first reproduced from copied original source cells after a small smoke run. Both HGB baselines and all three LSTM seeds agree with the original embedded predictions within `6e-14` cycles after CSV serialization. All 15 selected epochs agree. The extracted implementations then reproduce the saved baseline predictions with **zero measured difference** after reading both CSVs; see [refactor_equivalence.csv](refactor_equivalence.csv). Original notebook hashes are checked in tests and [original_preservation.json](original_preservation.json).

The environment was frozen before installing demonstration/testing tooling. The core runtime remains Python 3.13.15, NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1, and PyTorch 2.14.1+cpu. The investigation trained HGB models in Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, and scikit-learn 1.8.0. Its full-summary mean fold RMSE was 32.906, versus 33.107 in the verified runtime; means-and-slopes was 32.970 versus 32.754. Those are separate experiments. Original-prediction diagnostics in the package are also distinguished from models it newly trained. Its embedded original audit record and training data match the audited sources.

**Evidence supports:** repeatability of the inherited baseline and the extraction. **It does not establish:** an untouched confirmation study or absence of all conceivable data biases. **Decision:** preserve the inherited folds/configuration, make new comparisons in one runtime, and retain the exploratory package separately.

## 2. Evaluation and training protocol

Targets are uncapped `T−t`, including zero at failure; predictions are unclipped. A 30-cycle window uses 17 retained measurements: 15 sensors and two operating settings. Near-constant filtering uses float64 population SD >`1e-8` on training rows. StandardScaler fits float32 training measurements and produces float32 windows. Summary arithmetic is float64. Age, engine identity, failure cycle, and target values are excluded from predictors. Adjacent windows overlap and are not independent observations.

Outer folds use sorted engine IDs with shuffled five-fold KFold, seed 42. Inner engine splits use NumPy `default_rng(1042 + fold)` and a 20% validation share. The complete assignments are saved. Every selected feature, scaler, target-normalization statistic, and additional neural summary scaler uses the current training partition only.

For engine `i` with `n_i` windows and error `e_it = prediction − truth`:

- **Pooled RMSE:** `sqrt(sum(e_it²) / sum(n_i))`.
- **Mean fold RMSE:** arithmetic mean of the five independently computed fold RMSEs; it is not pooled RMSE.
- **Equal-engine MAE:** average of the 100 per-engine mean absolute errors. This is the primary model-selection metric.
- **Near-failure MAE:** pooled absolute error where true RUL is 0–30 inclusive. Each complete engine contributes 31 such windows here.

Neural headline metrics average the three per-seed scores; they are not scores of an averaged ensemble. For paired comparisons, each engine's score is first averaged across initialization seeds, then the same engines are resampled for both procedures. We use 10,000 within-fold engine bootstrap draws, seed 2042. Percentile intervals condition on the fitted folds and omit retraining, fold assignment, and procedure-selection uncertainty. Multiple comparisons and reused development folds make these exploratory intervals, not multiplicity-adjusted confirmation tests.

Every completed run saves configuration, engine memberships, prediction keys, metrics, runtime, fitted preprocessing/models, source/data hashes, and dependency versions. Neural inner-selected and outer-refitted models are both retained. A smoke run preceded full training. Focused tests cover engine separation, training-only normalization, window alignment, future invariance, summary arithmetic, shared-sensor shuffling, calibration ranks, causal warning logic, model reload, frozen artifacts, and official endpoint/label alignment.

## 3. Temporal information

All representations use HGB with squared-error loss, 200 iterations, learning rate 0.05, 15 leaves, minimum leaf size 20, L2 1.0, seed 42, and early stopping disabled. OLS slopes regress each standardized measurement on centered chronological offsets. SD is population SD.

| Representation | Dimensions | Mean fold RMSE | Pooled RMSE | Equal-engine MAE | Near-failure MAE |
|---|---:|---:|---:|---:|---:|
| Latest | 17 | 37.746 | 38.062 | 25.527 | 7.251 |
| Means | 17 | 43.483 | 43.939 | 29.293 | 11.186 |
| Latest + means | 34 | 41.163 | 41.560 | 26.949 | 8.188 |
| Latest + means + SD | 51 | 38.729 | 39.041 | 25.266 | 5.904 |
| Latest + means + slopes | 51 | 32.874 | 33.135 | 20.464 | 4.032 |
| Full summary | 68 | 33.107 | 33.373 | 20.670 | 4.014 |
| Means + slopes | 34 | 32.754 | 33.006 | 20.408 | 3.998 |
| Flattened history | 510 | 35.000 | 35.392 | 23.344 | 6.167 |
| Shuffled full summary, 3042 | 68 | 38.762 | 39.077 | 25.295 | 5.908 |
| Shuffled full summary, 3043 | 68 | 38.746 | 39.056 | 25.282 | 5.891 |
| Shuffled full summary, 3044 | 68 | 38.710 | 39.023 | 25.262 | 5.864 |

The shuffled control fixes the last observation and independently permutes the earlier 29 within each window, using the same temporal permutation across sensors. Latest values, means, and SDs are checked for invariance. Their original feature blocks are reused exactly to avoid floating-point binning effects; slopes are recomputed. Training and evaluation each reset the documented generator seed. Models are retrained on this altered representation.

Adding slopes to latest-plus-means changes equal-engine MAE by **−6.485** cycles, conditional 95% interval **[−7.730, −5.237]**; 84/100 engines improve. Adding slopes to latest-plus-means-plus-SD changes it by **−4.595 [−5.518, −3.699]**. Means-and-slopes versus full summary is **−0.262 [−0.608, 0.078]**. Full summary improves over each shuffled control by approximately **4.6 cycles of equal-engine MAE**, with all three intervals excluding zero. Full summary also improves over flattened history by **−2.674 [−3.728, −1.601]**.

**Tested:** marginal summaries, explicit chronology, and a fixed-tree flattened representation on matched folds. **Supports:** trends contain useful predictive information and compact summaries are competitive here. **Does not establish:** statistical equivalence, causal degradation mechanisms, or that all richer temporal models are inferior. The control preserves the latest reading and therefore does not eliminate every temporal cue. **Decision:** retain means-and-slopes as a compact candidate; do not assume means alone are enough.

![Paired temporal differences](figures/paired_temporal.png)

## 4. Focused neural comparison and selection

One fixed configuration per architecture, three initialization seeds (42/43/44), and the same five folds limit the search budget. All use Adam 0.001, batch 64, at most 40 epochs, patience seven, and gradient norm clipping at one. Inner RMSE selects epochs; a fresh model then fits all 80 outer-training engines for that count. The budget is the same maximum optimization opportunity, not identical elapsed time.

- LSTM: one 32-unit recurrent layer, final state → 16-unit ReLU → scalar, 7,073 parameters.
- MLP: 34 means/slopes → 64 → 32 → scalar, ReLU, 4,353 parameters.
- Hybrid: final LSTM state concatenated with 34 normalized summaries → 16-unit ReLU → scalar, 7,617 parameters.

| Procedure | Mean fold RMSE | Pooled RMSE | Equal-engine MAE | Near MAE | Mean fit seconds | Batch-1 ms | Artifact KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Means/slopes HGB | 32.754 | 33.006 | 20.408 | 3.998 | 0.615 | 2.905 | 203.4 |
| MLP | 32.240 | 32.446 | 20.236 | 6.508 | 6.728 | 0.477 | 19.1 |
| LSTM | 37.991 | 38.372 | 25.076 | 5.653 | 10.413 | 0.549 | 28.4 |
| Hybrid | 33.603 | 33.938 | 21.065 | 5.754 | 11.632 | 0.980 | 31.4 |

Fit time includes inner selection and fresh refit for neural models, and feature extraction plus fitting for HGB. Inference uses CPU/four threads on normalized windows, includes feature construction, and excludes loading, row scaling, and window construction. There are three warmups, 30 batch-one repeats, and ten batch-256 repeats. The table shows median batch-one latency across fits and compressed artifact size. Approximate shared-host timings do not establish hardware-independent speed ratios. The MLP is smaller and faster at inference; HGB's advantage is fitting cost and near-failure error, not inference cost.

Hybrid minus LSTM equal-engine MAE is **−4.011 [−5.225, −2.857]**; MLP minus LSTM is **−4.840 [−6.217, −3.530]**. Hybrid minus MLP is **+0.830 [0.152, 1.557]**. Explicit trends help the LSTM's overall score but do not justify the hybrid over the MLP in this experiment. Near-failure error does not improve with the hybrid.

Before fresh development runs, configuration specified equal-engine MAE as primary and a 0.5-cycle engineering tolerance for choosing a simpler candidate. The MLP has the best observed primary score. Means-and-slopes HGB is 0.173 cycles worse and selected by the declared priority. Its paired difference versus MLP is **+0.173 [−0.654, 0.994]**; this is not an equivalence test or proof of noninferiority. The rule and eligible candidate set are preserved in `artifacts/reliability/selection.json`.

**Supports:** a useful explicit-trend baseline and improved recurrent performance from summaries under this limited budget. **Does not establish:** the best possible neural architecture or statistical superiority of the selected HGB over MLP. **Decision:** use compact HGB for the final research procedure, acknowledge MLP's accuracy/latency/size advantages, and avoid a broad architecture search.

## 5. Reliability, life stages, and warnings

For means-and-slopes HGB, RUL >100 contains 7,633/17,731 windows (**43.05%**) and **80.18%** of squared error. MAE is **33.49** cycles there, with signed error **−12.84**, versus MAE **4.00** and signed error **+1.76** near failure. RUL >200 is only **5.72%** of windows but contributes **44.37%** of squared error. Positive signed error means overestimating remaining life. Per-engine metrics and error-ranked examples are saved; the examples are explicitly selected by rank, not presented as a representative safety sample.

The uncalibrated diagnostic `mean(LSTM seeds) ± 1.96 × sample seed SD` covers **43.35%** of development windows, with mean width **37.04** cycles and equal-engine coverage **44.29%**. This is a diagnostic failure of one construction, not a calibrated 95% interval or a rejection of every ensemble uncertainty method.

### Specified uncertainty targets

Using seed 5042, fit on 60 engines, calibrate on 20, evaluate on 20. No parameter fitting or epoch selection uses calibration/evaluation engines. The selected HGB is retained exactly for the app and official test; it is not refitted on all 100.

1. **Primary:** simultaneous coverage of all eligible cycles ≥30 in one complete engine trajectory. Each calibration engine contributes its maximum absolute residual.
2. **Secondary:** coverage at one uniformly sampled eligible endpoint per engine. Sampling is deterministic from seed `6042 + engine_id` and uses the retrospective eligible lifetime. This is not a prospective observation-stopping rule or the official test truncation process.

For nominal 90%, use order statistic `ceil((20+1)×0.9)=19`, constructing unbounded intervals `prediction ± q`. If the required rank exceeds the sample count, the valid construction is infinite; the implementation handles this and refuses a finite result. There is no window-level independence assumption within an engine.

Split-conformal's rank argument requires exchangeable calibration/test scores and a fitting/selection procedure independent of the calibration data. It gives marginal coverage for the defined prediction unit, not automatic stage-conditional coverage. Applied to one maximum score per engine, the prediction unit is an entire eligible trajectory. Here all development engines historically influenced representation/model choices, so a clean finite-sample guarantee is not asserted. [Angelopoulos and Bates, Sections 1.1 and 3](https://arxiv.org/html/2107.07511v6).

| Target | Evaluation success | Empirical coverage | Descriptive exact-binomial 95% interval | Width (cycles) |
|---|---:|---:|---:|---:|
| Entire eligible trajectory | 19/20 | 95% | 75.1%–99.9% | 315.26 |
| Sampled endpoint | 17/20 | 85% | 62.1%–96.8% | 75.29 |

Trajectory window coverage is 99.88%, which must not be confused with 95% simultaneous engine coverage. For sampled endpoints, coverage is 2/2 at RUL≤30, 9/9 at 31–100, and 6/9 above 100. Those small counts cannot establish stage-specific reliability. The descriptive binomial intervals themselves do not correct selection reuse or distribution shift.

**Supports:** engine-level calibration is implementable and exposes a width/coverage tradeoff; long-horizon uncertainty matters. **Does not establish:** useful simultaneous bands, calibrated operational intervals, life-stage guarantees, or official-endpoint coverage. **Decision:** archive bands as empirical experiments and display no calibrated interval in the application.

### Warning replay

The rule triggers after three consecutive predictions at or below 30 cycles and then latches. At least 30 real measurements are required. On complete evaluation trajectories, lead time is failure cycle minus first warning cycle. Lead 10–60 is timely, >60 premature, 1–9 late; no warning before failure is missed. A warning first issued at failure counts as missed. These declared thresholds are illustrative and are not inferred from actual maintenance costs.

All 20 held-out fitted-model evaluation engines trigger with leads **17–36 cycles**, median **22.5**. Observed timely/premature/late/missed counts are **20/0/0/0**. This split's equal-engine MAE is **22.85**, pooled RMSE **36.56**, and near-failure MAE **4.50**. A successful small replay does not establish a low fleet-wide missed-warning probability; even 20/20 independent successes would have an exact-binomial 95% lower bound of only about 83.2%, before considering development reuse.

**Decision:** expose the point-based rule as an illustrative status in the replay, without claiming maintenance savings or safe authorization to act. Complete development trajectories support this observed replay; truncated official test histories do not.

![Reliability and interval width](figures/uncertainty.png)

## 6. Frozen official endpoint evaluation

The selected 60-engine HGB, preprocessing, configuration, uncertainty display decision, warning rule, metrics, short-history policy, dependency versions, and relevant source hashes were frozen at **2026-10-16 11:17:13 UTC**. Predictions were persisted at **11:17:29 UTC**, before official RUL labels were read in this implementation. Freeze SHA-256: `fcceecf644b9fa4de50e31b495d347b2c872ce7926d1ca0fbb8a4332b83736b1`. Historical test access is disclosed above. No post-test tuning was performed.

The test uses the last observed window from each of 100 engines. Histories shorter than 30 are left-padded by repeating the first observed measurement; none required padding in FD001. No target capping or prediction clipping is applied. Label row `i` corresponds to test engine `i`; this mapping and endpoint alignment are tested.

| Metric | Frozen official result |
|---|---:|
| MAE | 20.111 cycles |
| RMSE | 30.708 cycles |
| Mean signed error | +14.815 cycles |
| NASA asymmetric score, sum | **1,312,520.038** |

NASA scoring uses `e = prediction − truth`: sum `exp(-e/13)−1` for negative errors and `exp(e/10)−1` otherwise. Tests check both sign and denominator. Overestimation receives a larger penalty than equal-sized underestimation. The sum is not divided by engine count and is not an observed maintenance cost. [Saxena et al., Section VII](https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf).

The poor asymmetric score is a material failure. Engine 23 is predicted at **251.77** cycles with true RUL **113** (+138.77); engine 1 is predicted at **235.80** with true RUL **112** (+123.80). Together they contribute **99.15%** of the NASA score. This is a post-evaluation diagnostic from the saved predictions, not a reason to alter the frozen model, cap outputs, or retune on the test. [official_endpoint_errors.csv](official_endpoint_errors.csv) preserves all contributions.

**Supports:** a reproducible endpoint benchmark with visible extreme failures. **Does not establish:** full-life warning performance, safe long-horizon predictions, or comparability to scores using capped targets/different training fleets. **Decision:** keep the result unchanged, prominently report the asymmetric failure, and frame future improvement as a new development study with fresh evaluation evidence.

![Official endpoint failures](figures/official_endpoint_failures.png)

## 7. Software, demonstration, and limits

The package separates data validation, engine splitting, preprocessing, features/windows, training/inference, metrics, uncertainty, warnings, configuration, and artifact persistence. New Notebooks 07–11 execute as saved-result narratives and include reproducible experiment commands. Models, inner checkpoints, configurations, predictions, histories, metrics, figures, and hashes are available locally. CPU runs completed in 88.8 seconds for temporal comparisons and 455.5 seconds for neural comparisons; installation is excluded.

The Streamlit application replays only the 20 complete evaluation engines. At cycle `t`, the inference API receives only the observed prefix through `t`; sensor plots hide future observations. Plot units are training-standardized measurement units and cycles. Retrospective true RUL is explicitly separate from prediction inputs. The app identifies the frozen model, uses the declared latching rule, and withholds calibrated intervals. CI configuration covers focused data/window checks, model reload, archived hashes, endpoint alignment, and app smoke behavior; local verification is recorded separately from unexecuted remote CI.

Local verification completed **19 passing checks**, all five new notebooks executed and rendered, and Chromium desktop/narrow-screen inspection with replay interactions. The app check passed again after the narrow-layout repair. Figures were inspected for labels, units, and clipping. See [validation.json](validation.json), [browser_validation.json](browser_validation.json), and the saved execution logs.

Limitations of the frozen FD001 procedure are substantive: reused development engines; three neural seeds; one architecture configuration each; no retraining bootstrap; only 20 calibration and 20 evaluation engines; no real-machine validation; no genuine maintenance cost model; no validated short-history accuracy; no hosted Colab or cloud deployment run. Section 9 adds a fixed FD003 history replication, not new validation of the frozen model or its warning rule. Pinned local execution is verified, while clean remote package installation is not. The proposal's broader industrial aspirations are not claimed as completed outcomes.

The historical audit checkpoint still says implementation was pending because the investigation package had not yet arrived. It is preserved as provenance; this report and the completed-run manifests are the current status.

## 8. Subsequent FD001 development: diagnosis and longer history

The experiments in this section were completed after the frozen official endpoint evaluation. They use training-fleet development predictions and retain the frozen model, app, and official-test result. They must not be described as improvements measured on an untouched official test.

Notebook 12 diagnoses the selected means-and-slopes HGB without fitting a new model. MAE rises from **4.00** at RUL 0–30, to **16.52** at 31–100, to **33.49** above 100. Corresponding signed biases are **+1.76**, **+10.31**, and **−12.84** cycles. These pooled tendencies repeat in sign across folds but are not universal engine-level behavior: above 100, 53/99 contributing engines have positive mean bias. Longer-lived engines contribute more windows and extreme underestimates. Actual-RUL stages are retrospective diagnostics, never predictor inputs.

Notebook 13 tests age, a bounded HGB search, and history length. It retains the five archived outer engine folds. Three inner engine folds select configurations by equal-engine MAE, with a near-failure MAE allowance of 0.5 cycles relative to the appropriate baseline. Preprocessing is rebuilt inside each training partition. The search uses eight profiles and four iteration counts; it does not establish globally optimal hyperparameters.

| Original population: 17,731 endpoints, cycle ≥30 | Equal-engine MAE | Pooled RMSE | Near-failure MAE |
|---|---:|---:|---:|
| Baseline means-and-slopes HGB | 20.408 | 33.006 | 3.998 |
| Add observed age | 21.039 | 33.612 | 3.925 |
| Nested tuning | 20.495 | 33.191 | 3.849 |
| Nested age + tuning selection | 20.813 | 33.479 | 3.757 |

None of these modifications improves the primary point estimate. Their conditional paired intervals span zero; this does not establish equivalence or rule out all useful age representations and tuning strategies.

| Matched population: 13,731 endpoints, cycle ≥70 | Equal-engine MAE | Pooled RMSE | Near-failure MAE |
|---|---:|---:|---:|
| 30-cycle history | 15.074 | 25.850 | 3.765 |
| 50-cycle history | 12.787 | 21.861 | 3.560 |
| 70-cycle history | 13.056 | 21.346 | 3.719 |
| Inner-selected history length | 12.932 | 21.239 | 3.679 |

Both training and evaluation endpoints are matched across history lengths. Compared with the matched 30-cycle reference, 50 cycles lowers equal-engine MAE by **2.287 cycles (15.2%)**, conditional 95% interval **[−2.908, −1.670]**, improving **76/100 engines and all five folds**. It reduces MAE in all three life-stage groups. Seventy cycles improves pooled RMSE more, but has worse equal-engine MAE than 50; the primary metric therefore identifies 50 cycles as the strongest observed fixed-length candidate. Inner selection chooses 50 in one fold and 70 in four, giving a separate estimate of the length-selection procedure.

The 4,000 excluded earlier endpoints change the population. Comparing 12.79 directly with the original 20.41 would exaggerate the history effect. The relevant reference is 15.07. Conditional intervals resample engines within fitted folds and omit refitting, fold-choice, and selection uncertainty; FD001 development reuse remains.

Fitting diagnostics also show limits: from 200 to 400 iterations, mean training RMSE falls while inner-validation RMSE rises for all eight no-age profiles. Seven of ten tuned selections nevertheless choose 400 iterations because selection uses equal-engine MAE and a near-failure guardrail rather than RMSE. Neither observation establishes an optimal stopping budget.

**Decision:** retain the frozen 30-cycle demonstration and official benchmark, and carry the fixed 50-cycle representation forward for a separately specified replication. Sources: [Notebook 12](../notebooks/12_error_analysis.ipynb), [Notebook 13](../notebooks/13_hgb_improvement_experiments.ipynb), [summary](../artifacts/hgb-improvements-v1/summary.csv), and [paired intervals](../artifacts/hgb-improvements-v1/paired_intervals.csv).

## 9. Fixed FD003 replication with retraining

The question is whether the 50-cycle benefit repeats when both procedures are trained afresh on FD003. FD003 retains one operating condition and adds fan degradation alongside HPC degradation. It is related simulated data, not direct transfer or real-fleet validation. [NASA dataset description](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).

The [timestamped protocol](../artifacts/fd003-replication-v1/protocol.json) fixes 30- and 50-cycle means/slopes, the inherited HGB settings, five shuffled engine folds (seed 42), training-only preprocessing, uncapped targets, and unclipped predictions. Both fitting and evaluation use endpoints at cycle ≥70. Age, labels, lifetime, and engine identity are excluded from predictors. No hyperparameter or seed selection occurs. The ten fits use the pinned CPU runtime and four threads. A runtime file-open guard rejects official C-MAPSS test input/label access; it is a defense against accidental reads, not an adversarial sandbox.

FD003 has **24,720 training rows, 100 engines, lifetimes 145–525 cycles, no missing measurements, and no duplicate engine/cycle keys**. The matched comparison contains **17,820 endpoints**, including 3,100 near-failure windows. All engines are retained; no history padding is used. Feature filtering is determined separately from each fold's training measurements: all five folds retain **18 measurements, producing 36 means/slopes features**, rather than assuming FD001's feature count.

| FD003 matched endpoints only | Equal-engine MAE | Pooled MAE | Pooled RMSE | Mean fold RMSE | Near-failure MAE |
|---|---:|---:|---:|---:|---:|
| 30-cycle means/slopes HGB | 22.791 | 27.369 | 45.102 | 44.325 | 4.459 |
| 50-cycle means/slopes HGB | 21.534 | 25.970 | 42.613 | 42.166 | 3.760 |

**Predeclared decision: replication supports the benefit.** The primary difference (50 minus 30) is **−1.257 cycles**, conditional 95% paired-engine interval **[−2.070, −0.465]**. The near-failure difference is **−0.699 cycles**, passing the allowance of at most +0.5 cycles. This is an engineering guardrail, not a validated safety criterion. Improvement occurs in **58/100 engines and 3/5 folds**, compared with 76/100 and 5/5 in the prior FD001 development comparison. The effect is heterogeneous; a favorable aggregate is not universal improvement.

The 10,000-draw bootstrap (seed 15042) resamples paired engines within each fitted fold. It omits retraining and fold-selection uncertainty. Source/configuration hashes and the protocol timestamp precede fitting. No prior FD003 modeling use was identified in the inspected repository, but historical non-use elsewhere cannot be established. The claim is a fixed replication on another simulated subset, not a pristine real-world confirmation.

| FD003 actual RUL group | Windows | 30-cycle MAE | 50-cycle MAE | 30-cycle bias | 50-cycle bias |
|---|---:|---:|---:|---:|---:|
| 0–30 | 3,100 | 4.459 | 3.760 | +1.504 | +1.193 |
| 31–100 | 6,863 | 13.993 | 13.428 | +7.466 | +6.427 |
| >100 | 7,857 | 48.092 | 45.688 | −15.046 | −14.047 |

All three groups have lower observed MAE with 50 cycles. Long-horizon error remains the main limitation: the >100 group is **44.09% of windows but 92.76% of squared error** for the 50-cycle model. Its MAE of 45.69 cycles remains substantial. These true-RUL groups are retrospective and cannot select a correction at inference.

![Matched fold comparisons, shown separately for FD001 and FD003](figures/fd003_replication/matched_folds.png)

The prior FD001 matched reference is 15.07 → 12.79 engine MAE; the FD003 comparison is 22.79 → 21.53. They are separate populations and score levels. The experiment does not assess cycles before 70, direct transfer, calibrated uncertainty, warning performance, or official endpoints. The original 30-cycle FD001 model and Streamlit app remain unchanged, and FD003 official test files remain reserved.

**Validation and decision:** the separate diagnostic completed before the full study. All saved model predictions were reproduced after reload; raw endpoint/label populations, training-only preprocessing, and 1,100 scalar metric comparisons were checked. Notebook 14 independently reconstructs the paired bootstrap and executes the saved-result narrative with three figures. The follow-up decision is to retain the fixed replication result, including its heterogeneity, and require a separate endpoint/reliability protocol before any application replacement. See [Notebook 14](../notebooks/14_fd003_history_replication.ipynb), [run manifest](../artifacts/fd003-replication-v1/manifest.json), and [decision](../artifacts/fd003-replication-v1/decision.json).

The complete local suite passes **34 tests**. All **655 preexisting notebooks, artifacts, provenance files, package sources, and app files** in the preservation snapshot retain their hashes, and the frozen inference/runtime verification passes. The project environment initially inherited NumPy 2.5.4; before any diagnostic or full fitting, NumPy 2.5.3 was installed locally in `.venv` to restore the pinned core runtime. This did not modify the system NumPy installation. The [validation record](fd003_replication_validation.json) preserves execution, figure review, and artifact evidence.
