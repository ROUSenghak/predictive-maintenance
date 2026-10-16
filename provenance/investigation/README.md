# FD001: Which follow-up studies are worth doing?

Exploratory investigation, 16 October 2026. Based on the six supplied project notebooks, their saved outputs, the complete embedded audit in Notebook 06, and new training-only experiments. Original notebooks were not changed.

## Main finding

The strongest research direction is to investigate **why temporal trends help, why the current LSTM does not capture that advantage as effectively, and how to express uncertainty honestly**. Deployment remains valuable for a résumé, but these experiments give the application a stronger scientific basis.

We ran 55 new histogram-gradient-boosting fits: nine configurations across the inherited five engine folds, followed by two diagnostic configurations across those same folds. We also recomputed diagnostics from all 17,731 saved out-of-fold predictions. No LSTM was retrained. Official test inputs and labels were not opened for this investigation.

## 1. Trend information is worth a focused study

All new models use the same raw training data, five engine partitions, 30-cycle windows, uncapped targets, and fixed HGB parameters. Feature selection and standardization are refitted on the 80 training engines of each fold. No future values enter features. The summary features are calculated independently within each observed window.

| Inputs to boosted trees | Dimensions | Mean fold RMSE | Equal-engine MAE | Near-failure MAE |
|---|---:|---:|---:|---:|
| Latest readings | 17 | 37.73 | 25.49 | 7.27 |
| Means only | 17 | 43.65 | 29.35 | 11.10 |
| Latest + means | 34 | 40.95 | 26.86 | 8.15 |
| Latest + means + standard deviations | 51 | 38.77 | 25.36 | 5.96 |
| Latest + means + slopes | 51 | 33.03 | 20.57 | 3.98 |
| Latest + means + standard deviations + slopes | 68 | 32.91 | 20.55 | 4.03 |
| Means + slopes | 34 | 32.97 | 20.56 | 3.99 |
| Full flattened history | 510 | 35.08 | 23.41 | 6.18 |
| Full summaries with shuffled-history slopes | 68 | 38.88 | 25.42 | 5.96 |

Errors are cycles. Near failure means actual RUL from 0 through 30. The first RMSE column is a mean of five fold RMSEs, not pooled RMSE. Each retained measurement is one of 15 sensors or two operating settings.

Adding chronological slopes to latest + mean inputs reduced equal-engine MAE by 6.293 cycles, with a conditional paired-engine bootstrap interval [-7.533, -5.046]; 85/100 engines improved. Adding slopes to latest + mean + standard-deviation inputs reduced equal-engine MAE by 4.816 cycles, interval [-5.721, -3.904]; 91/100 engines improved.

For the order control, the first 29 readings of each window were randomly permuted while the latest reading stayed fixed. The same temporal permutation was applied to all measurements in a window. Means and standard deviations were preserved. Slopes were recomputed, and the HGB was trained and evaluated using this transformed representation. Thus this was not merely a test-time corruption of a chronologically trained model. Chronological summaries reduced engine MAE by 4.872 cycles versus this control, interval [-5.786, -3.954], improving 90/100 engines.

The mean+slope configuration differs from full summaries by only +0.007 engine-MAE cycles, interval [-0.345, 0.363]. This is a promising simpler candidate, not a formal equivalence result. One random shuffling scheme was tested. The evidence concerns the fixed HGB procedure; adding features can change finite-sample fitting and does not measure their intrinsic information content independently of the learner.

**Interpretation:** simple averaging is insufficient in these experiments; chronological trends provide substantial predictive value. The result does not prove that noise reduction never helps or that sophisticated sequence models cannot improve.

**Next controlled experiment:** compare the existing LSTM with (a) an MLP on mean+slope inputs and (b) an LSTM whose final state is augmented with those same summaries. Use matched target normalization, inner engine validation, training budgets, and initialization policies. Keep these as development experiments, not official-test tuning.

## 2. Long-horizon errors dominate the existing score

Using Notebook 06's ORIGINAL HGB predictions:

| Actual RUL | Windows | MAE | RMSE | Share of total squared error |
|---|---:|---:|---:|---:|
| 0–30 | 3,100 | 4.01 | 5.41 | 0.46% |
| 31–100 | 6,998 | 16.99 | 23.65 | 19.80% |
| >100 | 7,633 | 33.62 | 45.42 | 79.73% |
| >200 (subset of >100) | 1,014 | 84.81 | 93.26 | 44.65% |

The >200 subset is 5.72% of windows, contributed by 24 engines. Every original HGB prediction in that subset underestimates RUL. The small overall signed bias (-0.84 cycles) masks intermediate-life overestimation and long-horizon underestimation.

This suggests studying predictable horizon and uncertainty by life stage. It does not establish that early RUL is fundamentally unidentifiable. Do not cap targets and compare the resulting lower RMSE as though the task stayed unchanged. If capped targets are studied, report both capped-task and uncapped-task metrics with explicit definitions.

## 3. Seed disagreement is not a prediction interval

We deliberately tested a common shortcut, not a method implemented in the existing notebooks: form the mean of the three saved LSTM predictions and draw mean ±1.96 times their sample standard deviation.

Observed all-window coverage was **43.35%**, with mean width **37.04 cycles**. Coverage was 59.65% at RUL≤30, 40.13% at RUL 31–100, and 39.70% at RUL>100. These are descriptive coverages on correlated windows, not independent-binomial experiments.

There was never a valid 95% guarantee for this shortcut. Initialization spread does not include all prediction uncertainty. The same warning applies to labeling ensemble standard deviation as calibrated uncertainty without testing coverage.

**Worth studying:** calibrated, potentially asymmetric prediction intervals with disjoint training, calibration, and evaluation engines. Define the target coverage precisely: a prediction at one specified endpoint, a randomly sampled observation under an explicit sampling rule, or an entire engine trajectory. These are different guarantees. Standard hierarchical conformal results may require exchangeability within groups, which ordered degradation windows do not automatically satisfy. Splitting by engine alone is not a proof that an arbitrary conformal implementation is valid. With only 100 engines, calibration sample size and interval width are genuine design constraints.

## 4. Simple extensions do not automatically help

New HGB fits:

- Adding absolute age to all summary features changed mean fold RMSE from 32.91 to 33.56 and equal-engine MAE from 20.55 to 21.31. Near-failure MAE improved slightly, from 4.03 to 3.95. This does not rule out better ways to incorporate age.
- Weighting each training window inversely by its engine's number of windows changed equal-engine MAE from 20.55 to 20.16, while mean fold RMSE changed from 32.91 to 33.02. This is an objective-weighting tradeoff, not a uniform improvement. The conditional paired interval for engine-MAE difference is [-0.706, -0.075], exploratory and unadjusted.

Post-hoc ensembles of ORIGINAL saved predictions (pooled RMSE, not mean-fold RMSE):

- Original HGB: 33.37 cycles.
- Mean prediction of three LSTMs: 36.92 cycles.
- Fixed 50:50 blend of HGB and LSTM ensemble: 33.88 cycles.

The blend's near-failure MAE was slightly lower (3.91 versus 4.01), but its overall RMSE was worse. No blend weights were optimized. These checks do not justify adding an ensemble merely to increase complexity.

## 5. Decision-oriented evaluation

Original HGB near-failure MAE is low, but it still overestimated remaining life by more than 10 cycles in approximately 6.0% of near-failure windows. This threshold is an illustrative diagnostic, not an operational standard; overlapping windows are not separate incidents.

NASA's original challenge used asymmetric scoring to penalize late failure predictions more heavily. A stronger application should report missed-warning rates, warning lead times, premature warnings, and asymmetric error costs alongside MAE/RMSE. Any alert threshold must be selected using development data and then frozen. Converting retrospective trajectories into maintenance savings requires explicit intervention and cost assumptions; no real-world savings are established here.

## Reproducibility and limitations

- The downloaded training file exactly matches Notebook 06's SHA-256: `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8`.
- Original Notebook 06 records scikit-learn 1.9.1; these new fits used 1.8.0. Other runtime versions are in the configuration files. This is a version mismatch, not a byte-for-byte replication of trained estimators.
- Refitted summary HGB differs from saved original predictions by 3.11 cycles mean absolute prediction difference and 39.60 maximum absolute difference. Refitted latest-reading HGB differs by 1.83 and 16.13 respectively. Aggregate scores being similar does not mean exact reproducibility. Repeat the new ablations in the original environment before incorporating them as finalized project results. The version difference is a plausible contributor, not an experimentally isolated cause.
- Compare ablations within the new runtime; keep original saved-prediction diagnostics labeled separately.
- These are exploratory reused development folds. Initial comparisons informed the additional mean+slope and shuffled-order controls. This is not a preregistered confirmatory experiment.
- Bootstrap draws resample engines within each fixed outer fold, with paired errors kept together. Intervals condition on the fitted procedures/folds, omit retraining uncertainty, and are not adjusted for the multiple comparisons. Small effects need more caution than the large slope effect.
- The studies use one simulated dataset, one fixed outer partition, and a fixed hyperparameter budget. Model ranking is not a universal classical-versus-deep-learning claim.
- No official test data were extracted into this package or evaluated. No new neural architecture, calibrated uncertainty method, cloud deployment, or industrial maintenance policy was implemented.

## Recommended project direction

1. Confirm the trend ablation and shuffled-order control in the project's original runtime.
2. Add one controlled neural comparison with explicit trend features, without an architecture sweep.
3. Design engine-appropriate uncertainty calibration and an honest alert evaluation.
4. Freeze the complete protocol, fit the final procedure, and evaluate the official test once with the last observed window per engine and a predefined short-history policy.
5. Build the interactive replay/API around the evaluated model and display the limits clearly.

Potential framing: **Trend-aware and uncertainty-aware engine prognostics: when does sensor history improve remaining-life prediction?** This is a portfolio framing, not a claim of literature novelty. It aligns with statistics, ML, and engineering skills and is more defensible than claiming a new state-of-the-art architecture.

## Run the checks

Use a clean environment with the versions in `requirements.txt`. CPU is sufficient; PyTorch is not required for this package. Python version used is recorded in each configuration.

```bash
python -m pip install -r requirements.txt
python run_diagnostics.py
python run_ablation.py --train train_FD001.txt --record audit_record.json --out rerun_ablation
python run_ablation.py --train train_FD001.txt --record audit_record.json --out rerun_order --variants mean_slope summary_shuffled
```

`run_diagnostics.py` recomputes diagnostics from the bundled original audit and new saved predictions. It does not retrain anything. The ablation commands produce new result directories. Each result directory includes keyed predictions, fold metrics, summary metrics, preprocessing audit, runtime versions, and fixed estimator parameters. Original result files remain available for comparison.

## Primary sources checked

- NASA C-MAPSS dataset description: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- Saxena et al., Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation (2008): https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf
- Lee, Barber and Willett, Distribution-free inference with hierarchical data: https://arxiv.org/html/2306.06342v4

NASA describes simulated degradation and measurement/process noise, motivating the trend-versus-smoothing question. Its scoring discussion motivates asymmetric evaluation. The hierarchical-inference paper supplies relevant exchangeability conditions; its theory is not automatically a guarantee for ordered engine trajectories. Further dataset extensions such as FD002 introduce additional operating conditions and should be treated as new robustness studies rather than assumed transfers of FD001 preprocessing.
