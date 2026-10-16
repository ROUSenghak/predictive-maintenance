"""Create new narrative notebooks only. Run execute_notebooks.py to verify outputs."""
import nbformat as nb
from fd001.data import project_root

root = project_root()
intro = '''from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import display, Image, Markdown
from fd001.data import project_root
ROOT = project_root()
pd.set_option('display.max_columns', 20)
'''


def write(name, cells):
    notebook = nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(c) if kind == 'md' else nb.v4.new_code_cell(c) for kind, c in cells])
    notebook.metadata.update(kernelspec={'name': 'python3', 'display_name': 'Python 3 (verified FD001 environment)', 'language': 'python'})
    nb.validate(notebook)
    nb.write(notebook, root/'notebooks'/name)


write('07_audit_and_reproducible_baseline.ipynb', [
('md', '''# 07 — Can the inherited baseline be trusted and repeated?

**Question.** Are the saved results aligned, free of identified engine/preprocessing leakage, and reproducible in their recorded runtime?

**Method.** Read all six original notebooks and the investigation package before refactoring. Reconstructed windows and labels, checked engine memberships and training-only scaling, decoded Notebook 06's embedded audit record, then executed its copied training source in the preserved environment. The original files and reproduced predictions are archived unchanged.

This continuation uses shared implementation in `src/fd001`. Install the pinned environment from the repository README; run from the repository or set `PREDICTIVE_MAINTENANCE_ROOT`. For Colab, use `scripts/colab_setup.py` and execute the narratives with the isolated interpreter. The cloud setup has not been validated in a hosted session.'''),
('code', intro),
('code', '''from fd001.data import load_training
from fd001.splitting import engine_folds, assert_disjoint
from fd001.preprocessing import Preprocessor
from fd001.features import make_windows
raw = load_training(ROOT)
fold = engine_folds(raw.engine_id.unique())[0]
assert_disjoint(fold['inner_train'], fold['inner_valid'], fold['outer_valid'])
prep = Preprocessor.fit(raw[raw.engine_id.isin(fold['outer_train'])], fold['outer_train'])
X, keys = make_windows(raw[raw.engine_id.isin(fold['outer_valid'])], prep)
display(pd.Series({'training_engines': raw.engine_id.nunique(), 'raw_rows': len(raw), 'measurements_retained': len(prep.features),
                   'window_length': X.shape[1], 'all_eligible_windows': int((raw.groupby('engine_id').size()-29).sum())}))
display(keys.head())'''),
('code', '''display(pd.read_csv(ROOT/'artifacts/baseline-audit/reproduction_comparison.csv'))
display(pd.read_csv(ROOT/'reports/refactor_equivalence.csv'))
display(json.loads((ROOT/'reports/original_preservation.json').read_text()))'''),
('md', '''**Result.** The original HGB and LSTM predictions reproduce to CSV precision; the extracted implementations also reproduce the baseline. No engine overlap, future observations in features, or incorrect saved window alignment was found. The 17 retained measurements comprise 15 sensors and two operating settings. Targets remain `failure_cycle − endpoint_cycle`, uncapped. Prediction identifiers are `(engine_id, end_cycle)`.

**Limitations.** Notebooks 02/03 selected epochs using the same validation engines later reported; their scores are exploratory. Notebook 06 corrects this with inner engine validation. Reused development folds are not an untouched confirmation set. Notebook 01 historically read official test files for shapes, so this project does not claim that test labels had never been opened.

**Decision.** Retain Notebook 06's five outer folds and fixed HGB configuration. Save fitted models, preprocessing, configurations, predictions, runtime, and hashes for every new fit. Separate the investigation runtime (Python 3.12, sklearn 1.8) from the verified runtime (Python 3.13, sklearn 1.9).

Focused checks: `python -m pytest tests/test_pipeline.py -q`. The historical audit in `artifacts/baseline-audit/audit_findings.md` is an earlier checkpoint; the current technical report supersedes its pending-work statements.''')])

write('08_temporal_information_ablation.ipynb', [
('md', '''# 08 — How much temporal information do compact features capture?

**Question.** Do means and chronological slopes retain the useful information in a 30-cycle window for this fixed boosted-tree model?

**Method.** Compare the eight requested representations on identical engine folds and fixed HGB settings. Latest readings have 17 features; means and slopes 34; full summaries 68; flattened windows 510. OLS slopes use centered cycle offsets and are expressed in standardized sensor units per cycle. Window SD is population SD. Automatic HGB early stopping is disabled to avoid its row-level validation split.

Shuffle only the earlier 29 observations with a shared permutation across sensors, preserving the latest row. Verify means and SDs, retain their original arithmetic exactly, recompute slopes, retrain, and evaluate. Repeat seeds 3042–3044. Each seed resets at the start of each training/evaluation partition; the procedure reproduces the investigation's permutation construction.'''),
('code', intro),
('code', '''display(pd.read_csv(ROOT/'artifacts/temporal/summary.csv').round(3))
display(Image(filename=str(ROOT/'reports/figures/temporal_ablation.png')))'''),
('code', '''display(pd.read_csv(ROOT/'artifacts/temporal/paired_intervals.csv').round(3))
display(Image(filename=str(ROOT/'reports/figures/paired_temporal.png')))'''),
('md', '''**Result.** Means-and-slopes pooled RMSE is 33.01 cycles, full-summary 33.37, and latest-reading 38.06. All three shuffled controls are approximately 39 cycles RMSE. Adding slopes to latest-plus-means lowers equal-engine MAE by 6.49 cycles. Means-and-slopes versus full summary differs by −0.26 cycles, with a conditional 95% bootstrap interval spanning zero.

**Evidence supports:** chronological trends help this HGB setup; compact trends are competitive with the larger summary and flattened history. **It does not establish:** statistical equivalence, a causal account of physical degradation, an optimum representation, or generalization beyond FD001. Shuffling changes temporal coherence while preserving the tested marginal summaries; it does not remove every form of temporal information (the latest reading remains fixed).

**Decision.** Carry the compact representation forward as a candidate. The primary selection metric is equal-engine MAE; a predeclared 0.5-cycle engineering tolerance favors simpler candidates. This tolerance is not an equivalence test.

Mean fold RMSE averages five fold RMSEs; pooled RMSE takes one square root after pooling squared errors. Equal-engine MAE first averages within each engine. Near failure is true RUL ≤30. Paired intervals resample engines within their fitted folds, using the same draw for both models. They omit retraining, fold-choice, and model-selection uncertainty; multiple comparisons are exploratory.

Rerun: `python -m fd001.cli temporal --config configs/development.json --out artifacts/repeat-temporal` (new output directory).''')])

write('09_controlled_neural_comparison.ipynb', [
('md', '''# 09 — Do explicit trends help a recurrent model enough to justify its cost?

**Question.** How do the inherited LSTM, a means-and-slopes MLP, and an LSTM with explicit summaries compare under the same validation budget?

**Method.** One fixed configuration per architecture, five outer engine folds, and initialization seeds 42/43/44. Each architecture receives the same 64/16 inner engine split, Adam at 0.001, batch size 64, maximum 40 epochs, patience seven, and gradient clipping at norm one. Select the epoch with lowest inner RMSE, then freshly initialize and refit on all 80 outer-training engines for that epoch count. Outer evaluation errors never select epochs.

The LSTM has one 32-unit layer and a 16-unit ReLU head. Its gates can learn what to retain in a recurrent state; this small-data comparison does not assume that optimization discovers slopes efficiently. The MLP uses layers 64/32 on 34 summary inputs. The hybrid concatenates the last 32-dimensional recurrent state with the 34 summaries before its 16-unit head. Sensor scaling, target scaling, and additional summary scaling use only the relevant training partition. The maximum optimization budget is comparable, not identical wall-clock time.'''),
('code', intro),
('code', '''display(pd.read_csv(ROOT/'artifacts/neural/summary.csv').round(3))
display(pd.read_csv(ROOT/'artifacts/neural/pooled_metrics.csv').round(3))
display(pd.read_csv(ROOT/'artifacts/neural/paired_intervals.csv').round(3))'''),
('code', '''cost = pd.read_csv(ROOT/'reports/development_comparison.csv')
display(cost[cost.model.isin(['mean_slope', 'lstm', 'mlp', 'hybrid'])].round(3))
display(Image(filename=str(ROOT/'reports/figures/neural_tradeoffs.png')))
history = pd.read_csv(ROOT/'artifacts/neural/timings.csv')
display(history.groupby('model')[['selected_epoch', 'visited_epochs', 'parameters', 'artifact_bytes']].agg(['min', 'median', 'max']))'''),
('md', '''**Result and decision.** Explicit summaries improve the recurrent model relative to the inherited LSTM. The MLP has the best equal-engine MAE (20.24 cycles); compact HGB is close (20.41), trains faster, and has lower near-failure error. The predeclared 0.5-cycle simplicity tolerance selects HGB. The MLP is smaller and faster at inference. This is an engineering tradeoff, not a claim that HGB dominates every metric.

**Limitations.** Three initializations describe limited optimization variability, not model uncertainty. The fixed architecture/optimizer budget is intentionally small and cannot rule out better tuned neural models. Neural headline scores average per-seed scores, not predictions from an ensemble. Bootstrap comparisons average each engine's scores across seeds before resampling engines; they do not add training uncertainty.

Timing includes inner selection plus fresh refit. Inference is warmed CPU prediction on already normalized windows, four threads, three warmups, 30 repeats for batch one and ten for batch 256. It includes feature construction but excludes file loading, row preprocessing, and window construction. Batch throughput is not individual request latency; shared-host measurements are approximate. Model size is the compressed serialized artifact, not peak memory.

Rerun: `python -m fd001.cli neural --config configs/development.json --out artifacts/repeat-neural`.''')])

write('10_reliability_and_warning_replay.ipynb', [
('md', '''# 10 — When are predictions useful for a maintenance warning?

**Question.** Where are errors concentrated, and can an engine-level uncertainty experiment support a useful warning display?

**Method, specified before calibration.** Fit the selected procedure on 60 engines, calibrate on 20, evaluate on 20; seed 5042. The primary target is simultaneous coverage of all eligible windows in one complete new engine trajectory, scored by the engine's maximum absolute error. The secondary target is one uniformly sampled eligible endpoint per engine, using a fixed retrospective endpoint-sampling seed. It is not the official test truncation mechanism.

For nominal 90% coverage, use sorted calibration score rank `ceil((n+1)*0.9)`, which is 19 of 20. Do not treat overlapping windows as independent calibration observations. With fresh exchangeable engines and a fixed fitting/selection procedure, the rank argument supplies a marginal guarantee over engines. Here the development engines have already informed model choices; report empirical coverage without claiming that guarantee. [Angelopoulos and Bates](https://arxiv.org/html/2107.07511v6).

Warnings use only point predictions: trigger after three consecutive predictions ≤30 cycles, latch thereafter, and require 30 actual observations. Evaluate complete held-out trajectories. Timely lead is 10–60 cycles, premature >60, late 1–9, and missed means no warning before failure. These thresholds are declared research choices, not estimated economic costs.'''),
('code', intro),
('code', '''display(pd.read_csv(ROOT/'reports/selected_stage_errors.csv').round(3))
display(Image(filename=str(ROOT/'reports/figures/error_by_life_stage.png')))
display(json.loads((ROOT/'reports/seed_disagreement.json').read_text()))'''),
('code', '''display(pd.read_csv(ROOT/'artifacts/reliability/coverage.csv').round(3))
display(pd.read_csv(ROOT/'artifacts/reliability/coverage_by_stage.csv').round(3))
display(Image(filename=str(ROOT/'reports/figures/uncertainty.png')))'''),
('code', '''display(json.loads((ROOT/'artifacts/reliability/warning_metrics.json').read_text()))
display(pd.read_csv(ROOT/'artifacts/reliability/warning_engines.csv'))
display(Image(filename=str(ROOT/'reports/figures/warning_examples.png')))'''),
('md', '''**Result.** Long-horizon observations dominate squared error, even though near-failure absolute errors are much smaller. Seed disagreement is poorly calibrated as a naive Gaussian-style band. Engine-level bands can be very wide, particularly for simultaneous trajectory coverage, and endpoint performance varies by stage.

**Evidence supports:** stage-specific assessment and separation of prediction accuracy from coverage. The replay records warning lead times on this held-out fitted-model subset. **It does not establish:** useful industrial coverage, conditional coverage in each life stage, safe action thresholds, or maintenance savings. Twenty evaluation engines give broad sampling intervals; exact-binomial intervals here are descriptive and do not fix selection reuse or distribution shift.

**Decision.** Preserve the uncertainty experiment in the report but withhold calibrated intervals from the app. Keep the warning explicitly illustrative. Retain this exact 60-engine fitted model for final evaluation and the demonstration; do not refit on calibration engines while keeping their quantile.

Rerun: `python -m fd001.cli reliability --temporal artifacts/repeat-temporal --neural artifacts/repeat-neural --out artifacts/repeat-reliability`.''')])

write('11_frozen_test_and_demonstration.ipynb', [
('md', '''# 11 — What does the frozen procedure achieve on official endpoints?

**Question.** How does the complete selected procedure perform at the last observed endpoint of each official test engine?

**Method.** Freeze features, training, fitted model, uncertainty display decision, warning rule, metrics, dependencies, and short-history handling before evaluating official results. The freeze stores hashes and timestamps; test execution checks them and saves predictions before opening labels. Target RUL remains uncapped, and predictions remain unclipped. For histories shorter than 30 cycles, left-pad with the first observed measurement; warnings still require 30 real cycles.

The NASA asymmetric score is the sum of `exp(-e/13)-1` for negative error and `exp(e/10)-1` otherwise, where `e = prediction − truth`. Overestimation is penalized more heavily. This score is not a measured monetary maintenance loss. [Saxena et al., Section VII](https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf).'''),
('code', intro),
('code', '''from fd001.final_procedure import verify_freeze
frozen = verify_freeze(ROOT, ROOT/'artifacts/frozen')
display({key: frozen[key] for key in ['frozen_utc', 'endpoint_policy', 'prediction_policy', 'historical_access_caveat']})
display(json.loads((ROOT/'artifacts/official_test/access_record.json').read_text()))
display(json.loads((ROOT/'artifacts/official_test/metrics.json').read_text()))'''),
('code', '''from fd001.evaluation import metrics, nasa_score
p = pd.read_csv(ROOT/'artifacts/official_test/predictions.csv')
assert len(p) == p.engine_id.nunique() == 100
display(pd.Series({**metrics(p), 'nasa_asymmetric_score_sum': nasa_score(p.actual_rul, p.prediction)}))
display(p.head())'''),
('code', '''import joblib
from fd001.data import load_training, COLUMNS
from threadpoolctl import threadpool_limits
model = joblib.load(ROOT/'artifacts/frozen/model/predictor.joblib')
split = json.loads((ROOT/'artifacts/frozen/split.json').read_text())
raw = load_training(ROOT)
engine = split['evaluation'][0]
prefix = raw.loc[(raw.engine_id == engine) & (raw.cycle <= 100), COLUMNS]
with threadpool_limits(limits=4):
    prediction, padded = model.predict_history(prefix)
display({'engine': engine, 'observed_endpoint': 100, 'predicted_rul': prediction, 'padded_cycles': padded})'''),
('md', '''**Result and decision.** Official MAE is 20.11 cycles and RMSE 30.71, but the NASA asymmetric score is poor: 1,312,520.04. Two severe overestimates (engines 23 and 1) contribute 99.15% of it. This failure is retained in the report. The same fitted artifact drives the local app; no model or threshold was tuned after this test result.

**Limitations.** Official endpoints and full-trajectory development scores answer different questions and must not be compared as like-for-like samples. The truncated test does not support observed warning lead time or missed-warning replay through failure. Uniform retrospective endpoint calibration does not justify coverage for the official truncation process. Short histories are handled explicitly but have no separately established calibration guarantee.

Run the application from the repository: `python -m streamlit run app/streamlit_app.py`. It shows only measurements available up to the chosen cycle, predicts from that prefix, and labels true RUL as retrospective information excluded from inference. No calibrated interval or industrial safety claim is shown.

For a full reproducibility rerun, use new output directories and the documented `freeze` then `test` commands. Do not overwrite or revise the archived procedure after inspecting official results.''')])

print('Created Notebooks 07–11; original Notebooks 01–06 are unchanged.')
