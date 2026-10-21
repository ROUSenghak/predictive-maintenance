"""Build Notebook 14 from completed saved runs; never fit a model."""
import json
from pathlib import Path
import textwrap

import nbformat as nbf
import pandas as pd
from fd001.data import project_root


ROOT = project_root()
RUN = ROOT / 'artifacts/fd003-replication-v1'
manifest = json.loads((RUN / 'manifest.json').read_text())
assert manifest['status'] == 'complete' and not manifest['diagnostic']
decision = json.loads((RUN / 'decision.json').read_text())
scores = pd.read_csv(RUN / 'summary.csv').set_index('model')
quality = json.loads((RUN / 'data_quality.json').read_text())
baseline, candidate = scores.loc['history_30'], scores.loc['history_50']
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))


md(f"""
# 14 — Does longer history help again on FD003?
Fixed 30-versus-50-cycle HGB replication with retraining · uncapped RUL

## tl;dr
**Decision: {decision['conclusion']}.**

On **{quality['eligible_endpoints']:,} matched endpoints from 100 FD003 engines**, 50-cycle history
changes equal-engine MAE from **{baseline.equal_engine_mae:.2f} to {candidate.equal_engine_mae:.2f} cycles**.
The paired difference (50 minus 30) is **{decision['primary_delta']:+.2f} cycles**,
with conditional 95% interval **[{decision['ci_lower']:+.2f}, {decision['ci_upper']:+.2f}]**.
Near-failure MAE changes from **{baseline.near_failure_mae:.2f} to {candidate.near_failure_mae:.2f}**;
the predeclared +0.5-cycle guardrail **{'passes' if decision['guardrail_passed'] else 'fails'}**.

This replicates a **procedure with retraining**, not an FD001-trained model transferred to FD003.
The original frozen FD001 model, official-test score, and Streamlit demonstration are preserved.
FD003 official test inputs and labels are not opened by this study.
""")
md("""
## Context & Methods
Notebook 13 found that 50-cycle means/slopes improved on 30 cycles on matched FD001
endpoints at cycle ≥70. Age and nested tuning did not improve the original population's
primary metric. This study fixes the history comparison before fitting on FD003.

FD003 retains one operating condition and introduces two fault modes (HPC and fan degradation).
It is a related simulated benchmark, not a new real-world fleet.
[NASA dataset description](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).

| Design choice | Fixed protocol |
|---|---|
| Data | FD003 run-to-failure training file only |
| Comparison | 30-cycle versus 50-cycle means and chronological OLS slopes |
| Population | Identical fitting/evaluation endpoints at cycle ≥70; no padding |
| Splits | Five shuffled engine folds, seed 42; 80 train / 20 evaluation per fold |
| Preprocessing | Training-only near-constant filter and StandardScaler, refitted per fold |
| Estimator | Squared-error HGB; 200 iterations; learning rate 0.05; 15 leaves; minimum leaf 20; L2 1.0; seed 42; early stopping off |
| Target / inputs | Uncapped RUL, no clipping; no age, engine ID, lifetime, or labels as predictors |
| Primary | Equal-engine MAE: average each engine's MAE, then average engines |
| Guardrail | Near-failure MAE (true RUL ≤30) may worsen by at most 0.5 cycles |
| Uncertainty | 10,000 paired within-fold engine bootstrap draws, seed 15042 |

Support requires a negative primary difference, a conditional interval entirely below zero,
and a passing guardrail. There is no tuning, seed selection, or inner search. All ten models
are freshly fitted. The 10-engine, five-iteration diagnostic is a separate run and supplies
no research conclusions.

### Key assumptions and limitations
The bootstrap conditions on fitted folds and omits retraining and fold-selection uncertainty.
Adjacent windows are dependent; engines are the resampling unit. Stage groups are retrospective,
not predictors. Cycle ≥70 excludes earlier endpoints and makes results conditional on that
population. The guardrail is an engineering tolerance, not operational safety evidence.
No prior FD003 modeling use was found in the inspected repository; historical non-use elsewhere
is unknown. Two C-MAPSS subsets do not establish generalization to real engines.

### Reproduction
Use the pinned environment from the README. This notebook reads saved results without training.
To repeat the experiment, use a new output directory:

```sh
.venv/bin/python scripts/run_fd003_replication.py --out artifacts/repeat-fd003-smoke --diagnostic
.venv/bin/python scripts/run_fd003_replication.py --out artifacts/repeat-fd003
```

The fixed configuration is `configs/fd003_replication.json`. Each run writes a timestamped,
hash-linked protocol before fitting. The runner rejects official test-file opens and overwrites.
""")
md("""
## Data
### Load and verify the archived evidence
Only the training file and saved results enter this notebook. FD001 is shown in separate panels
as the prior development finding; its raw scores are not interchangeable with FD003 scores.
""")
code("""
from datetime import datetime
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from threadpoolctl import threadpool_limits
from fd001.artifacts import sha256
from fd001.data import project_root, select_engines
from fd001.preprocessing import Preprocessor
from fd001.replication import (forbid_official_files, load_replication_training,
    verify_prediction_population, verify_saved_metrics, feature_table, decision_record)

root = project_root()
run = root / 'artifacts/fd003-replication-v1'
prior = root / 'artifacts/hgb-improvements-v1'
guard = forbid_official_files()
guard.__enter__()
record = json.loads((run / 'manifest.json').read_text())
config = json.loads((run / 'config.json').read_text())
protocol = json.loads((run / 'protocol.json').read_text())
fit_started = json.loads((run / 'fit_started.json').read_text())
assert record['status'] == 'complete' and not record['diagnostic']
assert record['dataset'] == 'FD003' and record['official_test_read'] is False
assert record['training_sha256'] == sha256(root / config['training_file'])
assert record['config_sha256'] == protocol['config_sha256'] == sha256(run / 'config.json')
assert record['protocol_sha256'] == fit_started['protocol_sha256'] == sha256(run / 'protocol.json')
assert datetime.fromisoformat(protocol['locked_utc']) < datetime.fromisoformat(fit_started['first_fit_started_utc'])
for relative, expected in record['artifacts_sha256'].items():
    assert sha256(run / relative) == expected, relative
for relative, expected in record['code_sha256'].items():
    assert sha256(run / 'source' / relative) == expected, relative
prior_record = json.loads((prior / 'manifest.json').read_text())
for name in ['summary.csv', 'fold_metrics.csv', 'paired_engine_differences.csv', 'stage_metrics.csv', 'paired_intervals.csv']:
    assert sha256(prior / name) == prior_record['artifacts_sha256'][name]
raw = load_replication_training(root, config)
predictions = pd.read_csv(run / 'predictions.csv')
folds = json.loads((run / 'folds.json').read_text())
preprocessing = json.loads((run / 'preprocessing.json').read_text())
decision = json.loads((run / 'decision.json').read_text())
quality = json.loads((run / 'data_quality.json').read_text())
display(pd.DataFrame([quality]).T.rename(columns={0: 'Observed'}))
print('Protocol locked:', protocol['locked_utc'])
print('First fit started:', fit_started['first_fit_started_utc'])
""")
md("""
### Independently check populations, preprocessing, predictions, and metrics
Reconstruct training-only scalers and matched endpoint keys. Check saved model predictions
against all saved out-of-fold predictions. Scalar error sums independently reconcile pooled,
fold, engine, and stage metrics. No estimator is fitted in these checks.
""")
code("""
eligible_count = verify_prediction_population(predictions, raw, folds)
assert eligible_count == quality['eligible_endpoints']
assert sorted(e for fold in folds for e in fold['valid']) == list(range(1, 101))
with threadpool_limits(limits=4):
    for fold, saved_prep in zip(folds, preprocessing):
        assert not set(fold['train']) & set(fold['valid'])
        training, evaluation = [select_engines(raw, fold[k]) for k in ['train', 'valid']]
        prep = Preprocessor.fit(training, fold['train'])
        assert prep.record() == {k: v for k, v in saved_prep.items() if k != 'fold'}
        train_reference = valid_reference = None
        for length in [30, 50]:
            _, train_keys = feature_table(training, prep, length)
            values, keys = feature_table(evaluation, prep, length)
            if train_reference is not None:
                pd.testing.assert_frame_equal(train_keys, train_reference)
                pd.testing.assert_frame_equal(keys, valid_reference)
            train_reference, valid_reference = train_keys, keys
            saved = predictions.loc[predictions.fold.eq(fold['fold']) & predictions.model.eq(f'history_{length}')]
            saved = saved.sort_values(['engine_id', 'end_cycle'])
            np.testing.assert_array_equal(keys[['engine_id', 'end_cycle', 'actual_rul']], saved[['engine_id', 'end_cycle', 'actual_rul']])
            model = joblib.load(run / 'models' / f"fold_{fold['fold']}" / f'history_{length}' / 'predictor.joblib')
            assert model.preprocessor.record() == prep.record()
            np.testing.assert_allclose(model.estimator.predict(values), saved.prediction, rtol=0, atol=1e-10)
scalar_checks = verify_saved_metrics(run, predictions)
display(pd.DataFrame([{'fold': p['fold'], 'training_engines': len(p['fit_engines']),
                       'retained_measurements': len(p['features']), 'summary_dimensions': 2 * len(p['features'])}
                      for p in preprocessing]))
print(f'Verified {eligible_count:,} endpoints per procedure and {scalar_checks:,} scalar metric comparisons.')
""")
md("""
## Results
### FD003: the predeclared primary comparison
All scores are cycles. Pooled RMSE weights windows; equal-engine MAE weights engines equally.
Mean fold RMSE is a separate average and is not relabeled as pooled RMSE.
""")
code("""
summary = pd.read_csv(run / 'summary.csv')
interval = pd.read_csv(run / 'paired_intervals.csv')
fold_scores = pd.read_csv(run / 'fold_metrics.csv')
display(summary.set_index('model').rename(index={'history_30': '30 cycles', 'history_50': '50 cycles'}).round(3))
display(interval[['engine_mae_delta', 'ci_lower', 'ci_upper', 'engines_improved', 'engines']].round(3))
# Independently rebuild per-engine differences and bootstrap from prediction residuals.
engine_mae = predictions.assign(ae=(predictions.prediction - predictions.actual_rul).abs()).groupby(['fold', 'engine_id', 'model']).ae.mean().unstack('model')
differences = engine_mae.history_50 - engine_mae.history_30
ordered = differences.reorder_levels(['engine_id', 'fold']).sort_index()
rng = np.random.default_rng(config['bootstrap_seed'])
samples = np.zeros(config['bootstrap_draws'])
for fold in sorted(ordered.index.get_level_values('fold').unique()):
    group = ordered.loc[ordered.index.get_level_values('fold') == fold].to_numpy()
    samples += rng.choice(group, size=(len(samples), len(group)), replace=True).sum(axis=1)
samples /= len(ordered)
np.testing.assert_allclose(ordered.mean(), interval.engine_mae_delta.iloc[0], atol=1e-12)
np.testing.assert_allclose(np.quantile(samples, [.025, .975]), interval[['ci_lower', 'ci_upper']].iloc[0], atol=1e-12)
assert decision_record(summary, interval, fold_scores) == decision
display(Markdown(f"**{decision['conclusion'].capitalize()}.** Near-failure delta: **{decision['near_failure_delta']:+.3f} cycles**; guardrail passes: **{decision['guardrail_passed']}**."))
""")
md("""
### Figure 1 — Matched fold comparisons
Each pair compares the same held-out engines within its dataset. Fold numbers are labels,
not a time axis; no line connects different folds. Shared scales permit reading magnitudes,
but the evidence for history length comes from each within-dataset pair.
""")
code("""
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 13, 'figure.dpi': 120, 'savefig.dpi': 160})
colors = {'history_30': '#245b87', 'history_50': '#b66a16'}
labels = {'history_30': '30-cycle history', 'history_50': '50-cycle history'}
datasets = {'FD001 — prior development': prior, 'FD003 — fixed replication': run}
figure_dir = root / 'reports/figures/fd003_replication'
figure_dir.mkdir(parents=True, exist_ok=True)

def save_figure(fig, name):
    from matplotlib.collections import PathCollection
    for ax in fig.axes:
        low, high = ax.get_ylim()
        for collection in ax.collections:
            if isinstance(collection, PathCollection):
                y = np.asarray(collection.get_offsets())[:, 1]
                assert ((y >= low) & (y <= high)).all(), f'{name}: clipped points'
        for container in ax.containers:
            for bar in container:
                ends = [bar.get_y(), bar.get_y() + bar.get_height()]
                assert min(ends) >= low and max(ends) <= high, f'{name}: clipped bars'
    for suffix in ['png', 'svg']:
        fig.savefig(figure_dir / f'{name}.{suffix}', bbox_inches='tight')
    plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, layout='constrained')
for ax, (title, folder) in zip(axes, datasets.items()):
    values = pd.read_csv(folder / 'fold_metrics.csv')
    values = values.loc[values.model.isin(labels)].pivot(index='fold', columns='model', values='equal_engine_mae')
    for fold, row in values.iterrows():
        ax.plot([fold - .13, fold + .13], [row.history_30, row.history_50], color='#a9a9a9', zorder=1)
    for model, offset, marker in [('history_30', -.13, 'o'), ('history_50', .13, 's')]:
        ax.scatter(values.index + offset, values[model], color=colors[model], marker=marker, s=55, label=labels[model], zorder=2)
    count = 13731 if folder == prior else eligible_count
    ax.set(title=f'{title}\\n100 engines · {count:,} endpoints ≥70', xlabel='Held-out engine fold', xticks=range(1, 6), ylim=(0, None))
    ax.grid(axis='y', alpha=.2)
    ax.legend(fontsize=9, loc='lower left')
axes[0].set_ylabel('Equal-engine MAE (cycles; lower is better)')
upper = max(pd.read_csv(folder / 'fold_metrics.csv').query('model in @labels').equal_engine_mae.max()
            for folder in datasets.values())
axes[0].set_ylim(0, upper * 1.12)
save_figure(fig, 'matched_folds')
""")
md(f"""
**Interpretation.** Fifty cycles improves the primary score in **{decision['folds_improved']}/5 FD003 folds**,
compared with 5/5 in the prior FD001 study. Fold fits share training engines, so these are not
five independent replications. The two panels evaluate different fleets.
""")
md("""
### Figure 2 — Paired engine differences
Each dot is one engine's MAE difference (50 minus 30). Negative favors 50 cycles.
Engine IDs remain in numerical order. The horizontal mean and its conditional 95% interval
describe the aggregate difference; the band is not an interval for individual engines.
""")
code("""
fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.4), sharex=True, sharey=True, layout='constrained')
for ax, (title, folder) in zip(axes, datasets.items()):
    rows = pd.read_csv(folder / 'paired_engine_differences.csv')
    rows = rows.loc[rows.candidate.eq('history_50') & rows.reference.eq('history_30')].sort_values('engine_id')
    estimates = pd.read_csv(folder / 'paired_intervals.csv')
    estimate = estimates.loc[estimates.candidate.eq('history_50') & estimates.reference.eq('history_30')].iloc[0]
    ax.axhspan(estimate.ci_lower, estimate.ci_upper, color='#245b87', alpha=.13, label='Conditional 95% interval for mean')
    ax.axhline(estimate.engine_mae_delta, color='#245b87', linestyle='--', label='Mean paired difference')
    ax.axhline(0, color='#333333', linewidth=1)
    ax.vlines(rows.engine_id, 0, rows.mae_delta, color='#a9a9a9', linewidth=.7)
    ax.scatter(rows.engine_id, rows.mae_delta, color='#245b87', s=20)
    ax.set(title=f'{title} · {int(estimate.engines_improved)}/100 engines improve\\nMean {estimate.engine_mae_delta:+.2f}; conditional interval [{estimate.ci_lower:+.2f}, {estimate.ci_upper:+.2f}] cycles',
           ylabel='Engine MAE difference (cycles)', xlim=(0, 101))
    ax.grid(axis='y', alpha=.2)
axes[0].legend(fontsize=9, loc='lower left')
axes[1].set_xlabel('Engine ID within each dataset')
save_figure(fig, 'paired_engines')
""")
md(f"""
**Interpretation.** Fifty cycles improves **{decision['engines_improved']}/100 FD003 engines**.
The FD003 conditional interval is **[{decision['ci_lower']:+.2f}, {decision['ci_upper']:+.2f}] cycles**.
The prior FD001 estimate was −2.29 [−2.91, −1.67]. These are separate within-fleet estimates;
matching engine numbers across panels do not identify the same engine.
""")
md("""
### Figure 3 — Stage-specific errors and bias
True RUL defines three retrospective groups. Bars show window-weighted MAE and signed bias;
positive bias means overestimating remaining life. Counts are equal across procedures within
each dataset and stage. There are no stage-specific confidence intervals.
""")
code("""
stages = ['0–30', '31–100', '>100']
fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), sharey='col', layout='constrained')
stage_tables = []
for row_index, (title, folder) in enumerate(datasets.items()):
    table = pd.read_csv(folder / 'stage_metrics.csv')
    table = table.loc[table.model.isin(labels) & table.stage.isin(stages)].copy()
    stage_tables.append(table.assign(dataset=title.split(' — ')[0]))
    counts = table.loc[table.model.eq('history_30')].set_index('stage').loc[stages, 'windows']
    for col, metric in enumerate(['mae', 'signed_error']):
        ax = axes[row_index, col]
        for model, offset, hatch in [('history_30', -.18, ''), ('history_50', .18, '//')]:
            values = table.loc[table.model.eq(model)].set_index('stage').loc[stages, metric]
            ax.bar(np.arange(3) + offset, values, width=.34, color=colors[model], label=labels[model], hatch=hatch)
        ax.axhline(0, color='#333333', linewidth=1)
        ax.set_xticks(range(3), [f'{stage}\\nn={int(count):,}' for stage, count in zip(stages, counts)])
        ax.set(title=f'{title}\\n{"Absolute error" if metric == "mae" else "Signed bias"}',
               ylabel='MAE (cycles)' if metric == 'mae' else 'Prediction − truth (cycles)', xlabel='Actual RUL group (cycles)')
        ax.grid(axis='y', alpha=.2)
        if row_index == 0:
            ax.legend(fontsize=9)
axes[0, 0].set_ylim(0, max(table.mae.max() for table in stage_tables) * 1.12)
save_figure(fig, 'stage_errors')
display(pd.concat(stage_tables).loc[:, ['dataset', 'model', 'stage', 'windows', 'mae', 'rmse', 'signed_error']].round(3).reset_index(drop=True))
""")
code("""
fd003_stages = stage_tables[1].pivot(index='stage', columns='model', values='mae').loc[stages]
stage_delta = fd003_stages.history_50 - fd003_stages.history_30
display(Markdown('**Interpretation.** FD003 stage MAE changes (50 minus 30): ' +
    '; '.join(f'**{stage}: {value:+.2f} cycles**' for stage, value in stage_delta.items()) +
    '. Stage means do not establish individual-engine reliability or calibrated warning performance.'))
""")
md(f"""
## Takeaways
**{decision['conclusion'].capitalize()}.** The fixed decision rule is applied unchanged:
primary delta **{decision['primary_delta']:+.2f}**, conditional upper bound **{decision['ci_upper']:+.2f}**,
near-failure delta **{decision['near_failure_delta']:+.2f} cycles** (allowance +0.5).

The comparison tests whether a representation benefit repeats after retraining on a related
subset. It does not test direct transfer, establish an optimal history length, assess cycles
before 70, or validate maintenance decisions. Both models use window-weighted squared-error
training while the primary evaluation weights engines equally.

Keep the frozen FD001 model and app unchanged. Report this replication alongside the prior
FD001 finding, including any metric tradeoffs. A prospective operating/stopping rule and
separate reliability evidence are needed before considering an application replacement.
The reserved FD003 official test remains available for a later, separately frozen endpoint study.

### Reproducibility record
The following output records the exact evidence used. This notebook verifies saved artifacts,
reconstructs their preprocessing and prediction populations, and independently checks metrics
and the primary bootstrap. It does not train models or read official test inputs/labels.
""")
code("""
provenance = {
    'dataset': 'FD003', 'training_file': config['training_file'],
    'training_sha256': record['training_sha256'], 'protocol_sha256': record['protocol_sha256'],
    'run_manifest_sha256': sha256(run / 'manifest.json'),
    'prior_fd001_manifest_sha256': sha256(prior / 'manifest.json'),
    'eligible_endpoints_per_model': eligible_count, 'scalar_metric_comparisons': scalar_checks,
    'figures': ['matched_folds', 'paired_engines', 'stage_errors'],
    'official_test_read': False,
}
display(pd.DataFrame([provenance]).T.rename(columns={0: 'Evidence'}))
(figure_dir / 'sources.json').write_text(json.dumps(provenance, indent=2) + '\\n')
guard.__exit__(None, None, None)
""")

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python 3 (pinned project environment)', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.13.15'},
})
nbf.validate(notebook)
destination = ROOT / 'notebooks/14_fd003_history_replication.ipynb'
nbf.write(notebook, destination)
print(destination)
