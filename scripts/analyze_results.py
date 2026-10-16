"""Generate result tables and publication-style figures from completed saved runs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fd001.data import project_root
from fd001.artifacts import write_json, sha256
from fd001.evaluation import paired_engine_bootstrap

ROOT = project_root()
OUT = ROOT/'reports'
FIG = OUT/'figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight', 'axes.titleweight': 'bold'})


def save(fig, name):
    fig.savefig(FIG/f'{name}.png')
    fig.savefig(FIG/f'{name}.svg')
    plt.close(fig)


def main():
    temporal = ROOT/'artifacts/temporal'
    neural = ROOT/'artifacts/neural'
    for folder in [temporal, neural]:
        assert json.loads((folder/'manifest.json').read_text())['status'] == 'complete'
    t = pd.read_csv(temporal/'summary.csv')
    n = pd.read_csv(neural/'summary.csv')
    timing = pd.concat([pd.read_csv(p/'timings.csv') for p in [temporal, neural]])
    cost = timing.groupby('model').agg(mean_fit_seconds=('total_fit_seconds', 'mean'),
        median_batch1_ms=('batch_1_median_ms', 'median'), median_batch256_ms=('batch_256_median_ms', 'median'),
        median_artifact_bytes=('artifact_bytes', 'median')).reset_index()
    combined = pd.concat([t, n]).merge(cost, on='model', validate='one_to_one')
    combined.to_csv(OUT/'development_comparison.csv', index=False)
    engine_scores = pd.concat([pd.read_csv(p/'engine_metrics.csv') for p in [temporal, neural]])
    cross, differences = paired_engine_bootstrap(engine_scores, [('mean_slope', 'mlp'), ('mean_slope', 'hybrid'), ('mean_slope', 'lstm')])
    cross.to_csv(OUT/'cross_model_paired_intervals.csv', index=False)
    differences.to_csv(OUT/'cross_model_engine_differences.csv', index=False)

    reference = pd.read_csv(ROOT/'artifacts/baseline-audit/reproduced_original06_predictions.csv')
    rows = []
    for directory, mapping in [(temporal, {'latest': 'HGB latest', 'summary': 'HGB summary'}),
                               (neural, {'lstm': None})]:
        new = pd.read_csv(directory/'predictions.csv')
        for name, original_column in mapping.items():
            for seed, group in new[new.model == name].groupby('seed'):
                column = original_column or f'LSTM seed {seed}'
                pair = group.merge(reference[['engine_id', 'end_cycle', 'fold', 'actual_rul', column]],
                    on=['engine_id', 'end_cycle', 'fold', 'actual_rul'], validate='one_to_one')
                assert len(pair) == 17731
                delta = float(abs(pair.prediction-pair[column]).max())
                rows.append(dict(model=name, seed=seed, windows=len(pair), max_absolute_prediction_difference=delta))
    pd.DataFrame(rows).to_csv(OUT/'refactor_equivalence.csv', index=False)

    original_hashes = json.loads((ROOT/'provenance/original-audit-manifest.json').read_text())['original_notebooks_sha256']
    assert all(sha256(ROOT/p) == expected for p, expected in original_hashes.items())
    write_json(OUT/'original_preservation.json', {'unchanged': True, 'notebooks': original_hashes,
        'baseline_predictions_sha256': sha256(ROOT/'artifacts/baseline-audit/reproduced_original06_predictions.csv')})

    # Seed variability is an intentionally uncalibrated diagnostic, never an interval method.
    neural_predictions = pd.read_csv(neural/'predictions.csv')
    wide = neural_predictions[neural_predictions.model == 'lstm'].pivot(index=['engine_id', 'end_cycle', 'actual_rul'], columns='seed', values='prediction')
    p, sd = wide.mean(axis=1), wide.std(axis=1, ddof=1)
    covered = abs(p-wide.index.get_level_values('actual_rul')) <= 1.96*sd
    naive = pd.DataFrame({'covered': covered, 'width': 2*1.96*sd}, index=wide.index).reset_index()
    naive.to_csv(OUT/'seed_disagreement_windows.csv', index=False)
    write_json(OUT/'seed_disagreement.json', {'method': 'LSTM seed mean +/- 1.96 sample seed SD; uncalibrated diagnostic',
        'window_coverage': float(covered.mean()), 'equal_engine_coverage': float(naive.groupby('engine_id').covered.mean().mean()),
        'mean_width': float((2*1.96*sd).mean()), 'nominal_coverage_claim': None})

    order = ['latest', 'mean_only', 'latest_mean', 'latest_mean_std', 'latest_mean_slope', 'summary', 'mean_slope', 'flattened',
             'summary_shuffled_3042', 'summary_shuffled_3043', 'summary_shuffled_3044']
    table = t.set_index('model').loc[order]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = ['#00798c' if k in ['mean_slope', 'summary', 'latest_mean_slope'] else '#92999e' for k in order]
    ax.barh(np.arange(len(table)), table.pooled_rmse, color=colors)
    for i, value in enumerate(table.pooled_rmse): ax.text(value+.3, i, f'{value:.2f}', va='center', fontsize=9)
    ax.set_yticks(np.arange(len(table)), [s.replace('_', ' ') for s in order])
    ax.invert_yaxis(); ax.set_xlim(0, 49); ax.set_xlabel('Pooled RMSE (cycles; lower is better)')
    ax.set_title('Chronological trends improve fixed-configuration HGB')
    fig.text(.02, -.01, 'Five reused development folds · 100 engines · uncapped targets · 17,731 endpoints', fontsize=9)
    save(fig, 'temporal_ablation')

    paired = pd.read_csv(temporal/'paired_intervals.csv')
    selected = paired.iloc[[0, 1, 2, 3, 5, 6, 7]].copy().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    x = selected.engine_mae_delta.to_numpy()
    ax.errorbar(x, np.arange(len(x)), xerr=[x-selected.ci_lower, selected.ci_upper-x], fmt='o', capsize=4, color='#00798c')
    labels = [f'{a.replace("_", " ")} − {b.replace("_", " ")}' for a, b in zip(selected.candidate, selected.reference)]
    ax.set_yticks(np.arange(len(x)), labels); ax.invert_yaxis(); ax.axvline(0, color='#777777', linestyle='--')
    ax.set_xlabel('Difference in equal-engine MAE (cycles; negative favors first model)')
    ax.set_title('Paired engine bootstrap: conditional on the fitted folds')
    fig.text(.02, -.02, '95% percentile intervals · 10,000 within-fold resamples · omits retraining and selection uncertainty', fontsize=9)
    save(fig, 'paired_temporal')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    selected_names = ['mean_slope', 'lstm', 'mlp', 'hybrid']
    data = combined.set_index('model').loc[selected_names]
    axes[0].bar(selected_names, data.equal_engine_mae, color=['#00798c', '#92999e', '#92999e', '#92999e'])
    axes[0].set_ylabel('Equal-engine MAE (cycles)'); axes[0].set_title('Development accuracy')
    axes[1].bar(selected_names, data.mean_fit_seconds, color='#92999e')
    axes[1].set_ylabel('Mean selection + refit time (seconds)'); axes[1].set_title('Training cost per fold and seed')
    fig.text(.02, -.02, 'Neural scores average three initialization-seed scores; no outer-engine epoch selection. CPU, four threads.', fontsize=9)
    save(fig, 'neural_tradeoffs')

    tp = pd.read_csv(temporal/'predictions.csv')
    selected_p = tp[tp.model == 'mean_slope'].copy()
    selected_p['error'] = selected_p.prediction-selected_p.actual_rul
    selected_p['bin'] = pd.cut(selected_p.actual_rul, bins=[-1, 30, 60, 100, 150, 200, 400], labels=['0–30', '31–60', '61–100', '101–150', '151–200', '>200'])
    stages = selected_p.groupby('bin', observed=True).agg(windows=('error', 'size'), signed_error=('error', 'mean'),
                mae=('error', lambda x: abs(x).mean()), sse=('error', lambda x: np.square(x).sum())).reset_index()
    stages['squared_error_share'] = stages.sse/stages.sse.sum()
    stages.to_csv(OUT/'selected_stage_errors.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(stages.bin.astype(str), stages.mae, 'o-', color='#00798c', label='Absolute error')
    axes[0].plot(stages.bin.astype(str), stages.signed_error, 'o--', color='#b35c00', label='Signed error')
    axes[0].axhline(0, color='#777777', lw=.5); axes[0].legend(); axes[0].set_ylabel('Mean error (cycles)')
    axes[1].bar(stages.bin.astype(str), 100*stages.squared_error_share, color='#00798c')
    axes[1].set_ylabel('Share of total squared error (%)')
    for ax in axes: ax.set_xlabel('True RUL range (cycles)'); ax.tick_params(axis='x', rotation=30)
    fig.suptitle('Means-and-slopes HGB: long horizons dominate squared error')
    save(fig, 'error_by_life_stage')

    rel = ROOT/'artifacts/reliability'
    if rel.exists() and (rel/'coverage.csv').exists():
        coverage = pd.read_csv(rel/'coverage.csv')
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for i, row in enumerate(coverage.itertuples()):
            axes[0].errorbar(i, row.coverage, yerr=[[row.coverage-row.descriptive_binomial_lower], [row.descriptive_binomial_upper-row.coverage]], fmt='o', color='#00798c', capsize=4)
        axes[0].set_xticks([0, 1], ['Entire trajectory', 'Sampled endpoint'])
        axes[0].axhline(.9, color='#777777', linestyle='--', label='Nominal target 90%')
        axes[0].set_ylim(0, 1.04); axes[0].set_ylabel('Empirical engine coverage'); axes[0].legend(loc='lower left')
        axes[1].bar(['Entire trajectory', 'Sampled endpoint'], coverage.width, color='#00798c')
        axes[1].set_ylabel('Constant interval width (cycles)')
        fig.suptitle('Uncertainty: separate targets, 20 evaluation engines each')
        fig.text(.02, -.02, 'Descriptive exact-binomial intervals; historical model selection reuse prevents a clean coverage guarantee.', fontsize=9)
        save(fig, 'uncertainty')
        replay = pd.read_csv(rel/'replay_predictions.csv')
        engine_metrics = pd.read_csv(rel/'evaluation_engine_metrics.csv').sort_values('mae')
        ids = [int(engine_metrics.engine_id.iloc[i]) for i in [0, len(engine_metrics)//2, -1]]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
        for ax, eid, description in zip(axes, ids, ['Lowest', 'Median-position', 'Highest']):
            g = replay[replay.engine_id == eid]
            ax.plot(g.end_cycle, g.actual_rul, color='#777777', label='True RUL (retrospective)')
            ax.plot(g.end_cycle, g.prediction, color='#00798c', label='Predicted RUL')
            ax.axhline(30, color='#b35c00', linestyle='--', lw=1, label='Threshold (30 cycles)')
            warned = g[g.warning]
            if len(warned): ax.axvline(warned.end_cycle.iloc[0], color='#b35c00', linestyle=':', label='First warning')
            ax.set_title(f'Engine {eid} · {description} MAE', fontsize=10); ax.set_xlabel('Observed cycle')
        axes[0].set_ylabel('Remaining life (cycles)'); axes[0].legend(fontsize=8)
        fig.text(.02, -.10, '20 held-out development replay engines; examples chosen by error rank, not to imply representative safety.', fontsize=9)
        save(fig, 'warning_examples')
    official = ROOT/'artifacts/official_test/predictions.csv'
    if official.exists():
        endpoints = pd.read_csv(official)
        endpoints['error'] = endpoints.prediction-endpoints.actual_rul
        endpoints['nasa_contribution'] = np.expm1(np.where(endpoints.error < 0, -endpoints.error/13, endpoints.error/10))
        endpoints['score_share'] = endpoints.nasa_contribution/endpoints.nasa_contribution.sum()
        endpoints.sort_values('nasa_contribution', ascending=False).to_csv(OUT/'official_endpoint_errors.csv', index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].scatter(endpoints.actual_rul, endpoints.prediction, color='#00798c', s=16, alpha=.75)
        axes[0].plot([0, 280], [0, 280], color='#777777', linestyle='--')
        for e in [23, 1]:
            row = endpoints[endpoints.engine_id == e].iloc[0]
            axes[0].annotate(f'Engine {e}', (row.actual_rul, row.prediction), xytext=(8, 2), textcoords='offset points', fontsize=8)
        axes[0].set_xlabel('True endpoint RUL (cycles)'); axes[0].set_ylabel('Predicted RUL (cycles)')
        shares = [endpoints.loc[endpoints.engine_id == e, 'score_share'].iloc[0] for e in [23, 1]]
        axes[1].bar(['Engine 23', 'Engine 1', 'Other 98'], 100*np.array([*shares, 1-sum(shares)]), color=['#b35c00', '#b35c00', '#92999e'])
        axes[1].set_ylabel('Share of NASA asymmetric score (%)')
        fig.suptitle('Frozen official endpoints: severe overestimation failures')
        fig.text(.02, -.08, 'Post-evaluation diagnostic only · same frozen model · uncapped targets · no retuning', fontsize=9)
        save(fig, 'official_endpoint_failures')
    write_json(OUT/'figure_sources.json', {'temporal_manifest': sha256(temporal/'manifest.json'),
        'neural_manifest': sha256(neural/'manifest.json'), 'generator': 'scripts/analyze_results.py',
        'figures': sorted(p.name for p in FIG.glob('*.png') if not p.name.startswith('app_')),
        'browser_screenshots': 'See reports/browser_validation.json; generated by Chromium inspection, not this plotting script.'})


if __name__ == '__main__': main()
