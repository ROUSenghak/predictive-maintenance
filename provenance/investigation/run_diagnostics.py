"""Recompute exploratory diagnostics from saved out-of-fold predictions.
Run from this package directory: python run_diagnostics.py
No raw test data, trained-model loading, or model training is performed.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
record=json.loads((root/'audit_record.json').read_text())
t=record['tables']['OOF']
o=pd.DataFrame(t['data'],columns=t['columns']).sort_values(['engine_id','end_cycle']).reset_index(drop=True)
seeds=[f'LSTM seed {s}' for s in (42,43,44)]
o['LSTM ensemble']=o[seeds].mean(axis=1)
o['50:50 blend']=(o['HGB summary']+o['LSTM ensemble'])/2
models=['HGB summary','HGB latest','Ridge full']+seeds+['LSTM ensemble','50:50 blend']
rows=[]
for name in models:
    e=o[name]-o.actual_rul
    for label,m in [('all',o.actual_rul>=0),('0-30',o.actual_rul<=30),('31-100',o.actual_rul.between(31,100)),('>100',o.actual_rul>100),('>200',o.actual_rul>200)]:
        rows.append(dict(model=name,stage=label,n=int(m.sum()),mae=abs(e[m]).mean(),
            rmse=np.sqrt((e[m]**2).mean()),bias=e[m].mean(),sse_share=(e[m]**2).sum()/(e**2).sum(),
            over_10=(e[m]>10).mean(),p95_abs=abs(e[m]).quantile(.95)))
pd.DataFrame(rows).to_csv(root/'oof_diagnostics.csv',index=False)
sd=o[seeds].std(axis=1,ddof=1)
rows=[]
for label,m in [('all',o.actual_rul>=0),('0-30',o.actual_rul<=30),('31-100',o.actual_rul.between(31,100)),('>100',o.actual_rul>100)]:
    rows.append(dict(stage=label,windows=int(m.sum()),
        coverage=float((abs(o.loc[m,'LSTM ensemble']-o.actual_rul[m])<=1.96*sd[m]).mean()),
        mean_width=float((3.92*sd[m]).mean())))
pd.DataFrame(rows).to_csv(root/'naive_uncertainty.csv',index=False)

a=pd.read_csv(root/'ablation_results/predictions.csv')
b=pd.read_csv(root/'order_control_results/predictions.csv')
keys=['engine_id','end_cycle','actual_rul','fold']
merged=a.merge(b,on=keys,validate='one_to_one')
assert len(merged)==17731 and merged.engine_id.nunique()==100
models=[c for c in merged if c not in keys]
engine_mae=pd.DataFrame({m:abs(merged[m]-merged.actual_rul).groupby(merged.engine_id).mean() for m in models})
rng=np.random.default_rng(2042);parts=[]
for fold in record['folds']:
    locations=np.searchsorted(engine_mae.index.to_numpy(),fold['outer_valid'])
    parts.append(rng.choice(locations,(10000,len(locations)),replace=True))
draws=np.concatenate(parts,axis=1)
comparisons=[('latest_mean','latest'),('latest_mean_slope','latest_mean'),('summary','latest_mean_std'),
    ('summary','latest_mean_slope'),('summary_age','summary'),('summary_engine_balanced','summary'),
    ('summary','flattened'),('summary','summary_shuffled'),('mean_slope','summary')]
results=[]
for candidate,reference in comparisons:
    delta=(engine_mae[candidate]-engine_mae[reference]).to_numpy()
    lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
    results.append(dict(candidate=candidate,reference=reference,engine_mae_delta=float(delta.mean()),
        ci_lower=float(lo),ci_upper=float(hi),engines_improved=int((delta<0).sum())))
paired=pd.DataFrame(results);paired.to_csv(root/'paired_intervals.csv',index=False)
folds=pd.concat([pd.read_csv(root/'ablation_results/fold_metrics.csv'),pd.read_csv(root/'order_control_results/fold_metrics.csv')])
folds.to_csv(root/'all_fold_metrics.csv',index=False)
summary=folds.groupby('model')[['rmse','mae','engine_mae','near_mae']].agg(['mean','std'])
summary.to_csv(root/'all_model_summary.csv')
print(summary.round(3).to_string())
print(paired.round(3).to_string(index=False))
print('Recomputed saved-prediction diagnostics; all intervals are exploratory, conditional, and not multiplicity-adjusted.')
