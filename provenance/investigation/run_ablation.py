"""Exploratory FD001 feature ablations. Never loads official test files.

Run: python run_ablation.py --train train_FD001.txt --record audit_record.json
Outputs are written to --out (default ablation_results).
The inherited five development folds are reused: this is not confirmation on new data.
"""
import argparse, hashlib, json, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

parser = argparse.ArgumentParser()
parser.add_argument('--train', type=Path, required=True)
parser.add_argument('--record', type=Path, required=True)
parser.add_argument('--out', type=Path, default=Path('ablation_results'))
parser.add_argument('--variants', nargs='+', default=None)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
record = json.loads(args.record.read_text())
sha = hashlib.sha256(args.train.read_bytes()).hexdigest()
assert sha == record['training_sha256']
names = [f'setting_{i}' for i in range(1,4)] + [f'sensor_{i}' for i in range(1,22)]
raw = pd.read_csv(args.train, sep=r'\s+', header=None, names=['engine_id','cycle']+names)
raw['RUL'] = (raw.groupby('engine_id').cycle.transform('max')-raw.cycle).astype('float32')
params = dict(loss='squared_error',learning_rate=.05,max_iter=200,max_leaf_nodes=15,
              min_samples_leaf=20,l2_regularization=1.,early_stopping=False,random_state=42)
variants = ['latest','mean_only','latest_mean','latest_mean_std','latest_mean_slope',
            'summary','flattened','summary_age','summary_engine_balanced']
if args.variants:
    variants=args.variants

def windows(frame, features, scaler):
    xs, keys = [], []
    for eid,g in frame.groupby('engine_id',sort=True):
        g=g.sort_values('cycle')
        v=scaler.transform(g[features].to_numpy(dtype='float32')).astype('float32')
        for end in range(29,len(g)):
            xs.append(v[end-29:end+1]);keys.append((eid,int(g.cycle.iloc[end]),float(g.RUL.iloc[end])))
    return np.asarray(xs),pd.DataFrame(keys,columns=['engine_id','end_cycle','actual_rul'])

def representations(x, keys):
    v=x.astype('float64');last=v[:,-1];mean=v.mean(axis=1);std=v.std(axis=1)
    t=np.arange(30)-14.5;slope=np.einsum('t,ntf->nf',t,v)/(t@t)
    summary=np.column_stack([last,mean,std,slope])
    rng=np.random.default_rng(3042)
    order=np.argsort(rng.random((len(v),29)),axis=1)
    shuffled=np.concatenate([np.take_along_axis(v[:,:29],order[:,:,None],axis=1),v[:,-1:]],axis=1)
    assert np.allclose(shuffled.mean(axis=1),mean) and np.allclose(shuffled.std(axis=1),std)
    assert np.array_equal(shuffled[:,-1],last)
    shuffled_slope=np.einsum('t,ntf->nf',t,shuffled)/(t@t)
    return dict(latest=last,mean_only=mean,latest_mean=np.column_stack([last,mean]),
        latest_mean_std=np.column_stack([last,mean,std]),latest_mean_slope=np.column_stack([last,mean,slope]),
        summary=summary,flattened=v.reshape(len(v),-1),summary_age=np.column_stack([summary,keys.end_cycle]),
        summary_engine_balanced=summary,mean_slope=np.column_stack([mean,slope]),
        summary_shuffled=np.column_stack([last,mean,std,shuffled_slope]))

all_predictions=[];fold_rows=[];audit=[]
with threadpool_limits(limits=4):
    for f in record['folds']:
        tr=raw[raw.engine_id.isin(f['outer_train'])];va=raw[raw.engine_id.isin(f['outer_valid'])]
        assert set(tr.engine_id).isdisjoint(set(va.engine_id))
        features=[n for n in names if tr[n].std(ddof=0)>1e-8]
        scaler=StandardScaler().fit(tr[features].to_numpy(dtype='float32'))
        x,kt=windows(tr,features,scaler);xv,kv=windows(va,features,scaler)
        ft=representations(x,kt);fv=representations(xv,kv);out=kv.copy();out['fold']=f['fold']
        counts=kt.groupby('engine_id').size()
        weights=kt.engine_id.map(1/counts).to_numpy();weights*=len(weights)/weights.sum()
        for variant in variants:
            model=HistGradientBoostingRegressor(**params);start=time.perf_counter()
            model.fit(ft[variant],kt.actual_rul,sample_weight=weights if variant.endswith('balanced') else None)
            pred=model.predict(fv[variant]);out[variant]=pred
            error=pred-kv.actual_rul.to_numpy();ae=abs(error);near=kv.actual_rul<=30
            row=dict(fold=f['fold'],model=variant,mae=float(ae.mean()),rmse=float(np.sqrt(np.mean(error**2))),
                engine_mae=float(pd.Series(ae).groupby(kv.engine_id).mean().mean()),near_mae=float(ae[near].mean()),
                seconds=time.perf_counter()-start)
            fold_rows.append(row)
        all_predictions.append(out)
        audit.append(dict(fold=f['fold'],features=features,train_engines=f['outer_train'],validation_engines=f['outer_valid'],
                          scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist()))
        print('Finished fold',f['fold'],flush=True)
oof=pd.concat(all_predictions).sort_values(['engine_id','end_cycle']).reset_index(drop=True)
assert len(oof)==17731 and not oof.duplicated(['engine_id','end_cycle']).any()
folds=pd.DataFrame(fold_rows);folds.to_csv(args.out/'fold_metrics.csv',index=False)
oof.to_csv(args.out/'predictions.csv',index=False)
summary=folds.groupby('model')[['rmse','mae','engine_mae','near_mae']].agg(['mean','std'])
summary.to_csv(args.out/'summary.csv');print(summary.round(3).to_string())
payload=record['tables']['OOF'];old=pd.DataFrame(payload['data'],columns=payload['columns']).sort_values(['engine_id','end_cycle']).reset_index(drop=True)
assert np.array_equal(old[['engine_id','end_cycle','actual_rul']],oof[['engine_id','end_cycle','actual_rul']])
reproduction={}
for new,previous in [('summary','HGB summary'),('latest','HGB latest')]:
    if new not in oof: continue
    delta=oof[new].to_numpy()-old[previous].to_numpy()
    reproduction[new]={'max_abs_prediction_difference':float(abs(delta).max()),'mean_abs_prediction_difference':float(abs(delta).mean())}
print('Baseline reproduction:',reproduction)
config=dict(training_sha256=sha,params=params,variants=variants,window_size=30,target='uncapped',clip_predictions=False,
            versions={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
            preprocessing=audit,reproduction=reproduction,official_test_read=False,
            caveat='Exploratory reuse of existing development folds; neither new holdout evidence nor exhaustive tuning.')
(args.out/'configuration.json').write_text(json.dumps(config,indent=2))
