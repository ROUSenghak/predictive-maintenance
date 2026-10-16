import json,pathlib,time,sys
root=pathlib.Path(sys.argv[1]).expanduser().resolve()
out=pathlib.Path(sys.argv[2]).expanduser().resolve()
out.mkdir(parents=True, exist_ok=True)
import os
os.environ['PREDICTIVE_MAINTENANCE_ROOT']=str(root)
n=json.loads((root/'notebooks/06_robustness_and_engine_level_cv.ipynb').read_text())
ns={'__name__':'audit_reproduction'}
for idx in [4,6,8,10,12,14,16]:
 exec(compile(''.join(n['cells'][idx]['source']),f'notebook06-cell{idx}','exec'),ns)
ns['MAX_EPOCHS']=2;ns['INIT_SEEDS']=(42,);ns['MODE']='diagnostic'
exec(compile(''.join(n['cells'][18]['source']),'notebook06-cell18','exec'),ns)
ns['OOF'].to_csv(out / 'smoke_original06_predictions.csv',index=False)
print('ORIGINAL SMOKE PASSED',flush=True)
ns['MAX_EPOCHS']=40;ns['INIT_SEEDS']=(42,43,44);ns['MODE']='full'
exec(compile(''.join(n['cells'][18]['source']),'notebook06-cell18','exec'),ns)
ns['OOF'].to_csv(out / 'reproduced_original06_predictions.csv',index=False)
ns['durations'].to_csv(out / 'reproduced_original06_durations.csv',index=False)
ns['timings'].to_csv(out / 'reproduced_original06_timings.csv',index=False)
ns['learning_history'].to_csv(out / 'reproduced_original06_learning.csv',index=False)
print('ORIGINAL FULL REPRODUCTION PASSED',flush=True)

(out / 'reproduction_run.json').write_text(json.dumps({'versions': ns['VERSIONS'], 'hardware': ns['HARDWARE'], 'elapsed_seconds': ns['RUN_SECONDS'], 'configuration': {'window': 30, 'init_seeds': [42,43,44], 'hgb': ns['HGB_PARAMS'], 'max_epochs': 40, 'patience': 7}, 'folds': [{k: v.tolist() if hasattr(v, 'tolist') else v for k,v in f.items()} for f in ns['folds']]}, indent=2))
