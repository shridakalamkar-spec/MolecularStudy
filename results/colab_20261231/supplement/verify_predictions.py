"""No neural or RDKit dependency; verifies archived primary metrics and split identities."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
root=Path(sys.argv[1])
count=0; splits={}; seen=set()
for file in sorted(root.rglob('metrics.json')):
    d=json.loads(file.read_text())
    split=json.loads(file.with_name('split.json').read_text())
    p=pd.read_csv(file.with_name('test_predictions.csv'),float_precision='round_trip')
    dataset,model,seed=file.relative_to(root).parts[:3]
    assert (dataset,model,seed) not in seen
    seen.add((dataset,model,seed))
    train,valid,test=[split[k] for k in ['train_idx','valid_idx','test_idx']]
    assert set(train).isdisjoint(valid) and set(train).isdisjoint(test) and set(valid).isdisjoint(test)
    assert list(p.filtered_index)==test
    if dataset in splits: assert splits[dataset]==(train,valid,test)
    else: splits[dataset]=(train,valid,test)
    y=p[[t+'_label' for t in d['task_names']]].to_numpy()
    z=p[[t+'_prediction' for t in d['task_names']]].to_numpy()
    mask=np.isfinite(y)
    if d['test']['primary_metric']=='rmse':
        score=np.sqrt(np.mean((y[mask]-z[mask])**2))
    else:
        score=np.mean([roc_auc_score(y[mask[:,j],j],z[mask[:,j],j]) for j in range(y.shape[1]) if len(np.unique(y[mask[:,j],j]))==2])
    assert np.isclose(score,d['test']['primary'],rtol=1e-7,atol=1e-8),(file,score)
    count+=1
assert count==80 and len(seen)==80 and len(splits)==4
assert set(seen)=={(d,m,f'seed_{s}') for d in splits for m in ['fingerprint_rf','fingerprint_extra_trees'] for s in [13,21,42,87,100,123,202,340,512,1024]}
print('PASS: 80 primary test metrics independently rescored; exact test index order, shared partitions, disjointness, and all planned CPU fits verified.')
