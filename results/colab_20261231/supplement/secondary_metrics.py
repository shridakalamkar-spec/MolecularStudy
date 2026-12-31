"""Rescore saved ten-seed test predictions, without retraining.
Usage: python secondary_metrics.py /path/to/cpu_runs output_directory
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, mean_absolute_error
root, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)
rows=[]
models={'fingerprint_rf':'RF','fingerprint_extra_trees':'ET'}
seeds=[13,21,42,87,100,123,202,340,512,1024]
for dataset in ['esol','freesolv','bbbp','clintox']:
    index=None; labels=None
    for model, short in models.items():
        for seed in seeds:
            df=pd.read_csv(root/dataset/model/f'seed_{seed}'/'test_predictions.csv',float_precision='round_trip').sort_values('filtered_index')
            assert df.filtered_index.is_unique
            labcols=[c for c in df if c.endswith('_label')]
            if index is None:
                index=df.filtered_index.to_numpy(); labels=df[labcols].to_numpy()
            else:
                assert np.array_equal(index,df.filtered_index)
                assert np.array_equal(labels,df[labcols].to_numpy(),equal_nan=True)
            for col in labcols:
                task=col[:-6]; mask=df[col].notna()
                y=df.loc[mask,col].to_numpy(); p=df.loc[mask,task+'_prediction'].to_numpy()
                assert np.isfinite(p).all()
                if dataset in ['esol','freesolv']:
                    vals={'MAE':mean_absolute_error(y,p)}
                    minority='NA'; prevalence=np.nan
                else:
                    assert set(y)=={0.,1.} and np.all((p>=0)&(p<=1))
                    minority=0 if y.mean()>.5 else 1
                    ym,pm=(1-y,1-p) if minority==0 else (y,p)
                    prevalence=ym.mean()
                    vals={'ROC-AUC':roc_auc_score(y,p),'minority AP':average_precision_score(ym,pm),'Brier':brier_score_loss(y,p)}
                for metric,value in vals.items():
                    rows.append(dict(dataset=dataset,task=task,model=short,seed=seed,n=len(y),minority=minority,prevalence=prevalence,metric=metric,value=value))
raw=pd.DataFrame(rows)
raw.to_csv(out/'secondary_seed_metrics.csv',index=False)
summary=raw.groupby(['dataset','task','model','metric'],sort=False).agg(n_seeds=('seed','nunique'),n_test=('n','first'),minority=('minority','first'),prevalence=('prevalence','first'),mean=('value','mean'),sd=('value','std')).reset_index()
assert (summary.n_seeds==10).all()
summary.to_csv(out/'secondary_summary.csv',index=False)
print(summary.to_string(index=False))
