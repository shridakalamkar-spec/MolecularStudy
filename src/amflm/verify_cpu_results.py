"""Rescore archived CPU predictions and validate the published metrics."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from amflm.statistical_validation import collect

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); a=p.parse_args()
    rows=collect([a.root])
    if not rows: raise ValueError('No run records')
    count=0
    for path in a.root.rglob('metrics.json'):
        r=json.loads(path.read_text())
        # Preserve exact float64 ties in tree probabilities for ROC-AUC.
        d=pd.read_csv(path.with_name('test_predictions.csv'),float_precision='round_trip')
        tasks=r['task_names']; split=json.loads(path.with_name('split.json').read_text())
        if list(d.filtered_index)!=split['test_idx']: raise ValueError(f'Index mismatch {path}')
        y=d[[t+'_label' for t in tasks]].to_numpy(); pred=d[[t+'_prediction' for t in tasks]].to_numpy(); mask=np.isfinite(y)
        if r['test']['primary_metric']=='rmse':
            value=np.sqrt(np.mean((y[mask]-pred[mask])**2))
        else:
            value=np.mean([roc_auc_score(y[mask[:,j],j],pred[mask[:,j],j]) for j in range(len(tasks)) if len(np.unique(y[mask[:,j],j]))==2])
        if not np.isclose(value,r['test']['primary'],rtol=1e-7,atol=1e-8): raise ValueError(f'Metric mismatch {path}: {value}')
        count+=1
    print(f'VALIDATED: {count} saved predictions independently rescored; test indices match manifests.')
if __name__=='__main__':main()
