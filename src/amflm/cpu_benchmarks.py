"""Independent fingerprint baselines using the repository's exact filtering and split rules.
No torch or pretrained checkpoint necessary. Not reproductions of named neural baselines.
"""
import argparse, hashlib, json, platform, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import rdkit, sklearn
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from amflm.features import featurize_molecule
from amflm.splits import bemis_murcko_split, require_nonempty

SEEDS = [13,21,42,87,100,123,202,340,512,1024]
SPECS = {
'esol': ('delaney-processed.csv',['measured log solubility in mols per litre'],'rmse'),
'freesolv': ('SAMPL.csv',['expt'],'rmse'),
'bbbp': ('BBBP.csv',['p_np'],'roc_auc'),
'clintox': ('clintox.csv.gz',['FDA_APPROVED','CT_TOX'],'roc_auc')}
def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=Path('data/raw')); p.add_argument('--output-dir',type=Path,default=Path('cpu_runs')); p.add_argument('--datasets',nargs='+',choices=SPECS,default=list(SPECS)); p.add_argument('--seeds',nargs='+',type=int,default=SEEDS); p.add_argument('--trees',type=int,default=500); a=p.parse_args()
    for ds in a.datasets:
        fname,tasks,metric=SPECS[ds]; source=a.data_dir/fname
        if not source.exists():
            source.parent.mkdir(parents=True,exist_ok=True)
            urllib.request.urlretrieve('https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/'+fname, source)
        frame=pd.read_csv(source)
        smiles=[]; graphs=[]; labels=[]; rows=[]
        for idx,row in frame.iterrows():
            y=pd.to_numeric(row[tasks],errors='coerce').to_numpy(dtype=np.float32)
            if np.isnan(y).all(): continue
            sm=str(row['smiles']); g,_=featurize_molecule(sm)
            if g is None: continue
            smiles.append(sm); graphs.append(g); labels.append(y); rows.append(int(idx))
        y=np.stack(labels); x=np.stack([g.fingerprint for g in graphs])
        split=bemis_murcko_split(smiles,scaffolds=[g.scaffold for g in graphs]); require_nonempty(split)
        parts=[split[k] for k in ('train','valid','test')]
        assert sorted(sum(parts,[]))==list(range(len(smiles)))
        assert all(not ({graphs[i].scaffold for i in parts[j]} & {graphs[i].scaffold for i in parts[k]}) for j in range(3) for k in range(j))
        manifest={'dataset':ds,'smiles_sha256':hashlib.sha256(''.join(s+'\n' for s in smiles).encode()).hexdigest(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'rdkit_version':rdkit.__version__,'n_molecules':len(smiles),'raw_count':len(frame),'tasks':tasks,'source_rows':rows,'train_idx':parts[0],'valid_idx':parts[1],'test_idx':parts[2],'label_counts':{part:{t:{'labeled':int(np.isfinite(y[ids,j]).sum()),'positive':int((y[ids,j]==1).sum()) if metric=='roc_auc' else None,'negative':int((y[ids,j]==0).sum()) if metric=='roc_auc' else None} for j,t in enumerate(tasks)} for part,ids in zip(('train','valid','test'),parts)}}
        dump(a.output_dir/ds/'split.json',manifest)
        print(ds,len(smiles),[len(v) for v in parts],flush=True)
        for name,reg,clf in [('fingerprint_rf',RandomForestRegressor,RandomForestClassifier),('fingerprint_extra_trees',ExtraTreesRegressor,ExtraTreesClassifier)]:
            for seed in a.seeds:
                pred=[]; tr,va,te=map(np.array,parts)
                for j in range(len(tasks)):
                    ii=tr[np.isfinite(y[tr,j])]
                    model=(reg if metric=='rmse' else clf)(n_estimators=a.trees,max_features='sqrt', random_state=seed,n_jobs=2)
                    model.fit(x[ii],y[ii,j])
                    if metric=='rmse': pred.append(model.predict(x[te]))
                    else:
                        probs=model.predict_proba(x[te]); pred.append(probs[:,list(model.classes_).index(1)] if 1 in model.classes_ else np.zeros(len(te)))
                pred=np.array(pred).T; gt=y[te]; mask=np.isfinite(gt); per={}
                for j,t in enumerate(tasks):
                    m=mask[:,j]; per[t]=float(np.sqrt(np.mean((gt[m,j]-pred[m,j])**2))) if metric=='rmse' else (float(roc_auc_score(gt[m,j],pred[m,j])) if len(np.unique(gt[m,j]))==2 else None)
                score=float(np.sqrt(np.mean((gt[mask]-pred[mask])**2))) if metric=='rmse' else float(np.mean([v for v in per.values() if v is not None]))
                run=a.output_dir/ds/name/f'seed_{seed}'
                dump(run/'split.json',manifest); dump(run/'metrics.json',{'dataset':ds,'ablation':name,'seed':seed,'task_names':tasks,'test':{'primary':score,'primary_metric':metric,'per_task':per},'model':{'trees':a.trees,'max_features':'sqrt','fingerprint_bits':2048,'radius':2},'environment':{'python':platform.python_version(),'sklearn':sklearn.__version__,'rdkit':rdkit.__version__}})
                pd.DataFrame({'filtered_index':te,**{t+'_prediction':pred[:,j] for j,t in enumerate(tasks)},**{t+'_label':gt[:,j] for j,t in enumerate(tasks)}}).to_csv(run/'test_predictions.csv',index=False)
                print(ds,name,seed,score,flush=True)
if __name__=='__main__': main()
