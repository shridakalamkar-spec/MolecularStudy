"""AMFLM Colab orchestrator. No synthetic or historical scores are included."""
from __future__ import annotations
import argparse, hashlib, importlib.metadata as md, json, math, os, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, mean_absolute_error

SEEDS=[13,21,42,87,100,123,202,340,512,1024]
DATASETS=['esol','freesolv','bbbp','clintox']
NEURAL=['full','no_adaptive_fusion','no_cross_attention','smiles_only','graph_only']
CPU=['fingerprint_rf','fingerprint_extra_trees']
METRIC={d:('rmse' if d in DATASETS[:2] else 'roc_auc') for d in DATASETS}
MODEL_ID='DeepChem/ChemBERTa-77M-MLM'
PKGS=['torch','transformers','tokenizers','huggingface-hub','safetensors','numpy','pandas','scikit-learn','scipy','rdkit','PyYAML','tqdm','matplotlib']
def read_json(p): return json.loads(Path(p).read_text())
def write_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(t,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def canonical(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def utc(): return datetime.now(timezone.utc).isoformat()
def split_sig(x): return {k:x.get(k) for k in ['smiles_sha256','source_sha256','rdkit_version','train_idx','valid_idx','test_idx']}
def package_versions(): return {k:md.version(k) for k in PKGS}
def run_path(root,d,m,s): return root/('neural_runs' if m in NEURAL else 'cpu_runs')/d/m/f'seed_{s}'
def keys():
    return [(d,m,s) for d in DATASETS for m in NEURAL+CPU for s in SEEDS]
def protocol(root): return read_json(root/'protocol.json')
def protocol_digest(root): return canonical(protocol(root))

def preflight(root,source,bundle,allow_new_split=False):
    import torch, yaml
    from huggingface_hub import HfApi, snapshot_download
    from amflm.config import load_config
    from amflm.data import prepare_data,split_manifest
    root.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.is_available(), 'No CUDA GPU. Select Runtime > Change runtime type > GPU.'
    old = protocol(root) if (root/'protocol.json').is_file() else None
    versions=package_versions()
    runtime={'python':sys.version.split()[0],'packages':versions,'torch_cuda':torch.version.cuda}
    if old and old['runtime']!=runtime:
        raise RuntimeError('Python/package/CUDA build changed since this study began. Restore the pinned environment or use a new study folder; do not mix runs.')
    model_rev=old['checkpoint_revision'] if old else HfApi().model_info(MODEL_ID).sha
    assert model_rev and len(model_rev)==40,'Expected immutable checkpoint commit hash'
    snapshot=snapshot_download(repo_id=MODEL_ID,revision=model_rev,allow_patterns=['*.json','*.txt','*.model','*.safetensors','pytorch_model.bin','pytorch_model-*.bin'])
    # Deliberately keep unchanged model/training hyperparameters from the archived reviewer config.
    base=source/'configs/reviewer.yaml'
    proposed={'design_version':'colab-ten-seed-v1','source_commit_context':'1c00737d9fbffca91f33871cdd32af0b361b19ce','bundle_sha256':sha(bundle),'driver_sha256':sha(__file__),'base_config_sha256':sha(base),'checkpoint_id':MODEL_ID,'checkpoint_revision':model_rev,'runtime':runtime,'datasets':DATASETS,'seed_list':SEEDS,'neural_models':NEURAL,'cpu_controls':CPU,'cpu_trees':500,'split_signatures':{}}
    scratch=Path(tempfile.mkdtemp(prefix='reference_'))
    try:
        for ds in DATASETS:
            cfg=load_config(base);cfg.dataset=ds;cfg.data_dir=str(source/'data')
            prep=prepare_data(cfg)
            sp=split_manifest(prep,cfg)
            # Explicit checks before any optimization.
            parts=[sp[k+'_idx'] for k in ['train','valid','test']]
            assert sorted(sum(parts,[]))==list(range(len(prep.records)))
            scaffold_sets=[{prep.records[i].scaffold for i in part} for part in parts]
            assert all(not scaffold_sets[i]&scaffold_sets[j] for i in range(3) for j in range(i))
            counts={}
            for part,ids in zip(['train','valid','test'],parts):
                counts[part]={}
                for j,t in enumerate(prep.task_names):
                    yy=[float(prep.records[i].y[j]) for i in ids if prep.records[i].y_mask[j]]
                    assert yy, f'{ds}/{part}/{t}: no observations'
                    if ds in DATASETS[2:]:
                        assert set(yy)=={0.,1.}, f'{ds}/{part}/{t}: both classes required'
                    counts[part][t]={'n':len(yy),'positive':int(sum(yy)) if ds in DATASETS[2:] else None}
            sp['label_counts']=counts;sp['tasks']=prep.task_names
            proposed['split_signatures'][ds]=canonical(split_sig(sp))
            previous=source/'reference_splits'/f'{ds}.json'
            if previous.exists():
                h=read_json(previous)
                same=all(sp[k]==h[k] for k in ['smiles_sha256','source_sha256','train_idx','valid_idx','test_idx'])
                if not same and not allow_new_split:
                    raise RuntimeError(f'{ds}: split differs from historical CPU archive. Investigate first; only use --allow-new-split with a documented new study. Never combine historical results.')
                print(ds,'historical indices + data identical:',same,'RDKit:',sp['rdkit_version'],flush=True)
            out=scratch/ds;out.mkdir()
            write_json(out/'split.json',sp)
            rows=[]
            for i in parts[2]:
                r=prep.records[i];row={'filtered_index':i,'smiles':r.smiles}
                row.update({f'y_{t}':float(r.y[j]) if r.y_mask[j] else np.nan for j,t in enumerate(prep.task_names)})
                rows.append(row)
            pd.DataFrame(rows).to_csv(out/'test_truth.csv',index=False)
            if old:
                assert sha(out/'test_truth.csv')==sha(root/'reference'/ds/'test_truth.csv'),f'{ds}: test truth changed'
        if old and old!=proposed:
            raise RuntimeError('Study protocol changed. Use original notebook + environment or a new folder.')
        if not old:
            if any((root/x).exists() for x in ['neural_runs','cpu_runs']):raise RuntimeError('Existing runs without protocol; use another folder.')
            if (root/'reference').exists(): shutil.rmtree(root/'reference')
            shutil.copytree(scratch,root/'reference')
            shutil.copy2(bundle,root/'source_and_data.zip')
            shutil.copy2(__file__,root/'colab_runner.py')
            shutil.copy2(base,root/'reviewer_config.yaml')
            write_json(root/'protocol.json',proposed)
        session={'time':utc(),'runtime':runtime,'gpu':torch.cuda.get_device_name(0),'gpu_vram_bytes':torch.cuda.get_device_properties(0).total_memory,'snapshot_revision':model_rev}
        write_json(root/'sessions'/f'{time.time_ns()}.json',session)
        # This config is local to each Colab runtime; the pinned revision is in the protocol.
        cfg=yaml.safe_load(base.read_text());cfg['model']['chemberta_checkpoint']=snapshot
        cfg['data_dir']=str(source/'data');cfg['device']='cuda';cfg['deterministic']=True
        session_config=source/'configs/colab_resolved.yaml';session_config.write_text(yaml.safe_dump(cfg,sort_keys=False))
        print('Preflight passed. Checkpoint revision:',model_rev, 'GPU:',session['gpu'],flush=True)
        return session_config
    finally: shutil.rmtree(scratch,ignore_errors=True)

def validate_run(p,root,d,m,s,require_marker=True):
    p=Path(p)
    if require_marker:
        marker=read_json(p/'COMPLETE.json')
        if marker['protocol_sha256']!=protocol_digest(root): raise ValueError(f'Protocol mismatch: {p}')
        if marker['identity']!=[d,m,s]: raise ValueError(f'Run identity mismatch: {p}')
        for n,h in marker['files'].items():
            if sha(p/n)!=h: raise ValueError(f'Artifact hash mismatch: {p/n}')
    r=read_json(p/'metrics.json');sp=read_json(p/'split.json')
    if (r['dataset'],r['ablation'],r['seed'])!=(d,m,s):raise ValueError(f'Wrong result identity {p}')
    ref=read_json(root/'reference'/d/'split.json')
    if split_sig(sp)!=split_sig(ref):raise ValueError(f'Split mismatch: {p}')
    if r['task_names']!=ref['tasks']:raise ValueError(f'Task mismatch: {p}')
    truth=pd.read_csv(root/'reference'/d/'test_truth.csv',float_precision='round_trip',dtype={'smiles':str})
    pred=pd.read_csv(p/'test_predictions.csv',float_precision='round_trip',dtype={'smiles':str})
    if len(pred)!=len(truth):raise ValueError(f'Prediction row count mismatch: {p}')
    if m in NEURAL:
        if pred.smiles.tolist()!=truth.smiles.tolist():raise ValueError(f'Test SMILES order mismatch: {p}')
        if r['best_val_primary'] is None or not math.isfinite(r['best_val_primary']):raise ValueError(f'Non-finite validation outcome: {p}')
        for f in ['history.json','resolved_config.yaml','environment.json','test_modality_weights.csv','checkpoint_record.json']:
            if not (p/f).exists():raise ValueError(f'Missing {f}: {p}')
    elif pred.filtered_index.tolist()!=truth.filtered_index.tolist():raise ValueError(f'Test index order mismatch: {p}')
    primary=[];all_errors=[];secondary=[]
    for t in r['task_names']:
        y=pred[f'y_{t}' if m in NEURAL else t+'_label'].to_numpy(float)
        z=pred[f'pred_{t}' if m in NEURAL else t+'_prediction'].to_numpy(float)
        expected=truth[f'y_{t}'].to_numpy(float)
        # Both pipelines store labels as float32; Pandas may serialize them with shortest-roundtrip decimal text.
        if not np.array_equal(y.astype(np.float32),expected.astype(np.float32),equal_nan=True):raise ValueError(f'Test label mismatch: {p}, {t}')
        y=expected
        if not np.isfinite(z).all():raise ValueError(f'Non-finite predictions: {p}')
        mask=np.isfinite(y)
        y,z=y[mask],z[mask]
        val={'dataset':d,'model':m,'seed':s,'task':t,'n_test':len(y)}
        if METRIC[d]=='rmse':
            err=(y-z)**2;all_errors.extend(err.tolist())
            val.update(rmse=float(np.sqrt(err.mean())),mae=float(mean_absolute_error(y,z)))
        else:
            if set(y)!={0.,1.} or ((z<0)|(z>1)).any():raise ValueError(f'Invalid classification labels/probabilities: {p}')
            # Minority class is based only on observed test class counts; descriptive AP.
            minority=0 if y.mean()>.5 else 1
            ym,zm=(1-y,1-z) if minority==0 else (y,z)
            auc=float(roc_auc_score(y,z));primary.append(auc)
            val.update(roc_auc=auc,minority_class=minority,minority_prevalence=float(ym.mean()),minority_ap=float(average_precision_score(ym,zm)),brier=float(brier_score_loss(y,z)))
        secondary.append(val)
    score=float(np.sqrt(np.mean(all_errors))) if METRIC[d]=='rmse' else float(np.mean(primary))
    test=r['test']
    if test['primary_metric']!=METRIC[d] or test['primary'] is None or not math.isclose(score,test['primary'],rel_tol=2e-6,abs_tol=2e-7):
        raise ValueError(f'Independent primary rescore mismatch: {p}, {score} vs {test}')
    return secondary

def publish(local,root,d,m,s,keep_checkpoints):
    local=Path(local)
    if m in NEURAL:
        cp=local/'checkpoint.pt'
        if not cp.exists():raise ValueError('Best checkpoint missing')
        write_json(local/'checkpoint_record.json',{'sha256':sha(cp),'size_bytes':cp.stat().st_size,'retained':keep_checkpoints})
        if not keep_checkpoints:cp.unlink()
    validate_run(local,root,d,m,s,False)
    dst=run_path(root,d,m,s);dst.parent.mkdir(parents=True,exist_ok=True)
    if (dst/'COMPLETE.json').exists():
        validate_run(dst,root,d,m,s);return
    if dst.exists(): 
        q=root/'quarantine'/d/m/f'seed_{s}_{time.time_ns()}';q.parent.mkdir(parents=True,exist_ok=True);shutil.move(dst,q)
    shutil.copytree(local,dst)
    files={str(f.relative_to(dst)):sha(f) for f in sorted(dst.rglob('*')) if f.is_file() and f.name!='COMPLETE.json'}
    write_json(dst/'COMPLETE.json',{'identity':[d,m,s],'protocol_sha256':protocol_digest(root),'files':files,'completed_at':utc()})
    validate_run(dst,root,d,m,s)

def complete(root,d,m,s):
    p=run_path(root,d,m,s)
    if not (p/'COMPLETE.json').exists():return False
    validate_run(p,root,d,m,s);return True

def launch(cmd,log,cwd):
    log.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    with log.open('w') as f:
        proc=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in proc.stdout:
                f.write(line);f.flush();print(line,end='',flush=True)
            if proc.wait()!=0:raise RuntimeError(f'Training subprocess exited {proc.returncode}; see {log}')
        finally:
            if proc.poll() is None:proc.terminate();proc.wait()

def do_job(root,source,d,s,m=None,keep_checkpoints=False):
    stage=Path(tempfile.mkdtemp(prefix='amflm_job_'))
    log=stage/'run.log';is_neural=m is not None
    try:
        if is_neural:
            cmd=[sys.executable,'-m','amflm.train','--config',str(source/'configs/colab_resolved.yaml'),'--dataset',d,'--ablation',m,'--seed',str(s),'--output-dir',str(stage/'outputs'),'--device','cuda']
            launch(cmd,log,source)
            p=stage/'outputs'/d/m/f'seed_{s}'
            shutil.copy2(log,p/'training.log')
            publish(p,root,d,m,s,keep_checkpoints)
        else:
            cmd=[sys.executable,'-m','amflm.cpu_benchmarks','--data-dir',str(source/'data/raw'),'--output-dir',str(stage/'outputs'),'--datasets',d,'--seeds',str(s),'--trees','500']
            launch(cmd,log,source)
            for model in CPU:
                if complete(root,d,model,s):continue
                p=stage/'outputs'/d/model/f'seed_{s}'
                shutil.copy2(log,p/'training.log');publish(p,root,d,model,s,False)
    except BaseException:
        failure=root/'failures'/f'{d}_{m or "cpu_pair"}_{s}_{time.time_ns()}.log'
        failure.parent.mkdir(parents=True,exist_ok=True)
        if log.exists():shutil.copy2(log,failure)
        print('Incomplete job; no completion marker written for unfinished run. Failure log:',failure,flush=True)
        raise
    finally:shutil.rmtree(stage,ignore_errors=True)

def execute(root,source,selected,max_neural,max_cpu,hours,keep):
    assert (source/'configs/colab_resolved.yaml').exists(),'Run preflight in this runtime first.'
    start=time.monotonic()
    def time_left():return (time.monotonic()-start)<3600*hours
    n=0
    # GPU training first to use scarce GPU time; CPU pairs can be run separately.
    for d in selected:
        for m in NEURAL:
            for s in SEEDS:
                if n>=max_neural or not time_left():break
                if complete(root,d,m,s):continue
                print(f'Neural job {d}/{m}/{s}',flush=True);do_job(root,source,d,s,m,keep);n+=1
            if n>=max_neural or not time_left():break
        if n>=max_neural or not time_left():break
    c=0
    for d in selected:
        for s in SEEDS:
            if c>=max_cpu or not time_left():break
            if all(complete(root,d,m,s) for m in CPU):continue
            print(f'CPU pair {d}/{s}',flush=True);do_job(root,source,d,s);c+=1
        if c>=max_cpu or not time_left():break
    print(f'This session completed {n} neural jobs and {c} CPU pairs.',flush=True)

def status(root,write=True):
    rows=[]
    for d,m,s in keys():
        done=complete(root,d,m,s)
        rows.append({'dataset':d,'model':m,'seed':s,'status':'verified' if done else 'not_completed'})
    df=pd.DataFrame(rows)
    group=df.assign(done=df.status.eq('verified')).groupby(['dataset','model'],sort=False).done.sum().unstack(fill_value=0)
    print(group.to_string());print(f'Completed {sum(df.status=="verified")}/{len(df)} model-dataset-seed runs.')
    if write:df.to_csv(root/'progress.csv',index=False)
    return df

def export(root,source):
    from amflm.statistical_validation import collect,analyze,write
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import stats
    df=status(root)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    with tempfile.TemporaryDirectory(prefix='amflm_export_') as tmp:
        pkg=Path(tmp)/'AMFLM_results';pkg.mkdir()
        for filename in ['protocol.json','source_and_data.zip','colab_runner.py','reviewer_config.yaml','requirements.lock.txt','progress.csv']:
            if (root/filename).is_file():shutil.copy2(root/filename,pkg/filename)
        for dirname in ['reference','sessions']:
            if (root/dirname).is_dir():shutil.copytree(root/dirname,pkg/dirname)
        extra=[]
        for r in df.itertuples():
            if r.status!='verified':continue
            p=run_path(root,r.dataset,r.model,r.seed)
            extra+=validate_run(p,root,r.dataset,r.model,r.seed)
            dst=pkg/p.relative_to(root)
            shutil.copytree(p,dst,ignore=shutil.ignore_patterns('checkpoint.pt'))
            marker=read_json(dst/'COMPLETE.json')
            if 'checkpoint.pt' in marker['files']:
                marker['files'].pop('checkpoint.pt');marker['checkpoint_exported']=False
                write_json(dst/'COMPLETE.json',marker)
        out=pkg/'results';out.mkdir()
        verified=int(df.status.eq('verified').sum())
        write_json(out/'completeness.json',{'expected_neural':200,'expected_cpu':80,'verified_neural':int(df.loc[df.model.isin(NEURAL),'status'].eq('verified').sum()),'verified_cpu':int(df.loc[df.model.isin(CPU),'status'].eq('verified').sum()),'complete':verified==280,'expected_ablation_holm_family':16,'expected_cpu_baseline_holm_family':8,'external_named_neural_baselines_reproduced':False})
        if extra:
            secondary=pd.DataFrame(extra);secondary.to_csv(out/'secondary_seed_metrics.csv',index=False)
            measures=[x for x in ['rmse','mae','roc_auc','minority_ap','brier'] if x in secondary]
            secondary.groupby(['dataset','model','task'],sort=False)[measures].agg(['count','mean','std']).to_csv(out/'secondary_summary.csv')
            rows=collect([pkg/'neural_runs',pkg/'cpu_runs'])
            summaries,comparisons=analyze(rows,SEEDS,'full',CPU,NEURAL[1:])
            for r in rows:r['path']=str(Path(r['path']).relative_to(pkg))
            write(out/'seed_wise_results.csv',rows,['dataset','model','seed','metric','value','path'])
            write(out/'statistical_summary.csv',summaries,['dataset','model','metric','complete','n','mean','sd','ci_low','ci_high'])
            fields=['family','dataset','reference','model','metric','n','mean','sd','ci_low','ci_high','cohen_dz','p_raw','wilcoxon_p','p_holm']
            write(out/'significance.csv',comparisons,fields)
            # A second adjusted Holm family for Wilcoxon, only if complete.
            from amflm.statistical_validation import holm
            for fam,count in [('baseline',8),('ablation',16)]:
                rr=[x for x in comparisons if x['family']==fam]
                adjusted=holm([x['wilcoxon_p'] for x in rr]) if len(rr)==count and all(x['wilcoxon_p'] is not None for x in rr) else [None]*len(rr)
                for x,h in zip(rr,adjusted):x['wilcoxon_p_holm']=h
            write(out/'significance_with_wilcoxon_holm.csv',comparisons,fields+['wilcoxon_p_holm'])
            # Generated tables include only complete ten-seed groups.
            labels={'full':'AMFLM','no_adaptive_fusion':'No adaptive fusion','no_cross_attention':'No cross-attention','smiles_only':'SMILES only','graph_only':'Graph only','fingerprint_rf':'Morgan + RF','fingerprint_extra_trees':'Morgan + ET'}
            def cell(d,m):
                r=next((r for r in summaries if r['dataset']==d and r['model']==m and r['complete']),None)
                return f"${r['mean']:.4f} \\pm {r['sd']:.4f}$" if r else '--'
            for filename,models in [('baseline_table.tex',['full']+CPU),('ablation_table.tex',NEURAL)]:
                lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Model & ESOL & FreeSolv & BBBP & ClinTox \\',r'\midrule']
                lines += [labels[m]+' & '+' & '.join(cell(d,m) for d in DATASETS)+r' \\' for m in models]
                lines += [r'\bottomrule',r'\end{tabular}']
                (out/filename).write_text('\n'.join(lines)+'\n')
            for typ,ds_list in [('regression',DATASETS[:2]),('classification',DATASETS[2:])]:
                for group,models in [('baseline',['full']+CPU),('ablation',NEURAL)]:
                    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
                    for ax,d in zip(axs,ds_list):
                        rs=[r for m in models for r in summaries if r['dataset']==d and r['model']==m and r['complete']]
                        ax.set_title(d.upper());ax.set_ylabel('RMSE (lower is better)' if typ=='regression' else 'ROC-AUC (higher is better)')
                        if rs:
                            x=np.arange(len(rs));ax.bar(x,[r['mean'] for r in rs],yerr=[r['sd'] for r in rs],color=['#22577a' if r['model']=='full' else '#58a4a1' for r in rs],capsize=4)
                            ax.set_xticks(x,[labels[r['model']] for r in rs],rotation=25,ha='right')
                            if typ=='classification':ax.set_ylim(0,1.05)
                        else:ax.text(.5,.5,'No complete ten-seed groups',ha='center',va='center',transform=ax.transAxes)
                        ax.spines[['top','right']].set_visible(False)
                    fig.savefig(out/f'{group}_{typ}.pdf');fig.savefig(out/f'{group}_{typ}.png',dpi=250);plt.close(fig)
        (out/'README.txt').write_text('Actual verified results only. Incomplete groups may appear in descriptive CSVs, but are omitted from manuscript tables and plots. Holm adjustment is withheld for incomplete hypothesis families. Paired intervals/tests are conditional on a shared fixed scaffold split; do not interpret as across-split uncertainty. Positive paired differences favor AMFLM. No six historical named external neural baselines were reproduced. Checkpoint weight files are excluded from the export to limit size; retained weights, if enabled, remain in Drive. Consult completeness.json before reporting.\n')
        zip_path=root/'exports'/f'AMFLM_actual_results_{stamp}.zip';zip_path.parent.mkdir(parents=True,exist_ok=True)
        tmpzip=Path(tmp)/'out.zip'
        with zipfile.ZipFile(tmpzip,'w',zipfile.ZIP_DEFLATED) as z:
            for p in pkg.rglob('*'):
                if p.is_file():z.write(p,p.relative_to(pkg.parent))
        shutil.copy2(tmpzip,zip_path)
        with zipfile.ZipFile(zip_path) as z:assert z.testzip() is None
    print('EXPORT:',str(zip_path),flush=True)
    return zip_path

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','run','status','export']);p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--bundle',type=Path);p.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS);p.add_argument('--max-neural',type=int,default=1);p.add_argument('--max-cpu',type=int,default=2);p.add_argument('--hours',type=float,default=3);p.add_argument('--keep-checkpoints',action='store_true');p.add_argument('--allow-new-split',action='store_true');a=p.parse_args()
    if a.action=='preflight':preflight(a.root,a.source,a.bundle,a.allow_new_split)
    elif a.action=='run':execute(a.root,a.source,a.datasets,a.max_neural,a.max_cpu,a.hours,a.keep_checkpoints);status(a.root)
    elif a.action=='status':status(a.root)
    else:export(a.root,a.source)
if __name__=='__main__':main()
