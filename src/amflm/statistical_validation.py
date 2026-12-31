"""Strict analysis of genuinely completed runs. Never substitutes point estimates."""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
from amflm.cpu_benchmarks import SEEDS, SPECS

def summarize(vals):
    x=np.array(vals,dtype=float); n=len(x); mean=float(x.mean())
    sd=float(x.std(ddof=1)) if n>1 else None
    half=float(stats.t.ppf(.975,n-1)*sd/math.sqrt(n)) if sd is not None else None
    return dict(n=n,mean=mean,sd=sd,ci_low=mean-half if half is not None else None,ci_high=mean+half if half is not None else None)
def holm(ps):
    order=sorted(range(len(ps)),key=lambda i:ps[i]); out=[0.]*len(ps); prev=0.
    for rank,i in enumerate(order):
        prev=max(prev,min(1.,(len(ps)-rank)*ps[i])); out[i]=prev
    return out
def compare(x,y,metric):
    d=np.asarray(x)-np.asarray(y)
    if metric=='rmse': d=-d
    result=summarize(d); sd=result['sd']
    result['cohen_dz']=result['mean']/sd if sd else None
    result['p_raw']=float(stats.ttest_1samp(d,0).pvalue) if sd else (1. if np.all(d==0) else None)
    result['wilcoxon_p']=float(stats.wilcoxon(d,alternative='two-sided',method='auto').pvalue) if np.any(d) else 1.
    return result
def collect(roots):
    rows=[]; seen=set(); hashes={}
    for root in roots:
        for path in sorted(root.rglob('metrics.json')):
            r=json.loads(path.read_text()); ds=r['dataset']
            if ds not in SPECS: continue
            test=r['test']; val=test['primary']; metric=test['primary_metric']
            if val is None or not np.isfinite(val): raise ValueError(f'Invalid metric: {path}')
            if metric!=SPECS[ds][2]: raise ValueError(f'Unexpected metric: {path}')
            split=json.loads(path.with_name('split.json').read_text())
            signature=(split['smiles_sha256'],tuple(split['train_idx']),tuple(split['valid_idx']),tuple(split['test_idx']),split['rdkit_version'],tuple(r['task_names']),split.get('source_sha256'))
            if ds in hashes and signature!=hashes[ds]: raise ValueError(f'Split/task mismatch {path}')
            hashes[ds]=signature
            key=(ds,r['ablation'],r['seed'])
            if key in seen: raise ValueError(f'Duplicate run {key}')
            seen.add(key)
            rows.append(dict(dataset=ds,model=r['ablation'],seed=r['seed'],metric=metric,value=val,path=str(path)))
    return rows
def write(path,rows,fields):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def analyze(rows,seeds,reference,baseline_models,ablation_models):
    groups=defaultdict(dict)
    for r in rows: groups[(r['dataset'],r['model'],r['metric'])][r['seed']]=r['value']
    summaries=[]
    for (ds,m,metric),g in sorted(groups.items()):
        summaries.append(dict(dataset=ds,model=m,metric=metric,complete=set(g)==set(seeds),**summarize(list(g.values()))))
    comparisons=[]
    for family,models in [('baseline',baseline_models),('ablation',ablation_models)]:
        family_rows=[]
        for ds,(_,_,metric) in SPECS.items():
            for m in models:
                ref=groups.get((ds,reference,metric),{}); alt=groups.get((ds,m,metric),{})
                if set(ref)!=set(seeds) or set(alt)!=set(seeds): continue
                result=compare([ref[s] for s in seeds],[alt[s] for s in seeds],metric)
                family_rows.append(dict(family=family,dataset=ds,reference=reference,model=m,metric=metric,**result,p_holm=None))
        # Do not claim correction for an incomplete prespecified family.
        if len(family_rows)==len(SPECS)*len(models) and all(r['p_raw'] is not None for r in family_rows):
            for r,p in zip(family_rows,holm([r['p_raw'] for r in family_rows])): r['p_holm']=p
        comparisons+=family_rows
    return summaries,comparisons
def main():
    p=argparse.ArgumentParser(); p.add_argument('roots',type=Path,nargs='+'); p.add_argument('--out',type=Path,required=True); p.add_argument('--reference',default='full'); p.add_argument('--baselines',nargs='+',default=['fingerprint_rf','fingerprint_extra_trees']); p.add_argument('--ablations',nargs='*',default=['no_adaptive_fusion','no_cross_attention','smiles_only','graph_only']); p.add_argument('--seeds',nargs='+',type=int,default=SEEDS); a=p.parse_args()
    rows=collect(a.roots)
    if not rows: raise ValueError('No completed benchmark runs')
    if len(a.seeds)<5 or len(set(a.seeds))!=len(a.seeds): raise ValueError('Specify at least five unique prespecified seeds')
    a.out.mkdir(parents=True,exist_ok=True); summary,comparisons=analyze(rows,a.seeds,a.reference,a.baselines,a.ablations)
    write(a.out/'seed_wise_results.csv',rows,list(rows[0]))
    write(a.out/'statistical_summary.csv',summary,list(summary[0]))
    fields=['family','dataset','reference','model','metric','n','mean','sd','ci_low','ci_high','cohen_dz','p_raw','wilcoxon_p','p_holm']
    write(a.out/'significance.csv',comparisons,fields)
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric,name in [('rmse','regression'),('roc_auc','classification')]:
        datasets=[ds for ds,s in SPECS.items() if s[2]==metric]
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        for ds,ax in zip(datasets,axes):
            rr=[r for r in summary if r['dataset']==ds and r['metric']==metric and r['complete']]
            if rr:
                ax.bar(range(len(rr)),[r['mean'] for r in rr],yerr=[r['sd'] for r in rr],capsize=4)
                ax.set_xticks(range(len(rr)),[r['model'].replace('_',' ') for r in rr],rotation=30,ha='right')
            ax.set_title(ds.upper()); ax.set_ylabel(metric.upper())
        fig.savefig(a.out/f'{name}.pdf'); plt.close(fig)
    # LaTeX snippets retain only completed ten-seed groups, no invented cells.
    for family,models in [('baseline',[a.reference]+a.baselines),('ablation',[a.reference]+a.ablations)]:
        lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Model & ESOL & FreeSolv & BBBP & ClinTox \\',r'\midrule']
        for m in models:
            cells=[]
            for ds in SPECS:
                r=next((r for r in summary if r['dataset']==ds and r['model']==m and r['complete']),None)
                cells.append(f"${r['mean']:.4f} \\pm {r['sd']:.4f}$" if r else '--')
            lines.append(m.replace('_',r'\_')+' & '+' & '.join(cells)+r' \\')
        lines += [r'\bottomrule',r'\end{tabular}']
        (a.out/f'{family}_table.tex').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
