from pathlib import Path
import pandas as pd,numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]; S=P/'supplement'; A=S/'colab_analysis'

summary=pd.read_csv(A/'statistical_summary.csv'); old=pd.read_csv(S/'statistical_summary.csv'); runs=pd.read_csv(A/'seed_wise_results.csv'); sig=pd.read_csv(A/'significance.csv')
labels={'full':'AMFLM','fingerprint_rf':'Morgan+RF','fingerprint_extra_trees':'Morgan+ET','no_adaptive_fusion':'Equal fusion','no_cross_attention':'No attention','smiles_only':'SMILES-only','graph_only':'Graph-only'}
models=list(labels)
datasets={'esol':'ESOL','freesolv':'FreeSolv','bbbp':'BBBP','clintox':'ClinTox'}
def row(d,m): return (summary if d in ('esol','freesolv') else old).query('dataset==@d and model==@m').iloc[0]
def mean(r): return f'${r["mean"]:.4f}\\pm {r.sd:.4f}$'
def ci(r): return f'[{r.ci_low:.4f}, {r.ci_high:.4f}]'
def pval(x): return f'{x:.3g}'
# Independently recompute paired statistics; preserve planned family sizes, no invented observations.
for i,r in sig.iterrows():
    a=runs.query('dataset==@r.dataset and model==@r.reference').set_index('seed').value
    b=runs.query('dataset==@r.dataset and model==@r.model').set_index('seed').value
    d=(b-a).sort_index(); assert len(d)==10 and d.notna().all()
    assert np.isclose(d.mean(),r['mean']) and np.isclose(d.std(),r.sd)
    assert np.isclose(stats.ttest_1samp(d,0).pvalue,r.p_raw,rtol=1e-7,atol=1e-15)
    assert np.isclose(stats.wilcoxon(d).pvalue,r.wilcoxon_p)
for family,total in [('baseline',8),('ablation',16)]:
    ix=sig.index[sig.family==family]
    for col,out in [('p_raw','p_holm_conservative'),('wilcoxon_p','wilcoxon_holm_conservative')]:
        order=sig.loc[ix,col].sort_values().index
        sig.loc[order,out]=np.minimum(1,np.maximum.accumulate(sig.loc[order,col].values*(total-np.arange(len(order)))))
sig.to_csv(A/'paired_conservative_holm.csv',index=False)
# Plots: pointwise CI and means, distinct task scales.
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors=['#006a91','#618fa5','#618fa5','#a6a6a6','#a6a6a6','#db8750','#db8750']
def plot(ds, ms, file, ylabel):
    fig, axes=plt.subplots(1,len(ds),figsize=(7.3,3.3),layout='constrained')
    for j,(ax,d) in enumerate(zip(axes,ds)):
        rr=[row(d,m) for m in ms]; xs=np.arange(len(ms))
        vals=np.array([r['mean'] for r in rr]); low=np.array([r.ci_low for r in rr]); high=np.array([r.ci_high for r in rr])
        for x,v,l,h,m in zip(xs,vals,low,high,ms):
            ax.errorbar(x,v,yerr=[[v-l],[h-v]],fmt='o',color=colors[models.index(m)],capsize=4,markersize=6)
        ax.set_xticks(xs,[labels[m] for m in ms],rotation=25,ha='right')
        ax.set_title(f'({chr(65+j)}) {datasets[d]}',loc='left',fontweight='bold')
        ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
        rng=max(high)-min(low); ax.set_ylim(min(low)-.18*rng,max(high)+.18*rng)
    fig.savefig(P/'images'/file,bbox_inches='tight'); plt.close(fig)
plot(['esol','freesolv'],models[:3],'cpu_regression.pdf','RMSE (lower is better)')
plot(['bbbp','clintox'],models[1:3],'cpu_classification.pdf','ROC-AUC (higher is better)')
plot(['esol','freesolv'],[models[0],*models[3:]],'ablation_separate.pdf','RMSE (lower is better)')
