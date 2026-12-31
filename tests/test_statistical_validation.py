import numpy as np
from amflm.statistical_validation import summarize, holm, compare, analyze

def test_summary():
    r=summarize([1.,2.,3.])
    assert r['mean']==2 and r['sd']==1 and r['ci_low']<2<r['ci_high']
    assert summarize([1.])['sd'] is None

def test_holm():
    assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])

def test_effect_direction():
    assert compare([.7,.8,.9],[1.,1.1,1.3],'rmse')['mean']>0
    assert compare([.7,.8,.9],[.5,.6,.65],'roc_auc')['mean']>0

def test_incomplete_family():
    rows=[dict(dataset='esol',model=m,seed=s,metric='rmse',value=v) for m,vals in [('full',[1,2,3]),('other',[2,4,5])] for s,v in zip([1,2,3],vals)]
    _,cmp=analyze(rows,[1,2,3],'full',['other'],[])
    assert len(cmp)==1 and cmp[0]['p_holm'] is None
