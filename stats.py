"""Page-level comparisons. Numerators and denominators for bands are pooled within a page."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def page_values(path):
    raw=pd.read_csv(path)
    group=['page','width','method']
    assert raw.groupby(group).size().eq(4).all()
    assert not raw.duplicated(group+['axis']).any()
    m=raw.groupby(group)[['f1','recall','fpr']].mean()
    b=raw.groupby(group)[['band_tp','band_fp','band_fn','band_background']].sum()
    assert ((b.band_tp+b.band_fn)>0).all() and (b.band_background>0).all()
    m['band_F']=200*b.band_tp/(2*b.band_tp+b.band_fp+b.band_fn)
    m['band_R']=100*b.band_tp/(b.band_tp+b.band_fn)
    m['band_FP']=100*b.band_fp/b.band_background
    return m.reset_index()


def calculate(out):
    for name in ('development','test'):
        pages=page_values(out/(name+'.csv'))
        pages.to_csv(out/(name+'_pages.csv'),index=False)
        means=pages.groupby(['method','width']).mean(numeric_only=True)
        means.to_csv(out/(name+'_means.csv'))
        if name=='development':
            a=means.f1.unstack()
            a['average']=a.mean(axis=1)
            a.to_csv(out/'tuning.csv')
            assert a.filter(regex='^base',axis=0).average.idxmax()=='base2'
            assert a.average.idxmax()=='single18'
            assert means.band_F.unstack().filter(regex='^base',axis=0)[0].idxmax()=='base6'
    f=pages.pivot(index='page',columns=['method','width'],values='f1')
    rng=np.random.default_rng(2026)
    indices=rng.integers(0,len(f),(10000,len(f)))
    all_d=[]
    rows=[]
    for baseline,changed in [('sauvola','pair'),('bradley','bradley_pair'),
                ('sauvola','unpaired'),('sauvola','twopair'),('sauvola','margin12'),('sauvola','margin24')]:
        gain=f[changed]-f[baseline]
        delta=gain.subtract(gain[-1],axis=0)
        for width in (0,12,48):
            x=delta[width].to_numpy()
            low,high=np.quantile(x[indices].mean(axis=1),[.025,.975])
            loo=(x.sum()-x)/(len(x)-1)
            rows.append([baseline,changed,width,gain[-1].mean(),gain[width].mean(),
                         x.mean(),np.median(x),low,high,(x>0).sum(),x[:20].mean(),x[20:].mean(),
                         loo.min(),loo.max()])
            for page in f.index:
                all_d.append([baseline,changed,width,page,gain.loc[page,-1],gain.loc[page,width],delta.loc[page,width]])
    pd.DataFrame(rows,columns=['baseline','method','width','gain_orig','gain','D','median','low','high','positive','2017','2018','loo_min','loo_max']).to_csv(out/'effects.csv',index=False)
    pd.DataFrame(all_d,columns=['baseline','method','width','page','gain_orig','gain','D']).to_csv(out/'paired.csv',index=False)
    z=pd.read_csv(out/'test.csv')
    wide=z.pivot(index=['page','width','axis'],columns='method',values=['tp','fp','f1'])
    x=wide.tp.sauvola-wide.tp.pair
    m=x+wide.fp.sauvola-wide.fp.pair
    assert (x>=0).all() and (m>=x).all()
    improved=wide.f1.pair>wide.f1.sauvola
    assert ((200*x<m*wide.f1.sauvola)==improved).all()
    z=pd.DataFrame(dict(deleted_ink=x,deleted_total=m,ink_pct=100*x/m,threshold=wide.f1.sauvola/2,improved=improved))
    z.to_csv(out/'deletions.csv')
    print('Paired checks completed for',len(f),'documents.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results'))
    calculate(parser.parse_args().out)
