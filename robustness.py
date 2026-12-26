"""Secondary analysis: change the placement, illumination ratio and orientation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from methods import distance, moments, contrasts, apply_guard, score


def masks(u):
    m,s=moments(u)
    base=u<=m*(1+.2*(s/128-1))
    q=contrasts(u)[0]
    pair=apply_guard(base,q)
    r=u[12:-12,12:-12].astype(np.int16)
    adaptive=apply_guard(base, np.maximum(q-18,17*q-3*r), 0)
    return base,pair,adaptive


def calc(path):
    data=np.load(path)
    a,y=data['gray'],data['text']
    out=[(path.stem,0,1.,*[score(p,y)[4] for p in masks(a)])]
    for j,angle in enumerate((22.5,67.5,112.5,157.5)):
        t=np.deg2rad(angle)
        d=distance(a.shape,(np.sin(t),np.cos(t)),min(a.shape)/6)
        for ratio in (.35,.5,.65,.8):
            u=a.copy()
            u[d<0]=np.rint(u[d<0]*ratio).astype(np.uint8)
            out.append([path.stem,angle,ratio,*[score(p,y)[4] for p in masks(u)]])
    return out


def run(root,out,jobs):
    paths=sorted(root.glob('1[78]-??.npz'))
    assert len(paths)==30
    with ProcessPoolExecutor(jobs) as pool:
        rows=[v for result in pool.map(calc,paths) for v in result]
    secondary=pd.DataFrame(rows,columns=['page','angle','ratio','sauvola','pair','adaptive'])
    secondary.to_csv(out/'oblique.csv',index=False)
    ref=pd.read_csv(out/'test_pages.csv').query("width==-1")
    ref=ref.pivot(index='page',columns='method',values='f1')
    original=secondary[secondary.ratio==1].set_index('page')
    assert np.allclose(original.pair,ref.pair) and np.allclose(original.sauvola,ref.sauvola)
    pages=secondary[secondary.ratio<1].groupby(['ratio','page'])[['pair','sauvola','adaptive']].mean().reset_index()
    pages['Da']=pages.adaptive-pages.sauvola-pages.page.map(original.adaptive-original.sauvola)
    pages['D']=pages.pair-pages.sauvola-pages.page.map(ref.pair-ref.sauvola)
    pages.to_csv(out/'oblique_pages.csv',index=False)
    r=np.random.default_rng(2026).integers(0,len(paths),(10000,len(paths)))
    rows=[]
    for ratio,sub in pages.groupby('ratio'):
        v=sub.D.to_numpy()
        for kind,col in [('pair','D'),('adaptive','Da')]:
            v=sub[col].to_numpy()
            rows.append([kind,ratio,sub.sauvola.mean(),sub[kind].mean(),v.mean(),*np.quantile(v[r].mean(axis=1),[.025,.975]),(v>0).sum()])
    table=pd.DataFrame(rows,columns=['method','ratio','sauvola','guard','D','low','high','positive'])
    table.to_csv(out/'oblique_summary.csv',index=False)
    print(table.round(3))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('cache'))
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    run(args.cache,args.out,args.jobs)
