"""Paired comparison on DIBCO. Keep every page, including failures."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import argparse
import numpy as np
from methods import DIRECTIONS, WIDTHS, distance, shade, band, moments, contrasts, apply_guard, otsu, score


def predictions(img, dev):
    mean,sd=moments(img)
    a,b,unpaired=contrasts(img,unpaired=True)
    br=img<=mean*.85
    sv=img<=mean*(1+.2*(sd/128-1))
    if dev:
        for k in range(1,7):
            mask = img<=mean*(1+k/10*(sd/128-1))
            yield "base"+str(k),mask
        for delta in (0,6,12,18,24):
            yield "two"+str(delta),apply_guard(sv,b,delta)
            yield "single"+str(delta),apply_guard(sv,a,delta)
        return
    yield "otsu",otsu(img)
    yield "bradley",br
    yield "bradley_pair",apply_guard(br,a)
    yield "sauvola",sv
    yield "strict",img<=mean*(1+.6*(sd/128-1))
    yield "unpaired",apply_guard(sv,unpaired)
    yield "pair",apply_guard(sv,a)
    yield "twopair",apply_guard(sv,b)
    yield "margin12",apply_guard(sv,a,12)
    yield "margin24",apply_guard(sv,a,24)


def evaluate(args):
    path,dev=args
    with np.load(path) as arrays:
        a,y=arrays['gray'],arrays['text']
    rows=[]
    dist=[distance(a.shape,d) for d in DIRECTIONS]
    masks=[band(d) for d in dist]
    def record(img,w,directions):
        for method,pred in predictions(img,dev):
            stats=score(pred,y)
            for j in directions:
                b=masks[j]
                rows.append([path.stem,w,j,method,*stats,*score(pred[b],y[b])])
    record(a,-1,range(4))
    for w in WIDTHS:
        for j,d in enumerate(dist):
            record(shade(a,d,w),w,[j])
    return rows


def run(cache,out,dev,jobs=3):
    files=sorted(cache.glob('??-??.npz'))
    files=[p for p in files if p.name.startswith('16-')==dev]
    assert len(files)==(10 if dev else 30)
    out.mkdir(parents=True,exist_ok=True)
    target=out/('development.csv' if dev else 'test.csv')
    fields=['tp','fp','fn','background','f1','recall','fpr']
    with target.open('w',newline='',encoding='utf-8') as f, ProcessPoolExecutor(jobs) as pool:
        w=csv.writer(f)
        w.writerow(['page','width','axis','method',*fields,*['band_'+v for v in fields]])
        for i,rows in enumerate(pool.map(evaluate,[(p,dev) for p in files]),1):
            w.writerows(rows)
            print(i,files[i-1].stem,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('cache'))
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--dev',action='store_true')
    parser.add_argument('--jobs',type=int,default=3)
    a=parser.parse_args()
    run(a.cache,a.out,a.dev,a.jobs)
