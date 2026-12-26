"""Independent series. Same central transitions and shifted oblique steps, no refitting."""
import argparse
import hashlib
import io
from pathlib import Path
import urllib.request
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from PIL import Image
from methods import shade,distance,DIRECTIONS,WIDTHS,score
from robustness import calc,masks


ROOT="https://users.iit.demokritos.gr/~bgat/DIBCO2009/benchmark/"
SHA={
    'DIBC02009_Test_images-handwritten.rar':'d522e6e658e1aedb57c5cfdc1e4717a0e678568a73383f69321580245b5af39e',
    'DIBCO2009-GT-Test-images_handwritten.rar':'afd07a6a6f2a89cbf114124054a48093e90576e81b27a05d64dc4093823d5468',
    'DIBCO2009-GT-Test-images_printed.rar':'bb598f4e380f6ac94dc51812c27a961fdb2738f3f541f7a203b4721e1bcad2da',
    'DIBCO2009_Test_images-printed.rar':'10c78a4beb71abe70ed7151d2e448fde01ed07bf0b17c17253c6256960c7ad53',
}


def raw(root,offline):
    import libarchive
    root.mkdir(parents=True,exist_ok=True)
    scans={}
    for name,expected in SHA.items():
        path=root/name
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            with urllib.request.urlopen(ROOT+name,timeout=90) as req:
                data=req.read()
            assert hashlib.sha256(data).hexdigest()==expected
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Checksum mismatch: '+name)
        with libarchive.file_reader(str(path)) as f:
            for member in f:
                if member.isfile and member.path.lower().endswith(('.bmp','.tiff')):
                    data=b''.join(member.get_blocks())
                    scans[Path(member.path).name]=np.array(Image.open(io.BytesIO(data)).convert('L'))
    paths=[]
    for letter in 'HP':
        for n in range(1,6):
            key=f'{letter}{n:02d}'
            a,y=scans[key+'.bmp'],scans[key+'.tiff']
            assert a.shape==y.shape and np.all((y==0)|(y==255)) and 0<(y==0).mean()<.5
            path=root/('09-'+key+'.npz')
            np.savez(path,gray=a,text=y==0)
            paths.append(path)
    return paths


def evaluate(path):
    vals=[]
    for tag,angle,ratio,*scores in calc(path):
        vals.append([tag,'original' if ratio==1 else 'oblique',angle,ratio,-1 if ratio==1 else 0,*scores])
    with np.load(path) as data:
        a,y=data['gray'],data['text']
    for i,d in enumerate(DIRECTIONS):
        dist=distance(a.shape,d)
        for w in WIDTHS:
            u=shade(a,dist,w)
            vals.append([path.stem,'central',(90,45,0,-45)[i],.5,w,*[score(mask,y)[4] for mask in masks(u)]])
    return vals


def run(cache,out,jobs=2,offline=False):
    paths=raw(cache,offline)
    with ProcessPoolExecutor(jobs) as pool:
        rows=[r for sub in pool.map(evaluate,paths) for r in sub]
    measurements=pd.DataFrame(rows,columns=['page','series','angle','ratio','width','sauvola','pair','adaptive'])
    assert len(measurements)==290
    measurements.to_csv(out/'external.csv',index=False)
    orig=measurements.query('series=="original"').set_index('page')
    pages=measurements.query('series!="original"').groupby(['series','ratio','width','page'])[['sauvola','pair','adaptive']].mean().reset_index()
    pages['D']=pages.pair-pages.sauvola-pages.page.map(orig.pair-orig.sauvola)
    pages['Da']=pages.adaptive-pages.sauvola-pages.page.map(orig.adaptive-orig.sauvola)
    pages['gain']=pages.adaptive-pages.pair
    pages.to_csv(out/'external_pages.csv',index=False)
    indices=np.random.default_rng(2026).integers(0,10,(10000,10))
    sums=[]
    for (series,ratio,width),g in pages.groupby(['series','ratio','width']):
        row=dict(series=series,ratio=ratio,width=width)
        for label in ['sauvola','pair','adaptive','D','Da','gain']:
            vals=g[label].to_numpy()
            row[label]=vals.mean()
            if label in ('D','Da','gain'):
                row[label+'_n']=(vals>0).sum()
                row[label+'_lo'],row[label+'_hi']=np.quantile(vals[indices].mean(axis=1),[.025,.975])
        sums.append(row)
    summary=pd.DataFrame(sums)
    summary.to_csv(out/'external_summary.csv',index=False)
    print(summary.round(3).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--offline',action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.cache,args.out,args.jobs,args.offline)
