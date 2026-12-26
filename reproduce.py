"""Recalculate all numerical results in a separate directory and compare with the paper."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import datasets,real,stats,synthetic,robustness,figures,external


def run(args):
    base=Path(__file__).resolve().parent
    out=args.out.resolve()
    if out in (base,base/'results') or base/'results' in out.parents:
        raise ValueError('Choose another output directory.')
    out.mkdir(parents=True,exist_ok=True)
    cache=args.cache.resolve()
    datasets.prepare(cache,args.offline)
    assert (cache/'pages.csv').read_text()==(base/'results/pages.csv').read_text()
    for dev in [True,False]:
        real.run(cache,out,dev,args.jobs)
    stats.calculate(out)
    robustness.run(cache,out,args.jobs)
    external.run(cache,out,args.jobs,args.offline)
    src=base/'data/logs.npz'
    if args.regenerate:
        src=out/'logs.npz'
        synthetic.make_set(src)
        with np.load(src) as z,np.load(base/'data/logs.npz') as ref:
            for k in z.files:
                np.testing.assert_array_equal(z[k],ref[k])
        print('Generated synthetic images match every stored layer.')
    synthetic.run(src,out)
    for csv in sorted((base/'results').glob('*.csv')):
        if csv.name=='pages.csv':
            continue
        pd.testing.assert_frame_equal(pd.read_csv(out/csv.name),pd.read_csv(csv),rtol=1e-10,atol=1e-10)
        print('Verified',csv.name)
    figures.make(cache,out,src,out/'figures')
    print('Reproduction complete.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--out',type=Path,default=Path('recheck'))
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--regenerate',action='store_true')
    run(p.parse_args())
