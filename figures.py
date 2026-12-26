"""Scientific illustrations. Input arrays and binary predictions are drawn without smoothing."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from methods import moments,contrasts,apply_guard,distance,shade,DIRECTIONS

for filename in (Path(__file__).parent/'fonts').glob('LiberationSerif-*.ttf'):
    fontManager.addfont(str(filename))
plt.rcParams.update({'font.family':'Liberation Serif','font.size':9,'axes.titlesize':9,
                     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.55,'xtick.major.width':.55,'ytick.major.width':.55,
                     'text.color':'#122536','axes.edgecolor':'#526271'})
teal='#00636b'
red='#a34024'


def decision(img):
    m,s=moments(img)
    base=img<=m*(1+.2*(s/128-1))
    return base,apply_guard(base,contrasts(img)[0])


def panels(img,obs,truth,area,target):
    base,pair=decision(obs)
    mark=np.full((*truth.shape,3),255,dtype='uint8')
    gone=base&~pair
    mark[gone&~truth]=[0,99,107]
    mark[gone&truth]=[198,66,31]
    items=[(img,'Исходный фрагмент'),(obs,'Наложенная тень'),(~truth,'Эталон'),(~base,'Метод Сауволы'),
           (~pair,'После проверки'),(mark,'Удалённые пиксели')]
    fig,axes=plt.subplots(3,2,figsize=(3.37,2.65))
    fig.subplots_adjust(0.002,.005,.998,.932,wspace=.05,hspace=.45)
    for ax,(a,lab) in zip(axes.flat,items):
        ax.imshow(a[area],cmap='gray',vmin=0,vmax=1 if a.dtype==bool else 255,interpolation='none',aspect='equal')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.35)
            spine.set_color('#84929b')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(lab,pad=2.6)
    fig.savefig(target,dpi=360)
    plt.close(fig)


def effects(root, target):
    data=pd.read_csv(root/'paired.csv').query('method=="pair"')
    summary=pd.read_csv(root/'effects.csv').query('method=="pair"').set_index('width')
    fig,ax=plt.subplots(figsize=(3.37,2.06))
    fig.subplots_adjust(left=.143,bottom=.25,right=.98,top=.84)
    ax.axvline(0,color='#475464',lw=.9,zorder=0)
    ax.set_xlim(-2.2,6.1)
    ax.set_ylim(-.57,2.44)
    ax.set_yticks([0,1,2],['48','12','0'])
    ax.set_xticks(range(-2,7,1))
    ax.tick_params(length=2,pad=2)
    ax.set_ylabel('Полутень, пикс.',labelpad=2)
    ax.set_xlabel('Снижение потери F-меры, п. п.',labelpad=2)
    ax.grid(axis='x',color='#dadfe2',lw=.35,zorder=-10)
    for k,w in enumerate((48,12,0)):
        series=data[data.width==w].sort_values('page')
        for offset,year,shape,c in [(.24,'17','o',teal),(.075,'18','^',red)]:
            sub=series[series.page.str.startswith(year)]
            jitter=np.linspace(-.06,.06,len(sub))[np.random.default_rng(88).permutation(len(sub))]
            ax.scatter(sub.D,k+offset+jitter,s=10,marker=shape,facecolors='none',edgecolors=c,
                       linewidths=.65,zorder=4)
        a=summary.loc[w]
        ax.plot([a.low,a.high],[k-.18]*2,lw=1.15,color='#141414',zorder=10,marker='|',ms=4)
        ax.scatter([a.D],[k-.18],s=13,marker='D',color='#141414',zorder=11)
    h=[Line2D([],[],lw=0,marker='o',mfc='none',mec=teal,ms=4.5),
       Line2D([],[],lw=0,marker='^',mfc='none',mec=red,ms=4.5),
       Line2D([],[],lw=1.1,color='#141414',marker='D',ms=3.3)]
    fig.legend(h,['2017','2018','Среднее и 95%-й интервал'],loc='upper center',ncol=3,
               bbox_to_anchor=(.51,1.025),frameon=False,fontsize=8.3,columnspacing=.75,handlelength=1.45,handletextpad=.38)
    fig.savefig(target)
    plt.close(fig)


def synthetic(data,target):
    with np.load(data) as f:
        im=f['levels'][2,1]
        err=f['noise'][2]
        orig=(im[0]+err).astype(np.uint8)
        obs=(im[1]+err).astype(np.uint8)
        mask=f['text'][2]
    base,pair=decision(obs)
    fig,axes=plt.subplots(2,2,figsize=(3.37,2.26))
    fig.subplots_adjust(.003,.001,.997,.92,wspace=.05,hspace=.29)
    for ax,a,title in zip(axes.flat,[orig,obs,~base,~pair],
                          ['До затемнения','После затемнения','Метод Сауволы','С проверкой пар']):
        ax.imshow(a[:,:],cmap='gray',vmin=0,vmax=1 if a.dtype==bool else 255,interpolation='none')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.35)
            spine.set_color('#84929b')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title,pad=2)
    fig.savefig(target)
    plt.close(fig)


def make(cache,root,data,out):
    out.mkdir(parents=True,exist_ok=True)
    for code,x,stem in [('17-14',176,'print'),('18-10',218,'faint')]:
        with np.load(cache/(code+'.npz')) as z:
            a,t=z['gray'],z['text']
        obs=shade(a,distance(a.shape,DIRECTIONS[0]),0)
        mid=a.shape[0]//2
        panels(a,obs,t,np.s_[mid-52:mid+52,x:x+260],out/(stem+'.pdf'))
    effects(root,out/'effects.pdf')
    synthetic(data,out/'synthetic.pdf')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--data',type=Path,default=Path('data/logs.npz'))
    p.add_argument('--out',type=Path,default=Path('figures'))
    a=p.parse_args()
    make(a.cache,a.results,a.data,a.out)
