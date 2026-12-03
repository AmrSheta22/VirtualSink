"""Export publication-readable plots from the verified final slot statistics."""
import hashlib,json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'artifacts/pythia-kv-slots-20261112-v3'
OUT=ROOT/'graphs';OUT.mkdir(exist_ok=True)
X=json.loads((ROOT/'statistics.json').read_text())
AUDIT=json.loads((ROOT/'allocation/confirmation-recovery-20261113-v2/FINAL-VERIFIED.json').read_text())
assert hashlib.sha256((ROOT/'statistics.json').read_bytes()).hexdigest()==AUDIT['statistics_sha256']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':15,
 'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#bcc5cf','text.color':'#172b43','axes.labelcolor':'#172b43',
 'xtick.color':'#42566d','ytick.color':'#42566d','savefig.facecolor':'white'})
SLOTS=[1,4,8];DOMAINS=['books','general','science']
TITLES={'books':'Books','general':'General web','science':'Science'}
COLORS={1:'#087f8c',4:'#4c62b8',8:'#cc6241'}


def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(OUT/(name+'.'+ext),dpi=190,bbox_inches='tight')
    plt.close(fig)


fig,axes=plt.subplots(1,3,figsize=(14.4,5.6))
fig.subplots_adjust(left=.065,right=.98,top=.72,bottom=.22,wspace=.28)
fig.text(.065,.94,'More slots did not improve streaming perplexity',fontsize=22,weight='bold')
fig.text(.065,.875,'Pythia-410M · 8.39M mixture tokens per run · two paired seeds · 12 confirmation documents per domain',fontsize=11.2,color='#52677e')
for ax,domain in zip(axes,DOMAINS):
    v=X['regions'][domain]
    natural=math.exp(np.mean(v['natural']['all']))
    trained=[math.exp(np.mean([v[f's{s}-{seed}']['all'] for seed in [1729,1730]])) for s in SLOTS]
    frozen=[math.exp(np.mean(v[f'frozen{s}']['all'])) for s in SLOTS]
    ax.plot(range(3),trained,color='#087f8c',lw=2.4,marker='o',ms=7,zorder=4)
    ax.plot(range(3),frozen,color='#bd7d29',lw=1.9,marker='s',ms=6,ls='--',zorder=3)
    ax.axhline(natural,color='#68798a',lw=1.5,ls=(0,(3,3)),zorder=2)
    span=max(frozen+trained+[natural])-min(frozen+trained+[natural]);pad=max(span*.16,.018)
    ax.set_ylim(min(frozen+trained+[natural])-pad*1.6,max(frozen+trained+[natural])+pad*1.8)
    for i,(t,f) in enumerate(zip(trained,frozen)):
        ax.annotate(f'{t:.4f}',(i,t),xytext=(0,-18),textcoords='offset points',ha='center',fontsize=10,color='#076c78',weight='bold')
        frozen_offset=-24 if domain=='general' and i==0 else 11
        ax.annotate(f'{f:.4f}',(i,f),xytext=(0,frozen_offset),textcoords='offset points',ha='center',fontsize=10,color='#96601d')
    ax.set_title(TITLES[domain],loc='left',weight='bold',pad=14)
    ax.set_xticks(range(3),['1','4','8']);ax.set_xlabel('Virtual slots');ax.set_xlim(-.32,2.32)
    ax.yaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.2f}'))
    ax.grid(axis='y',color='#e7edf3',lw=.8);ax.set_axisbelow(True)
    ax.text(.02,.96,f'StreamingLLM: {natural:.4f}',transform=ax.transAxes,va='top',fontsize=9.8,color='#52677e')
axes[0].set_ylabel('Perplexity ↓')
legend=[Line2D([0],[0],color='#087f8c',marker='o',lw=2,label='Trained KV (mean CE across seeds, then exp)'),
        Line2D([0],[0],color='#bd7d29',marker='s',ls='--',lw=2,label='Slot-matched frozen initializer'),
        Line2D([0],[0],color='#68798a',ls='--',label='StreamingLLM, first four tokens')]
fig.legend(handles=legend,loc='lower left',bbox_to_anchor=(.055,.055),ncol=2,frameon=False,fontsize=10)
fig.text(.065,.025,'Axes are zoomed and differ by domain. Total saved cache = 1,024; more slots retain fewer recent tokens. Anchor length also changes.',fontsize=9.4,color='#65758a')
save(fig,'perplexity-by-slots')

fig,(left,right)=plt.subplots(1,2,figsize=(14.4,7.2),gridspec_kw={'width_ratios':[1.35,1]})
fig.subplots_adjust(left=.13,right=.96,top=.77,bottom=.18,wspace=.46)
fig.text(.065,.94,'The slot differences are small; transfer uncertainty matters',fontsize=21,weight='bold')
fig.text(.065,.88,'Paired changes in perplexity · 97.5% bootstrap intervals · negative is better for the trained method',fontsize=11.5,color='#52677e')
for ax in [left,right]:
    ax.axvline(0,color='#53687e',lw=1.2);ax.grid(axis='x',color='#e7edf3');ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value:+.1f}%'))
    ax.set_xlabel('Perplexity change (%)')
left.set_title('Against StreamingLLM',loc='left',weight='bold',pad=17)
yticks=[];labels=[]
for j,domain in enumerate(DOMAINS):
    center=8-j*3.5;yticks.append(center);labels.append(TITLES[domain])
    for s,offset in zip(SLOTS,[.7,0,-.7]):
        row=X['contrasts'][f's{s}_vs_natural'][domain];mean=row['ppl_percent'];lo,hi=row['ci97_5_percent'];y=center+offset
        left.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt='o',ms=7,color=COLORS[s],lw=2,capsize=4,zorder=4)
        left.text(1.68,y,f'{mean:+.3f}%',ha='right',va='center',fontsize=10,color=COLORS[s])
left.set_yticks(yticks,labels);left.tick_params(axis='y',length=0,pad=13)
left.set_xlim(-1.12,1.75);left.set_ylim(-.2,10);left.spines['left'].set_visible(False)
left.set_xticks([-1,-.5,0,.5,1,1.5])
fig.legend(handles=[Line2D([0],[0],color=COLORS[s],marker='o',lw=1.8,label=f'{s} slot'+('s' if s>1 else '')) for s in SLOTS],loc='lower left',bbox_to_anchor=(.12,.08),ncol=3,frameon=False,fontsize=10)
right.set_title('Against the four-slot trained control',loc='left',weight='bold',pad=17)
right.text(0,1.015,'Equal-weight general web + science',transform=right.transAxes,color='#52677e',fontsize=10)
for s,y in [(1,1),(8,0)]:
    row=X['contrasts'][f's{s}_vs_s4']['balanced_transfer'];mean=row['ppl_percent'];lo,hi=row['ci97_5_percent']
    right.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt='o',color=COLORS[s],ms=9,lw=2.5,capsize=5)
    right.annotate(f'{mean:+.3f}%\n[{lo:+.3f}%, {hi:+.3f}%]',(mean,y),xytext=(0,-39),textcoords='offset points',ha='center',fontsize=10.5,color=COLORS[s])
right.axvline(-.5,color='#9bb8ae',lw=1,ls=':')
right.text(-.5,1.58,'0.5% useful-gain threshold',rotation=90,va='top',ha='right',fontsize=8.5,color='#718f84')
right.set_xlim(-.66,.65);right.set_ylim(-.65,1.75);right.set_yticks([1,0],['1 vs 4','8 vs 4']);right.tick_params(axis='y',length=0,pad=10)
right.spines['left'].set_visible(False)
fig.text(.065,.055,'Resampling uses paired seeds and whole documents (20,000 draws). Two seeds and reused confirmation documents limit generalization.',fontsize=9.5,color='#65758a')
fig.text(.065,.025,'All cached-oracle checks passed; four-slot seed 1729 retains a nonblocking mixed-decoder diagnostic flag. All 360 confirmation cells verified.',fontsize=9.5,color='#65758a')
save(fig,'paired-comparisons')
print(OUT)
