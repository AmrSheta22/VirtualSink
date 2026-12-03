"""Plot verified weak-diffusion validation curves without selecting checkpoints."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]/'artifacts/swa-weak-diffusion-20261105-r1'

def main():
    status=json.loads((ROOT/'independent-verification.json').read_text())
    assert status['complete'] and status['verified_updates']==6144
    labels={'frozen_swa':'Ordinary frozen KV', 'frozen_wide_swa':'Wide frozen KV',
            'weak_all':'10% two-hop: all layers','weak_every4':'10% two-hop: every fourth layer'}
    colors={'frozen_swa':'#26714D','frozen_wide_swa':'#1C579A',
            'weak_all':'#B65324','weak_every4':'#8856A7'}
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),sharex=True,sharey=True)
    for ax,seed in zip(axes,[1729,2718,3141]):
        for method,label in labels.items():
            row=next(r for r in status['results'] if r['case']['seed']==seed and r['case']['method']==method)
            curve=row['validation_curve']
            ax.plot([p['step'] for p in curve],[p['validation']['ce'] for p in curve],
                    color=colors[method],label=label,marker='o',markersize=3.5,linewidth=1.7)
        ax.set_title(f'Seed {seed} | K80 / FP32',fontsize=10)
        ax.set_xlabel('Completed optimizer updates')
        ax.set_xticks([0,128,256,384,512]);ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Validation cross-entropy (lower is better)')
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,ncol=2,loc='lower center',bbox_to_anchor=(.5,.01),frameon=False,fontsize=9)
    fig.suptitle('Weak frozen-KV diffusion: fixed 10% two-hop contribution',fontsize=12,y=.99)
    fig.text(.5,.91,'All arms share frozen KV, virtual coordinates and paired training orders; final test uses update 512.',ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.065,right=.99,top=.80,bottom=.24,wspace=.10)
    for suffix in ['png','pdf']:fig.savefig(ROOT/f'validation-curves.{suffix}',dpi=180,facecolor='white')
    plt.close(fig)
    print(ROOT/'validation-curves.png')

if __name__=='__main__':main()
