"""Plot independently verified validation curves, keeping seed/runtime panels separate."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]/'artifacts/swa-diffusion-warmstart-20261104-r1'


def main():
    status=json.loads((ROOT/'independent-verification.json').read_text())
    assert status['complete'] and status['verified_updates']==6144
    labels={'frozen_swa':'Frozen KV SWA','frozen_wide_swa':'Wide frozen KV SWA',
            'abrupt_k2':'Abrupt K2','gradual_k2':'Gradual K2'}
    colors={'frozen_swa':'#26714D','frozen_wide_swa':'#1C579A',
            'abrupt_k2':'#B65324','gradual_k2':'#8856A7'}
    fig,axes=plt.subplots(1,3,figsize=(12,4.0),sharex=True,sharey=True)
    for ax,seed in zip(axes,[1729,2718,3141]):
        rows=[r for r in status['results'] if r['case']['seed']==seed]
        for method in labels:
            row=next(r for r in rows if r['case']['method']==method)
            curve=row['validation_curve']
            ax.plot([p['step'] for p in curve],[p['validation']['ce'] for p in curve],
                    color=colors[method],label=labels[method],marker='o',markersize=3.5,linewidth=1.7)
        hardware='K80 / PyTorch 1.12' if seed==1729 else 'A100 MIG / PyTorch 2.6'
        ax.set_title(f'Seed {seed}\n{hardware}',fontsize=10)
        ax.axvline(128,color='#777777',linestyle='--',linewidth=1,alpha=.7)
        ax.set_xlabel('Completed optimizer updates')
        ax.set_xticks([0,128,256,384,512]);ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Validation cross-entropy (lower is better)')
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,ncol=4,loc='lower center',bbox_to_anchor=(.5,.01),frameon=False,fontsize=9)
    fig.suptitle('Frozen-KV diffusion: gradual activation reduces the initial disruption',fontsize=12,y=.99)
    fig.text(.5,.89,'Dashed line: gradual mixture reaches 1; all final diffusion evaluations use full K2.',
             ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.065,right=.99,top=.75,bottom=.22,wspace=.10)
    for suffix in ['png','pdf']:fig.savefig(ROOT/f'validation-curves.{suffix}',dpi=180,facecolor='white')
    plt.close(fig)
    print(ROOT/'validation-curves.png')


if __name__=='__main__':main()
