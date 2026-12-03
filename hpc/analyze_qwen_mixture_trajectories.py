"""Observed anchor/gradient/LR evidence; do not invent a validation trajectory."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]/'artifacts/qwen-kv-mixture-scale-20261124-v3'

def main():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(15.5,7.5),layout='constrained');summary={}
    for row,size in enumerate(['05','15']):
        summary[size]={}
        for seed,color in [(1729,'#2675a6'),(1730,'#d27926')]:
            case=f'qwen{size}-x3-{seed}';folder=ROOT/'trajectories'
            rows=[json.loads(x) for x in (folder/(case+'-metrics.jsonl')).read_text().splitlines()];initial=json.loads((folder/(case+'-initial.json')).read_text());assert [x['step'] for x in rows]==list(range(1,4097))
            anchor={0:initial['monitoring_training_anchor_ce'],**{x['step']:x['monitoring_training_anchor_ce'] for x in rows if 'monitoring_training_anchor_ce' in x}}
            steps=np.arange(1,4097);grad=np.asarray([x['gradient_global_preclip'] for x in rows]);assert np.isfinite(grad).all()
            axes[row,0].plot(list(anchor),[v-anchor[0] for v in anchor.values()],color=color,label=f'Seed {seed}')
            axes[row,1].plot(steps,grad,color=color,alpha=.07,lw=.5)
            smooth=np.array([np.median(grad[i:i+32]) for i in range(0,4096,32)])
            axes[row,1].plot(np.arange(16,4096,32),smooth,color=color,label=f'Seed {seed}')
            summary[size][str(seed)]={'anchor_ce':{str(k):v for k,v in anchor.items()},'last512_anchor_ce_change':anchor[4096]-anchor[3584],'median_gradient_last256':float(np.median(grad[-256:])),'clipped_steps':sum(x['clipped'] for x in rows),'last_used_lr':rows[-1]['used_lr'],'next_lr':rows[-1]['next_lr'],'last_optimizer_update_l2':rows[-1]['optimizer_update_l2']}
        axes[row,0].axhline(0,color='0.6',lw=.8);axes[row,0].set_title(f'Qwen {"0.5B" if size=="05" else "1.5B"}: training anchor');axes[row,0].set_ylabel('Anchor CE change from initialization');axes[row,0].legend()
        axes[row,1].set_title('Gradient norms before clipping');axes[row,1].set_ylabel('Global gradient norm');axes[row,1].set_yscale('log');axes[row,1].legend()
        for key,color in [('keys','#4c555c'),('values','#37906b')]:axes[row,2].semilogy(steps,[x['used_lr'][key] for x in rows],color=color,label=key.capitalize())
        axes[row,2].set_title('Used learning rate: identical across seeds');axes[row,2].set_ylabel('Learning rate');axes[row,2].legend()
        for ax in axes[row]:ax.set_xlabel('Optimizer update');ax.grid(alpha=.15)
    fig.suptitle('Selected 3× Qwen recipes: loss, gradients and schedule',fontweight='bold')
    fig.text(.5,-.025,'Anchor is fixed training-source text (1,023 targets, no eviction). No intermediate held-out streaming trajectory was recorded. Next LR after step 4,096 is zero.',ha='center',fontsize=9)
    for ext in ['png','svg','pdf']:fig.savefig(ROOT/('continuation-evidence.'+ext),dpi=170,bbox_inches='tight')
    plt.close(fig)
    (ROOT/'continuation-evidence.json').write_text(json.dumps({'observations':summary,'heldout_trajectory_available':False,'scope':'Training-only anchor and finite gradients do not establish useful continuation. No continuation job submitted.'},indent=2))

if __name__=='__main__':main()
