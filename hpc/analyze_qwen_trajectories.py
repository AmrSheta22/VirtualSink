"""Observed optimization trajectories; no extrapolated validation curve."""
import hashlib,io,json,tarfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]/'artifacts/kv-transfer-20261109-mohesr-confirmation-r2'


def main():
    blob=(ROOT/'training-trajectories.tar.gz').read_bytes()
    assert hashlib.sha256(blob).hexdigest()==json.loads((ROOT/'trajectory-export.json').read_text())['sha256']
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:
        files={m.name:t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    with tarfile.open(ROOT/'final-evidence.tar.gz') as t:
        selection=json.load(t.extractfile('selection.json'))
    summary={};raw={};steps=np.arange(1,1025)
    colors={'values-v1e-4':'#9c7bb9','values-v1e-3':'#7b3294','joint-v1e-4':'#80b1d3','joint-v1e-3':'#0072b2'}
    labels={'values-v1e-4':'Values, V LR1e-4','values-v1e-3':'Values, V LR1e-3','joint-v1e-4':'Joint, V LR1e-4','joint-v1e-3':'Joint, V LR1e-3'}
    for arm in ['values','joint']:
        for rate in ['1e-4','1e-3']:
            key=f'{arm}-v{rate}';runs=[]
            for seed in [1729,1730,1731]:
                prefix=key+'-'+str(seed)
                rows=[json.loads(x) for x in files[prefix+'/metrics.jsonl'].decode().splitlines()]
                initial=json.loads(files[prefix+'/initial.json']);identity=json.loads(files[prefix+'/identity.json']);s=json.loads(files[prefix+'/summary.json'])
                assert [x['step'] for x in rows]==list(range(1,1025))
                assert identity==s['identity'] and s['steps']==1024 and s['input_tokens']==4194304
                order=np.load(io.BytesIO(files[prefix+'/block-order.npy']))
                assert np.array_equal(order,np.random.RandomState(seed).permutation(np.arange(1,2049)))
                assert len(set(order))==2048 and 0 not in order
                anchor=[initial['monitoring_training_anchor_ce']]+[x['monitoring_training_anchor_ce'] for x in rows if 'monitoring_training_anchor_ce' in x]
                assert len(anchor)==17 and np.isfinite(anchor).all()
                ce=np.array([x['lm_ce'] for x in rows]);grad=np.array([x['gradient_global_preclip'] for x in rows]);used=np.array([x['used_lr']['values'] for x in rows])
                assert np.isfinite(ce).all() and np.isfinite(grad).all()
                runs.append({'seed':seed,'rows':rows,'anchor':np.array(anchor),'ce':ce,'grad':grad,'lr':used})
            raw[key]=runs
            a=np.array([x['anchor'] for x in runs]);mean=a.mean(0)
            final_delta={}
            for component in ['keys','values']:
                vals=[np.array(v).ravel() for x in runs for n,v in x['rows'][-1]['relative_parameter_change_by_layer_head'].items() if n.endswith('.virtual_'+component)]
                if vals:
                    z=np.concatenate(vals);final_delta[component]={'median_head_relative_change':float(np.median(z)),'min':float(z.min()),'max':float(z.max())}
            summary[key]={'initial_anchor_ce':float(mean[0]),'anchor_ce_by_step':{str(i*64):float(v) for i,v in enumerate(mean)},
                          'anchor_ce_drop_512_to_768':float(mean[8]-mean[12]),'anchor_ce_drop_768_to_1024':float(mean[12]-mean[16]),
                          'clipped_steps_per_seed':[sum(x['clipped'] for x in z['rows']) for z in runs],
                          'median_gradient_last256_per_seed':[float(np.median(z['grad'][-256:])) for z in runs],
                          'mean_training_ce_last256':float(np.mean([z['ce'][-256:].mean() for z in runs])),
                          'last_used_value_lr':float(runs[0]['lr'][-1]),'last_next_value_lr':runs[0]['rows'][-1]['next_lr']['values'],
                          'relative_parameter_change':final_delta,
                          'unique_input_tokens_per_seed':4194304}
    # Training anchor is not a development estimate; explicitly label every panel.
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(13.5,9))
    for key,runs in raw.items():
        color=colors[key];linestyle='--' if '1e-4' in key else '-';a=np.array([z['anchor'] for z in runs]);x=np.arange(0,1025,64)
        axs[0,0].plot(x,a.mean(0),label=labels[key],color=color,ls=linestyle,lw=2)
        axs[0,0].fill_between(x,a.min(0),a.max(0),color=color,alpha=.12)
        axs[0,1].plot(steps,runs[0]['lr'],label=labels[key],color=color,ls=linestyle,lw=2)
        binx=np.arange(16,1025,32)
        grad=np.array([np.median(z['grad'].reshape(32,32),axis=1) for z in runs])
        axs[1,0].plot(binx,grad.mean(0),label=labels[key],color=color,ls=linestyle,lw=1.8)
    axs[0,0].set(title='Fixed training-anchor loss (NOT held-out validation)',xlabel='Optimizer update',ylabel='Mean next-token CE (nats)')
    axs[0,0].legend(fontsize=9);axs[0,0].text(.02,.03,'1,024-token anchor; no eviction. Shading: three-seed range.',transform=axs[0,0].transAxes,fontsize=8)
    axs[0,1].set(title='Actually used value learning rate',xlabel='Optimizer update',ylabel='Value LR',yscale='log',ylim=(1e-10,2e-3))
    axs[0,1].text(.03,.08,'Cosine schedule ends at zero after update1,024.\nJoint key peak LR remains1e-4.',transform=axs[0,1].transAxes,fontsize=9)
    axs[1,0].set(title='Gradient norm: finite, active, never clipped',xlabel='Optimizer update',ylabel='Global pre-clip norm (32-update medians)')
    axs[1,0].axhline(1,color='#777777',ls=':',label='Clipping threshold1.0');axs[1,0].set_yscale('log')
    rates=np.array([1e-4,1e-3])
    for arm,color in [('values','#7b3294'),('joint','#0072b2')]:
        scores=selection['development_scores'][arm];ce=[scores[str(v)] for v in rates]
        axs[1,1].plot(rates,ce,'o-',color=color,label=arm.capitalize(),lw=2)
        for x,y in zip(rates,ce):axs[1,1].annotate(f'{y:.6f}',(x,y),xytext=(5,7),textcoords='offset points',fontsize=9)
    axs[1,1].set(title='Held-out development: FINAL checkpoint only',xlabel='Peak value LR',ylabel='Post-eviction CE (four books, three seeds)',xscale='log')
    axs[1,1].set_xlim(7e-5,1.8e-3);axs[1,1].set_xticks(rates,labels=['1e-4','1e-3']);axs[1,1].legend()
    axs[1,1].set_ylim(2.9490,2.9573)
    axs[1,1].text(.02,.04,'No intermediate held-out checkpoints were evaluated.\nStreamingLLM was not scored on these development books.',transform=axs[1,1].transAxes,fontsize=8)
    for ax in axs.ravel():ax.grid(alpha=.18)
    fig.suptitle('Qwen2.5-0.5B Base: does the observed trajectory justify more data?\nFull-valued KV only; frozen backbone;4.2M unique input tokens per run',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(ROOT/'qwen-optimization-and-development.png',dpi=170);fig.savefig(ROOT/'qwen-optimization-and-development.svg');plt.close(fig)
    result={'all12logs_have_exact1024_unique_steps':True,'shared_seed_matched_unique_data_order_verified':True,
            'monitoring_semantics':'Fixed excluded training anchor data[:1024], same source as prefix; no eviction; NOT held-out development.',
            'heldout_trajectory_available':False,'development':'Only final1024 checkpoint, four books, three seeds, two value rates.',
            'runs':summary,'interpretation':'Improvement plus finite gradients supports active optimization, not proof of data scarcity. Cosine-to-zero confounds late flattening. No measured held-out learning curve or budget comparison establishes that extra Qwen data beats StreamingLLM.'}
    (ROOT/'trajectory-analysis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
