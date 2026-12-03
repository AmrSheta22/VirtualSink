"""Logged raw gradient L2/RMS, with explicit parameter-count and clipping checks."""
import csv,hashlib,io,json,tarfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'artifacts/pythia-weighted-prefix-20261118-v1'


def rolling_median(x,width=32):return np.median(np.lib.stride_tricks.sliding_window_view(x,width),axis=-1)


def main():
    blob=(ROOT/'evidence.tar.gz').read_bytes();assert hashlib.sha256(blob).hexdigest()==json.loads((ROOT/'evidence-export.json').read_text())['sha256']
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tar:files={f.name:tar.extractfile(f).read() for f in tar.getmembers() if f.isfile()}
    methods=['normal','four','one'];colors={'normal':'#5d6470','four':'#1674b8','one':'#d55e00'};labels={'normal':'Original standard · 4 slots','four':'Sequential first-four · 4 slots','one':'Attention-weighted mean · 1 slot'}
    runs={};summary={};rows_csv=[];steps=np.arange(1,1025);sx=steps[31:]
    for method in methods:
        count=1 if method=='one' else 4;ncomponent=24576*count
        for seed in [1729,1730]:
            data=(ROOT/f'normal-seed{seed}-metrics.jsonl').read_bytes() if method=='normal' else files[f'slots{count}/training/books-1024-{seed}/metrics.jsonl']
            rows=[json.loads(x) for x in data.decode().splitlines()];assert [r['step'] for r in rows]==list(range(1,1025))
            k=np.array([r['gradient_group_preclip']['keys'] for r in rows]);v=np.array([r['gradient_group_preclip']['values'] for r in rows]);g=np.array([r['gradient_global_preclip'] for r in rows]);clip=np.array([r['clipped'] for r in rows]);postk=np.array([r['gradient_group_postclip']['keys'] for r in rows]);postv=np.array([r['gradient_group_postclip']['values'] for r in rows])
            assert np.isfinite(k).all() and np.isfinite(v).all() and np.isfinite(g).all() and (g>=0).all()
            np.testing.assert_allclose(g,np.hypot(k,v),rtol=2e-6,atol=1e-10)
            assert np.array_equal(clip,g>1.) and not clip.any()
            np.testing.assert_array_equal(k,postk);np.testing.assert_array_equal(v,postv)
            lr={name:np.array([r['used_lr'][name] for r in rows]) for name in ['keys','values']}
            runs[method,seed]={'keys':k,'values':v,'combined':g,'key_rms':k/np.sqrt(ncomponent),'value_rms':v/np.sqrt(ncomponent),'lr':lr}
            summary[f'{method}-{seed}']={'metrics_sha256':hashlib.sha256(data).hexdigest(),'parameters_per_component':ncomponent,'total_parameters':2*ncomponent,'updates':1024,'clipped_updates':int(clip.sum()),'max_global_preclip':float(g.max()),'median_last256':{'key_l2':float(np.median(k[-256:])),'value_l2':float(np.median(v[-256:])),'combined_l2':float(np.median(g[-256:])),'key_rms':float(np.median(k[-256:])/np.sqrt(ncomponent)),'value_rms':float(np.median(v[-256:])/np.sqrt(ncomponent))}}
            for i,row in enumerate(rows):rows_csv.append({'method':method,'seed':seed,'step':i+1,'key_gradient_preclip_l2':k[i],'value_gradient_preclip_l2':v[i],'combined_gradient_preclip_l2':g[i],'key_gradient_rms_per_parameter':k[i]/np.sqrt(ncomponent),'value_gradient_rms_per_parameter':v[i]/np.sqrt(ncomponent),'clipped':bool(clip[i]),'actually_used_key_lr':lr['keys'][i],'actually_used_value_lr':lr['values'][i]})
    for run in runs.values():
        for name in ['keys','values']:np.testing.assert_array_equal(run['lr'][name],runs['normal',1729]['lr'][name])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(15,8.3),sharex=True,sharey='col')
    for row,seed in enumerate([1729,1730]):
        for col,(name,title) in enumerate([('keys','Key gradients'),('values','Value gradients'),('combined','Combined gradients')]):
            ax=axes[row,col]
            for method in methods:
                y=runs[method,seed][name]
                ax.plot(steps,y,color=colors[method],lw=.45,alpha=.15)
                ax.plot(sx,rolling_median(y),color=colors[method],lw=2)
            if name=='combined':ax.axhline(1.,color='#777777',ls=':',lw=1.3);ax.text(.02,.91,'Clipping threshold = 1.0',transform=ax.transAxes,fontsize=8.5)
            ax.set_title(f'{title} · seed {seed}')
            ax.set_yscale('log');ax.grid(alpha=.16);ax.set_xlim(0,1024)
            ticks={'keys':[.02,.05,.1,.2,.5],'values':[.02,.03,.05,.1,.2],'combined':[.03,.05,.1,.2,.5,1.]}[name]
            ax.yaxis.set_major_locator(FixedLocator(ticks));ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_ylabel('Pre-clipping L2 norm (log scale)')
            if row==1:ax.set_xlabel('Optimizer update')
    handles=[Line2D([0],[0],color=colors[m],lw=2,label=labels[m]) for m in methods]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.944),ncol=3,frameon=False,fontsize=10)
    fig.suptitle('Pythia-410M: key, value and combined gradient trajectories',fontsize=16,y=1.025)
    fig.text(.5,.96,'Raw per-update norms faint; trailing 32-update medians bold. Joint KV only; frozen backbone; matched 4.2M training tokens.',ha='center',fontsize=10)
    fig.text(.5,.027,'All 6,144 recorded updates: finite gradients, zero clipping. Standard and sequential-four traces largely overlap.',ha='center',fontsize=9)
    fig.text(.5,.009,'Raw L2 norms compare different parameter counts: 98,304 per K/V group for four slots, 24,576 for one slot. See the RMS-normalized companion plot.',ha='center',fontsize=8.6,color='#555555')
    fig.tight_layout(rect=(0,.05,1,.91),h_pad=2.4,w_pad=2)
    for ext in ['png','svg','pdf']:fig.savefig(ROOT/f'gradient-trajectories.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.6))
    for col,(name,title) in enumerate([('key_rms','Keys: gradient RMS per parameter'),('value_rms','Values: gradient RMS per parameter')]):
        ax=axes[col]
        for method in methods:
            vals=np.array([rolling_median(runs[method,seed][name]) for seed in [1729,1730]])
            ax.plot(sx,vals.mean(0),lw=2,color=colors[method],label=labels[method]);ax.fill_between(sx,vals.min(0),vals.max(0),color=colors[method],alpha=.13)
        ax.set(title=title,xlabel='Optimizer update',ylabel='L2 norm / √(parameter count)',yscale='log');ax.legend(fontsize=8)
    ax=axes[2]
    for name,color in [('keys','#1674b8'),('values','#d55e00')]:
        y=runs['normal',1729]['lr'][name];ax.plot(steps,np.where(y>0,y,np.nan),label=name.capitalize(),color=color,lw=2)
    ax.set(title='Actually used learning rates (all runs)',xlabel='Optimizer update',ylabel='Learning rate',yscale='log');ax.legend()
    for ax in axes:ax.grid(alpha=.17);ax.set_xlim(0,1024)
    fig.suptitle('Gradient normalization and learning-rate context',fontsize=15,y=.99)
    fig.text(.5,.035,'First two panels: mean of two seed curves, with min–max shading (not CI); trailing 32-update medians.',ha='center',fontsize=8.5)
    fig.text(.5,.005,'Larger gradients do not imply a better method or a need for higher LR. AdamW updates are adaptive and are not simply LR × gradient.',ha='center',fontsize=8.3,color='#555555')
    fig.tight_layout(rect=(0,.08,1,.94))
    for ext in ['png','svg','pdf']:fig.savefig(ROOT/f'gradient-rms-and-learning-rate.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    with (ROOT/'gradient-trajectories.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows_csv[0]));writer.writeheader();writer.writerows(rows_csv)
    result={'runs':summary,'gradient_semantics':'Accumulated gradients after two full-block CE microbatches, before clipping and AdamW step. L2 norms include all trainable raw KV parameters in each group.','smoothing':'Trailing32-update median; no dropping or rescaling of raw steps.','all6144updates_finite_no_clipping':True,'lr_schedule_verified_equal_all_methods_and_seeds':True,'interpretation':'One-slot gradients are larger in raw L2 and RMS, not a vanishing-gradient finding. Raw L2 depends on parameter count. Gradient magnitude alone does not measure optimizer update, learning quality or justify higher LR.'}
    (ROOT/'gradient-plot-data.json').write_text(json.dumps(result,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
