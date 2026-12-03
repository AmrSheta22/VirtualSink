"""Reproducible matched-seed training and true packed-validation trajectories."""
import csv,hashlib,io,json,tarfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'artifacts/pythia-weighted-prefix-20261118-v1'


def smooth(v,window=32):
    return np.convolve(v,np.ones(window)/window,mode='valid')


def main():
    blob=(ROOT/'evidence.tar.gz').read_bytes();assert hashlib.sha256(blob).hexdigest()==json.loads((ROOT/'evidence-export.json').read_text())['sha256']
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:files={m.name:t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    with tarfile.open(ROOT/'normal-init-evidence.tar.gz') as t:old={m.name:t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    methods=['normal','four','one'];labels={'normal':'Original standard · 4 slots','four':'Sequential first-four · 4 slots','one':'Attention-weighted mean · 1 slot'};colors={'normal':'#5d6470','four':'#1674b8','one':'#d55e00'};styles={1729:'-',1730:'--'};records={};summary={};csvrows=[]
    for seed in [1729,1730]:
        for method in methods:
            if method=='normal':
                data=(ROOT/f'normal-seed{seed}-metrics.jsonl').read_bytes();initial=json.loads((ROOT/f'normal-seed{seed}-initial.json').read_text());final_summary=json.loads(old[f'training/{seed}/summary.json'])
            else:
                count=4 if method=='four' else 1;base=f'slots{count}/training/books-1024-{seed}';data=files[base+'/metrics.jsonl'];initial=json.loads(files[base+'/initial.json']);final_summary=json.loads(files[base+'/summary.json'])
            rows=[json.loads(line) for line in data.decode().splitlines()];assert [x['step'] for x in rows]==list(range(1,1025));assert final_summary['identity']['case']['seed']==seed
            ce=np.array([x['lm_ce'] for x in rows]);assert np.isfinite(ce).all()
            vrows=[x for x in rows if 'validation_tail_ce' in x];vs=np.array([0]+[x['step'] for x in vrows]);vc=np.array([initial['validation_tail_ce']]+[x['validation_tail_ce'] for x in vrows]);assert np.array_equal(vs,np.arange(0,1025,64)) and np.isfinite(vc).all()
            assert abs(vc[-1]-final_summary['final_validation_tail_ce'])<1e-12
            records[method,seed]={'ce':ce,'vs':vs,'vc':vc};summary[f'{method}-{seed}']={'metrics_sha256':hashlib.sha256(data).hexdigest(),'mean_train_ce_first128':float(ce[:128].mean()),'mean_train_ce_last256':float(ce[-256:].mean()),'initial_validation_tail_ce':float(vc[0]),'final_validation_tail_ce':float(vc[-1])}
            roll=smooth(ce)
            for i,row in enumerate(rows):csvrows.append({'method':method,'seed':seed,'update':i+1,'input_tokens':(i+1)*4096,'training_ce':float(ce[i]),'training_ce_trailing32':float(roll[i-31]) if i>=31 else '', 'packed_validation_tail_ce':row.get('validation_tail_ce','')})
    # Historical and new runs use the same case/order verified by prior raw audit.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(14,9.5));x=np.arange(1,1025);sx=x[31:]
    for panel,seed in zip(axs[0],[1729,1730]):
        panel.plot(x,records['normal',seed]['ce'],color='#a7adb5',lw=.55,alpha=.35,label='Raw per-update CE (standard run)')
        for method in methods:
            panel.plot(sx,smooth(records[method,seed]['ce']),label=labels[method],color=colors[method],lw=2 if method!='normal' else 3,alpha=.9)
        panel.set(title=f'Training loss · seed {seed}',xlabel='Optimizer update',ylabel='Full-block next-token CE (nats)')
        panel.text(.02,.03,'Bold lines: trailing 32-update mean.\nMatched blocks; text difficulty causes the large fluctuations.',transform=panel.transAxes,fontsize=8.5)
        panel.legend(loc='upper right',fontsize=8,framealpha=.9)
        top=panel.secondary_xaxis('top',functions=(lambda z:z*4096/1e6,lambda z:z*1e6/4096));top.set_xlabel('Training input tokens (millions)',fontsize=9)
    ax=axs[1,0]
    for method in ['four','one']:
        for seed in [1729,1730]:
            delta=records[method,seed]['ce']-records['normal',seed]['ce']
            ax.plot(sx,1000*smooth(delta),color=colors[method],ls=styles[seed],lw=1.8,label=f'{"Sequential 4" if method=="four" else "Weighted 1"} − standard 4, seed {seed}')
    ax.axhline(0,color=colors['normal'],lw=1.1);ax.set(title='Matched-block training-loss differences',xlabel='Optimizer update',ylabel='CE difference (×10⁻³ nats); below zero is better')
    ax.legend(loc='lower right',fontsize=8)
    ax=axs[1,1]
    for method in methods:
        v=np.array([records[method,seed]['vc'] for seed in [1729,1730]]);vs=records[method,1729]['vs']
        ax.plot(vs,v.mean(0),color=colors[method],lw=2,marker='o',markersize=3,label=labels[method]);ax.fill_between(vs,v.min(0),v.max(0),color=colors[method],alpha=.15)
    ax.set(title='Held-out packed validation tail',xlabel='Optimizer update',ylabel='Mean next-token CE (nats)')
    ax.legend(loc='upper right',fontsize=8)
    for ax in axs.ravel():ax.grid(alpha=.17);ax.set_xlim(0,1024)
    fig.suptitle('Pythia-410M: initialization comparison across two paired seeds',fontsize=16,y=.995)
    fig.text(.5,.951,'Frozen backbone · joint full-KV training · 4.2M book tokens per run · 1,024 updates · final checkpoint, no selection',ha='center',fontsize=10)
    fig.text(.5,.027,'Validation: 16 fixed held-out blocks, reset every 2,048 tokens; tail begins at index 1,020. Shading is the two-seed range, not a confidence interval.',ha='center',fontsize=8.3,color='#555555')
    fig.text(.5,.009,'This is not continuous streaming evaluation. All cached gates passed; two mixed-path diagnostic flags remain failed.',ha='center',fontsize=8.3,color='#555555')
    fig.tight_layout(rect=(0,.05,1,.93),h_pad=3,w_pad=2)
    for ext in ['png','svg','pdf']:fig.savefig(ROOT/f'training-loss-trajectories.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    with (ROOT/'training-loss-trajectories.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    result={'runs':summary,'smooth_window_updates':32,'raw_training_points_per_run':1024,'validation_checkpoints_per_run_including_initial':17,'validation_semantics':'16 fixed PG19validation blocks, loss index1020onward,2048-token block reset; not continuous streaming. Same packed validation buffer for all runs.','bands':'Min/max of two seeds, not confidence intervals.','notes':['Original normal initialization is parallel-captured samefourtokens, not Gaussian.','Four initial token IDs are identical; one-vs-four also changes parameter count, recent cache and RoPElayout.','Training batches vary by step, so raw CE is not a fixed-example learning curve.','Cosine LR approaches zero; flattening alone does not establish a data bottleneck.']}
    (ROOT/'training-loss-plot-data.json').write_text(json.dumps(result,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
