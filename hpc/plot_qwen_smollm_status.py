"""Plot audited family replication and development-only continuation effects."""
import hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
REPO=Path(__file__).resolve().parents[1]
OUT=REPO/'artifacts/qwen-smollm-results-20261201'
def read(name):
    p=REPO/'artifacts'/name;v=json.loads((p/'statistics.json').read_text());proof=json.loads((p/'FINAL-VERIFIED.json').read_text())
    assert proof['passed'] and proof['statistics_sha256']==hashlib.sha256((p/'statistics.json').read_bytes()).hexdigest()
    return v
def main():
    q=read('qwen-kv-continuation-20261127-v1');s=read('smollm-kv-mixture-warmup-20261127-v1');e=read('smollm-kv-continuation-warmup-20261127-v1')
    initial=[('SmolLM2 360M',s['models']['36']['contrasts']['selected_vs_natural_post']['balanced']),('SmolLM2 1.7B',s['models']['17']['contrasts']['selected_vs_natural_post']['balanced'])]
    extension=[('Qwen 0.5B',q['models']['05']['contrasts_vs_parent']['post']['balanced']),('Qwen 1.5B',q['models']['15']['contrasts_vs_parent']['post']['balanced']),('SmolLM2 360M',e['models']['36']['contrasts_vs_parent']['post']['balanced']),('SmolLM2 1.7B',e['models']['17']['contrasts_vs_parent']['post']['balanced'])]
    OUT.mkdir(parents=True,exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,5.2),gridspec_kw={'wspace':.52});fig.subplots_adjust(top=.77,bottom=.21,left=.12,right=.97)
    fig.suptitle('Audited results: model-family replication and continuation',x=.05,ha='left',fontsize=18,fontweight='bold',y=.97)
    fig.text(.05,.885,'Post-eviction perplexity change; lower is better. Bars show 97.5% paired-bootstrap intervals.',fontsize=11,color='#475569')
    for ax,rows,title,caption in [(axes[0],initial,'Main SmolLM2 training with warmup','Selected 3× rate vs StreamingLLM\n18 reference documents; 2 seeds'),(axes[1],extension,'Additional 1,024 training steps','Step 5,120 vs step 4,096\n12 reused development documents; 2 seeds')]:
        for i,(label,c) in enumerate(rows):
            value=c['ppl_percent'];lo,hi=c['ci97_5_percent'];color='#14815f' if value<0 else '#be4747'
            ax.errorbar(value,i,xerr=np.array([[value-lo],[hi-value]]),fmt='o',color=color,elinewidth=2,capsize=5,markersize=7)
            ax.annotate(f'{value:+.4f}%',(value,i),xytext=(0,14),textcoords='offset points',ha='center',fontsize=10,color=color)
        ax.set_yticks(range(len(rows)),[r[0] for r in rows]);ax.set_ylim(len(rows)-.5,-.65);ax.axvline(0,color='#64748b',linestyle='--',linewidth=1);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.set_xlabel('Perplexity change (%)');ax.set_title(title,loc='left',fontsize=13,pad=14);ax.text(0,-.28,caption,transform=ax.transAxes,fontsize=10,color='#475569')
    axes[0].set_xlim(-1,.95);axes[1].set_xlim(-.06,.07)
    for ext in ['png','svg','pdf']:fig.savefig(OUT/('results.'+ext),dpi=170,facecolor='white')
    (OUT/'summary.json').write_text(json.dumps({'main_warmup':dict(initial),'continuation':dict(extension),'interval_percent':97.5,'extension_scope':'Reused development only; no fresh confirmation.'},indent=2));plt.close(fig)
    print(OUT/'results.png')
if __name__=='__main__':main()
