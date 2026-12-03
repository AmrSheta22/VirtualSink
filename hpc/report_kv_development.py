"""Reproducible, local-only presentation of independently verified dev outputs."""
import base64,csv,html,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'artifacts/pythia-kv-diversity-volume-20261109-r2-storage'
OUT=DATA/'readable-report-20261112'
LABELS={'books-1024':'Books · 4.2M','mixture-1024':'Mixture · 4.2M','books-4096':'Books · 16.8M','mixture-4096':'Mixture · 16.8M †'}
DOMAINS={'books':'Books (PG19)','general':'General web (C4)','science':'Science (Qasper)'}

def bootstrap(matrix,seed=12112026):
    rng=np.random.RandomState(seed);matrix=np.asarray(matrix);assert matrix.shape==(2,4)
    s=rng.randint(0,2,(20000,2));b=rng.randint(0,4,(20000,4));samples=matrix[s[:,:,None],b[:,None,:]].mean((1,2))
    return {'ce_delta':float(matrix.mean()),'ppl_percent':float(100*np.expm1(matrix.mean())),
            'ci95_percent':(100*np.expm1(np.percentile(samples,[2.5,97.5]))).tolist(),
            'ci975_percent':(100*np.expm1(np.percentile(samples,[1.25,98.75]))).tolist(),
            'per_seed_percent':(100*np.expm1(matrix.mean(1))).tolist(),
            'document_wins':int((matrix.mean(0)<0).sum()),'documents':4,'matrix':matrix.tolist()}

def main():
    OUT.mkdir(exist_ok=True);d=json.loads((DATA/'independent-development-comparison.json').read_text());controls=json.loads((DATA/'development-control-documents.json').read_text());identity=json.loads((DATA/'development-identity-verification.json').read_text())
    matrices={};summary=[];contrasts={}
    for domain in DOMAINS:
        matrices[domain]={}
        for policy in ['natural','frozen']:
            v=np.array([x['ce'] for x in controls[policy][domain]]);assert len(v)==4
            assert abs(math.exp(v.mean())-d['domains'][domain][policy+'_ppl'])<1e-10
            matrices[domain][policy]=np.stack([v,v])
        for policy in LABELS:
            v=np.asarray(d['domains'][domain]['conditions'][policy]['per_seed_document_ce']);assert v.shape==(2,4)
            assert abs(v.mean()-d['domains'][domain]['conditions'][policy]['ce'])<1e-12;matrices[domain][policy]=v
        for policy,v in matrices[domain].items():
            stat=bootstrap(v-matrices[domain]['natural']);summary.append({'model':'Pythia-410M','dataset_phase':'development','domain':domain,'policy':policy,'ce':float(v.mean()),'ppl':float(np.exp(v.mean())),'vs_streamingllm_percent':stat['ppl_percent'],'ci95_low':stat['ci95_percent'][0],'ci95_high':stat['ci95_percent'][1],'qualification_note':'seed1729 nonblocking mixed targetCE diagnostic failed; blocking cached oracle passed' if policy=='mixture-4096' else 'control' if policy in ['natural','frozen'] else 'both seeds cached and mixed checks passed'})
        contrasts[domain]={'vs_streamingllm':{p:bootstrap(matrices[domain][p]-matrices[domain]['natural']) for p in LABELS}}
        for name,a,b in [('diversity_4m','mixture-1024','books-1024'),('diversity_16m','mixture-4096','books-4096'),('volume_books','books-4096','books-1024'),('volume_mixture','mixture-4096','mixture-1024')]:contrasts[domain][name]=bootstrap(matrices[domain][a]-matrices[domain][b])
    (OUT/'statistics.json').write_text(json.dumps({'phase':'development only','identity':identity,'summary':summary,'contrasts':contrasts,'bootstrap':'20000 paired crossed draws: resample2training seeds and4whole documents; identical draws within each contrast; no token-independent replicates. Descriptive intervals with very small sample and exploratory multiplicity.'},indent=2))
    with (OUT/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
    fig,axes=plt.subplots(1,3,figsize=(13.6,5.2),sharey=True)
    colors=['#2563a7','#c46a21','#2563a7','#c46a21'];markers=['o','o','D','D']
    for ax,domain in zip(axes,DOMAINS):
        for y,policy in enumerate(LABELS):
            st=contrasts[domain]['vs_streamingllm'][policy];x=st['ppl_percent'];lo,hi=st['ci95_percent']
            ax.plot([lo,hi],[y,y],color=colors[y],linewidth=2.2);ax.scatter([x],[y],color=colors[y],marker=markers[y],s=58,zorder=3)
            ax.annotate(f'{x:+.2f}%',(x,y),xytext=(0,-19),textcoords='offset points',ha='center',fontsize=10,color=colors[y],weight='bold')
        ax.axvline(0,color='#333333',linewidth=1.2);ax.set_title(DOMAINS[domain],weight='bold',pad=16);ax.set_xlim(-2.5,3.0);ax.set_ylim(3.65,-.65);ax.set_xticks([-2,-1,0,1,2,3]);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0);ax.set_xlabel('PPL change vs StreamingLLM (%)',labelpad=12)
    axes[0].set_yticks(range(4),list(LABELS.values()));fig.suptitle('Pythia-410M: mixture helps relative to books-only, but science still trails StreamingLLM',x=.01,ha='left',fontsize=14,weight='bold')
    fig.text(.01,.02,'DEVELOPMENT ONLY · 2 paired seeds × 4 documents/domain · Points: exp(mean CE) ratios · Lines: descriptive 95% paired bootstrap intervals\nLeft of zero = better than StreamingLLM; right = worse. Fixed final checkpoints; unchanged model/cache/decoder within comparisons.\n† Mixture16.8M seed1729 retains a nonblocking mixed-path diagnostic failure; its blocking cached oracle passed.',fontsize=9.5,color='#444444')
    fig.tight_layout(rect=[0,.16,1,.91]);fig.savefig(OUT/'baseline-comparison.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'baseline-comparison.svg',bbox_inches='tight');plt.close(fig)
    # Direct volume comparison isolates the question in the annotated sentence.
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),sharey=True)
    for ax,key,title in zip(axes,['volume_books','volume_mixture'],['Books-only training','Mixture training']):
        for y,domain in enumerate(DOMAINS):
            st=contrasts[domain][key];x=st['ppl_percent'];lo,hi=st['ci95_percent'];ax.plot([lo,hi],[y,y],color='#475569',lw=2);ax.scatter([x],[y],color='#2563a7',s=50);ax.annotate(f'{x:+.3f}%',(x,y),xytext=(0,-17),textcoords='offset points',ha='center',weight='bold',fontsize=10)
        ax.axvline(0,color='#333333',lw=1);ax.set_xlim(-1.05,.65);ax.set_ylim(2.65,-.55);ax.set_title(title,weight='bold');ax.grid(axis='x',alpha=.2);ax.set_xlabel('PPL change: 16.8M vs 4.2M tokens (%)');ax.tick_params(axis='y',length=0)
    axes[0].set_yticks(range(3),list(DOMAINS.values()));fig.suptitle('What did the larger training budget change?',x=.01,ha='left',weight='bold',fontsize=14);fig.text(.01,.02,'Negative = larger budget better. Same paired seeds/documents; 95% descriptive bootstrap. Volume also changes optimization duration and cosine horizon.',fontsize=9.5);fig.tight_layout(rect=[0,.1,1,.91]);fig.savefig(OUT/'volume-comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
    rows=[]
    for policy,label in [('natural','StreamingLLM'),('frozen','Frozen training prefix')]+list(LABELS.items()):
        cells=[math.exp(matrices[domain][policy].mean()) for domain in DOMAINS];rows.append((label,cells))
    def table_html():
        return '<table><thead><tr><th>Method / training budget</th>'+''.join('<th>'+html.escape(v)+'</th>' for v in DOMAINS.values())+'</tr></thead><tbody>'+''.join('<tr><th>'+html.escape(label)+'</th>'+''.join(f'<td>{v:.4f}</td>' for v in cells)+'</tr>' for label,cells in rows)+'</tbody></table>'
    def image_html(name):return '<img alt="Development result chart" src="data:image/png;base64,'+base64.b64encode((OUT/name).read_bytes()).decode()+'">'
    caveat='Development only: four documents per domain and two training seeds. Confirmation results are not used here. Intervals are descriptive and do not establish population generalization or familywise significance.'
    methods='Frozen FP32 Pythia-410M (revision9879c9b5f8bea9051dcb0e68dff21493d67e9d4f); joint full-valued rawKV, four slots/head/layer,196608trainable parameters. Same original parallel-captured training-only prefix initializer across all arms. PrefixKVDecoder joint softmax, prefixRoPE0..3/cache-relative recent/query;1024saved=4virtual+1020recent/1025transient. Full-block next-token CE,2048block/accum2, AdamWdecay0/clip1, keyLR1e-4/valueLR1e-3,100warmup/cosine, final1024or4096steps. Model/backbone, source, targets and cache are matched; volume includes a longer optimization/schedule horizon. Natural StreamingLLM retains actual article-prefix KV. Books:PG19; web:C4English; science:Qasper context-only. Each book resets cache. All-region quality is reported.'
    qualification='All eight410M final checkpoints passed the blocking cached-HF oracle. Mixture16.8M seed1729 retains its nonblocking mixed-path diagnostic failure: target CE error0.00111722946 exceeds0.001. No flag was relabeled and no seed dropped. This is a410M report; no1.4B scaling conclusion is made.'
    body='<h1>Books vs mixture: the actual development results</h1><p class="sub">Pythia-410M · All-region next-token perplexity · Lower is better</p><div class="callout"><b>Main finding:</b> Mixture training is better than books-only on web/science. However, its science perplexity is still higher than StreamingLLM. Four times the training budget improves books quality but shows no transfer improvement in these development point estimates.</div><h2>1. Actual perplexities</h2>'+table_html()+'<p>Perplexity = exp(mean cross-entropy), averaging matched seeds/documents before exponentiation. It is not an arithmetic average of token perplexities.</p><h2>2. Relative to StreamingLLM</h2>'+image_html('baseline-comparison.png')+'<h2>3. Does 16.8M improve on 4.2M?</h2>'+image_html('volume-comparison.png')+'<h2>4. Reading the science result correctly</h2><p>StreamingLLM: <b>13.6225</b>. Mixture4.2M: <b>13.6984 (+0.56%)</b>. Mixture16.8M: <b>13.7355 (+0.83%)</b>. Mixing recovers part of the books-only transfer penalty, but does not beat the stronger baseline on science.</p><h2>Limits and qualification</h2><p>'+caveat+'</p><p>'+qualification+'</p><h2>Exact comparison setup</h2><p>'+methods+'</p><p>Original initializer SHA256: '+identity['initial_sha256']+'<br>Source catalogue SHA256: '+identity['source_catalog_sha256']+'</p>'
    css='body{font:16px/1.55 system-ui,sans-serif;max-width:1120px;margin:35px auto;padding:0 24px;color:#17202a}h1{font-size:31px;line-height:1.2}h2{margin-top:32px}.sub{color:#536273}.callout{background:#eef4fa;border-left:5px solid #2563a7;padding:18px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:11px 14px;border-bottom:1px solid #d9e0e7;text-align:right}th:first-child{text-align:left}thead{background:#edf1f5}img{max-width:100%;height:auto}p{overflow-wrap:anywhere}@media print{body{max-width:none;margin:0}h2{break-after:avoid}img,table{break-inside:avoid}}'
    (OUT/'REPORT.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>Pythia410M development report</title><style>'+css+'</style></head><body>'+body+'</body></html>',encoding='utf-8')
    md=['# Pythia-410M books vs mixture — development results','',caveat,'','## Actual perplexity (lower is better)','','| Method | Books | General web | Science |','|---|---:|---:|---:|']
    md += ['| '+label+' | '+' | '.join(f'{v:.4f}' for v in cells)+' |' for label,cells in rows]
    md += ['','## What changes with more training?','','| Training | Books | General web | Science |','|---|---:|---:|---:|']
    for key,label in [('volume_books','Books only'),('volume_mixture','Mixture')]:md.append('| '+label+' | '+' | '.join(f"{contrasts[x][key]['ppl_percent']:+.3f}%" for x in DOMAINS)+' |')
    md+=['','Changes compare16.8M with4.2M. Negative means larger budget improves quality. Books-only gains mostly stay in books; mixture transfer point estimates become slightly worse. This is not proof longer training can never help.','',qualification,'',methods,'','See REPORT.html for readable plots, results.csv for exact values and statistics.json for paired95/97.5%intervals and every seed/document contrast.']
    (OUT/'REPORT.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print(OUT)
    for domain in DOMAINS:
        print(domain,{key:(contrasts[domain][key]['ppl_percent'],contrasts[domain][key]['ci95_percent']) for key in ['volume_books','volume_mixture']})

if __name__=='__main__':main()
