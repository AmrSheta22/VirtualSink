"""Plot independently audited Qwen size/rate reference-confirmation results."""
import hashlib,json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(folder):
    audit=json.loads((folder/'FINAL-VERIFIED.json').read_text());assert audit['passed']
    assert hashlib.sha256((folder/'statistics.json').read_bytes()).hexdigest()==audit['statistics_sha256']
    s=json.loads((folder/'statistics.json').read_text())
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13.8,5.7),layout='constrained')
    domains=['balanced','books','general','science'];names=['Equal-domain mean','Books','Web','Science']
    for column,(key,title,label) in enumerate([
        ('selected_vs_natural_post','Selected 3× recipe vs StreamingLLM','Post-eviction PPL change vs StreamingLLM (%)'),
        ('x10_vs_x3_post','10× vs 3× starting rates','Post-eviction PPL change: 10× vs 3× (%)')]):
        ax=axes[column]
        for size,name,color,offset in [('05','Qwen 0.5B','#2474a6',-.12),('15','Qwen 1.5B','#d47a26',.12)]:
            c=s['models'][size]['contrasts'][key]
            for j,d in enumerate(domains):
                value=c[d];lo,hi=value['ci97_5_percent'];y=j+offset
                ax.plot([lo,hi],[y,y],color=color,lw=2.5)
                ax.scatter(value['ppl_percent'],y,color=color,s=45,label=name if j==0 else None,zorder=3)
        ax.axvline(0,color='0.4',ls='--',lw=1);ax.set_yticks(range(4),names);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel(label);ax.grid(axis='x',alpha=.15);ax.legend(loc='upper right')
    fig.suptitle('Qwen joint KV · frozen backbone · 16.8M mixture tokens · no warmup',fontweight='bold')
    fig.text(.5,-.025,'Positive means worse. Bars: paired seed/document bootstrap 97.5% intervals; 2 seeds and 18 fixed reference documents.',ha='center',fontsize=10)
    for ext in ['png','svg','pdf']:fig.savefig(folder/('qwen-mixture-results.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':plot(Path(sys.argv[1]))
