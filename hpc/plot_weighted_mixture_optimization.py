"""Plot sealed development selection and independently audited confirmation."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    stats=json.loads((folder/'statistics.json').read_text())
    verified=json.loads((folder/'FINAL-VERIFIED.json').read_text());assert verified['passed']
    selection=stats['selection'];tags=['base','k-low','k-high','v-low','v-high']
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    for i,method in enumerate(['direct','mlp']):
        values=selection['scores'][method];baseline=values['base']
        axes[0].bar(np.arange(5)+(i-.5)*.36,[100*np.expm1(values[t]-baseline) if t in values else np.nan for t in tags],width=.34,label=method)
    axes[0].axhline(0,color='0.3',lw=1);axes[0].set_xticks(range(5),tags);axes[0].set_ylabel('Development PPL change vs own default (%)')
    axes[0].set_title('Learning-rate selection: 12 development documents');axes[0].legend()
    domains=['balanced_all','books','general','science'];contrast=stats['contrasts']['selected_mlp_vs_direct']
    for i,domain in enumerate(domains):
        value=contrast[domain];mid=value['ppl_percent'];lo,hi=value['ci97_5_percent']
        axes[1].plot([lo,hi],[i,i],color='#246b94',lw=3);axes[1].scatter([mid],[i],color='#246b94',s=50,zorder=3)
    axes[1].axvline(0,color='0.3',ls='--',lw=1);axes[1].set_yticks(range(4),['Equal-domain mean','Books','Web','Science']);axes[1].invert_yaxis()
    axes[1].set_xlabel('Selected MLP vs selected direct: PPL change (%)');axes[1].set_title('Fresh confirmation: 18 documents, 2 seeds')
    fig.suptitle('Weighted single slot · 16.8M input tokens per run',fontweight='bold')
    fig.text(.99,-.025,'Negative favors MLP; bars show paired seed/document bootstrap 97.5% intervals. Two seeds limit precision.',ha='right',fontsize=9)
    for suffix in ['png','svg','pdf']:fig.savefig(folder/('optimization-results.'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':plot(Path(sys.argv[1]))
