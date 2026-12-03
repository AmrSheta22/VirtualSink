"""Frozen-checkpoint, paired query-route interventions; no training."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

from ppr_fact_diagnostic import ARMS,BASES,analyze_parent,digest,load_parent,make_hook,summarize_trace,targets


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def verify(root):
    plan=json.loads((root/'plan.json').read_text())
    for name,expected in json.loads((root/'source-sha256.json').read_text()).items():
        if digest(root/'release'/name)!=expected:raise ValueError('diagnostic release changed: '+name)
    parent=Path(plan['parent_root'])
    for name,expected in plan['parent_hashes'].items():
        if digest(parent/name)!=expected:raise ValueError('parent evidence changed: '+name)
    _,groups,rows=load_parent(parent)
    return plan,parent,groups,rows


def evaluate(root,index):
    plan,parent,groups,parent_rows=verify(root)
    base,arm=plan['cases'][index]['base'],plan['cases'][index]['arm']
    folder=root/'results'/f'{base}--{arm}';folder.mkdir(parents=True,exist_ok=False)
    try:
        # Reuse the byte-pinned parent runtime, not editable workspace sources.
        sys.path.insert(0,str(parent/'release/hpc'))
        from run_ppr_distance import model_for,score
        from evaluate_ppr_gate_crossover import parameter_digest
        import torch
        _,source,runtime,dataset,model,_=model_for(parent,base)
        graph=importlib.import_module('virtualsink.attention.temporal_ppr')
        hook=make_hook(base,arm,graph,len(model.model.layers))
        importlib.import_module('virtualsink.uptraining.temporal_ppr').route=hook
        before=parameter_digest(model);prefix=runtime.prefix_digest(model)
        expected=json.loads((parent/'gate.json').read_text())
        if before!=expected['parameter_sha256'] or prefix!=expected['prefix_sha256']:
            raise ValueError('model identity changed')
        original={(r['group'],r['truth']):r for r in parent_rows[base]}
        scored=[];max_error=0.
        with (folder/'scores.jsonl').open('w') as stream:
            for group in groups:
                for truth in range(8):
                    row=score(model,hook,group,truth);row.update(base=base,arm=arm)
                    if arm=='baseline':
                        old=original[(group['id'],truth)]
                        error=max(abs(a-b) for a,b in zip(row['candidate_logits'],old['candidate_logits']))
                        max_error=max(max_error,error)
                        if error!=0 or row['answer_nll']!=old['answer_nll']:
                            raise ValueError('no-op baseline logits/loss failed exact reproduction')
                        if any(a['selected_by_kv_group']!=b['selected_by_kv_group'] for a,b in zip(row['routes'],old['routes'])):
                            raise ValueError('no-op baseline routes changed')
                    row['fact_trace']=summarize_trace(row,group)
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();scored.append(row)
                write(folder/'progress.json',dict(base=base,arm=arm,rows=len(scored),group=group['id']))
                print('FACT_SCORED',base,arm,len(scored),'seconds',row['instrumented_forward_seconds'],flush=True)
        if len(scored)!=24:raise ValueError('incomplete diagnostic coverage')
        if before!=parameter_digest(model) or prefix!=runtime.prefix_digest(model):
            raise ValueError('model or frozen prefix mutated')
        write(folder/'complete.json',dict(complete=True,base=base,arm=arm,rows=len(scored),
            parameter_sha256=before,prefix_sha256=prefix,scores_sha256=digest(folder/'scores.jsonl'),
            plan_sha256=digest(root/'plan.json'),source_sha256=digest(root/'source-sha256.json'),
            baseline_max_logit_error=max_error if arm=='baseline' else None,
            gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID']))
        print('FACT_COMPLETE',base,arm,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(type=type(exc).__name__,message=str(exc),base=base,arm=arm));raise


def aggregate(rows,baseline):
    def margin(row):
        values=row['candidate_logits'];truth=row['truth']
        return values[truth]-max(v for i,v in enumerate(values) if i!=truth)
    paired=[baseline[(r['group'],r['truth'])] for r in rows]
    return dict(examples=len(rows),backgrounds=len({r['group'] for r in rows}),
        choice_accuracy=statistics.mean(r['choice_correct'] for r in rows),
        answer_nll=statistics.mean(r['answer_nll'] for r in rows),
        paired_accuracy_delta=statistics.mean(int(r['choice_correct'])-int(b['choice_correct']) for r,b in zip(rows,paired)),
        paired_nll_delta=statistics.mean(r['answer_nll']-b['answer_nll'] for r,b in zip(rows,paired)),
        paired_target_margin_delta=statistics.mean(margin(r)-margin(b) for r,b in zip(rows,paired)),
        any_same_group_both_fraction=statistics.mean(r['fact_trace']['any_same_group_both'] for r in rows),
        anywhere_both_fraction=statistics.mean(r['fact_trace']['anywhere_both'] for r in rows))


def report(root):
    plan,parent,groups,parent_rows=verify(root);results={};missing=[]
    gate=json.loads((parent/'gate.json').read_text())
    wanted={(g['id'],i) for g in groups for i in range(8)}
    for item in plan['cases']:
        base,arm=item['base'],item['arm'];name=f'{base}--{arm}';folder=root/'results'/name
        if not (folder/'complete.json').exists():missing.append(name);continue
        done=json.loads((folder/'complete.json').read_text())
        for key,path in [('scores_sha256',folder/'scores.jsonl'),('plan_sha256',root/'plan.json'),
                         ('source_sha256',root/'source-sha256.json')]:
            if done[key]!=digest(path):raise ValueError('diagnostic evidence hash mismatch')
        for key in ['parameter_sha256','prefix_sha256']:
            if done[key]!=gate[key]:raise ValueError('model identity mismatch')
        rows=[json.loads(x) for x in (folder/'scores.jsonl').read_text().splitlines()]
        if len(rows)!=24 or {(r['group'],r['truth']) for r in rows}!=wanted:raise ValueError('row coverage')
        original={(r['group'],r['truth']):r for r in parent_rows[base]}
        for row in rows:
            if not math.isfinite(row['answer_nll']):raise ValueError('nonfinite score')
            if len(row['routes'])!=24:raise ValueError('layer coverage')
            for l,t in enumerate(row['routes']):
                forced=targets(arm,l)
                if t['forced_roles']!=list(forced):raise ValueError('wrong layer intervention')
                if forced:
                    group=next(g for g in groups if g['id']==row['group'])
                    required={s['block'] for s in group['evidence'] if s['kind'] in forced}
                    if any(not required<=set(z) for z in t['selected_by_kv_group']):raise ValueError('forced fact absent')
            if arm=='baseline':
                old=original[(row['group'],row['truth'])]
                if row['candidate_logits']!=old['candidate_logits'] or row['answer_nll']!=old['answer_nll']:
                    raise ValueError('baseline reproduction mismatch')
        summary=aggregate(rows,original)
        summary['by_data_seed']={str(seed):aggregate([r for r in rows if r['data_seed']==seed],original)
                                 for seed in [1729,2718,3141]}
        results[name]=summary
    if missing:
        write(root/'INCOMPLETE.json',dict(complete=False,missing=missing));raise RuntimeError('missing diagnostic arms')
    analyze_parent(parent,root)
    write(root/'REPORT.json',dict(complete=True,results=results,scope=plan['scope'],
        original_oracle_accuracy=statistics.mean(r['choice_correct'] for r in parent_rows['oracle']),
        note='Original oracle uses local128 on other query blocks; both_all preserves base routes there. Compare paired swaps within base.'))
    lines=['# Paired fact oracle substitutions','',plan['scope'],'',
        '| Base | Intervention | Choice accuracy | Paired NLL change | Paired target-margin change |',
        '|---|---|---:|---:|---:|']
    for name,x in results.items():
        base,arm=name.split('--');lines.append(f"| {base} | {arm} | {x['choice_accuracy']:.1%} | {x['paired_nll_delta']:+.4f} | {x['paired_target_margin_delta']:+.4f} |")
    lines+=['','Negative NLL change and positive target-margin change indicate improvement. '
            'Layers 0-7 / 8-15 / 16-23 define early / middle / late. '
            'All query KV groups receive the selected role(s); the per-group two-block budget stays fixed. '
            'Single-role swaps retain a baseline spare tile when possible; both-fact swaps replace both.',
            '', 'These interventions demonstrate sensitivity to supplied routes. Coverage alone does not prove attention mass or a specific reasoning path. '
            'Three reused backgrounds and eight counterfactual labels are exploratory paired observations, not 24 independent contexts.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('FACT_REPORT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['evaluate','report'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.action=='evaluate':evaluate(a.root,a.index)
    else:report(a.root)
