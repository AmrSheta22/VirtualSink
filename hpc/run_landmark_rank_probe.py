"""Replay identical semantic trajectories and measure alternative block ranks."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

from landmark_rank_probe import METHODS,CUTOFFS,install_key_capture,make_probe


def digest(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def verify(root):
    plan=json.loads((root/'plan.json').read_text())
    for name,expected in json.loads((root/'source-sha256.json').read_text()).items():
        if digest(root/'release'/name)!=expected:raise ValueError('probe source changed: '+name)
    parent=Path(plan['parent_root'])
    for name,expected in plan['parent_hashes'].items():
        if digest(parent/name)!=expected:raise ValueError('parent changed: '+name)
    report=json.loads((parent/'REPORT.json').read_text())
    if not report['complete']:raise ValueError('parent experiment not complete')
    dataset=json.loads((parent/'dataset.json').read_text())
    return plan,parent,dataset


def evaluate(root):
    folder=root/'results';folder.mkdir(parents=True,exist_ok=False)
    try:
        plan,parent,dataset=verify(root)
        sys.path.insert(0,str(parent/'release/hpc'))
        from run_late_complement import setup_model
        _,_,_,runtime,_,model,old,handles=setup_model(parent,'semantic_all')
        for handle in handles:handle.remove()
        from run_ppr_distance import score
        from evaluate_ppr_gate_crossover import parameter_digest
        import torch
        graph=importlib.import_module('virtualsink.attention.temporal_ppr');probe=make_probe(graph)
        importlib.import_module('virtualsink.uptraining.temporal_ppr').route=probe
        key_handles=install_key_capture(model,probe)
        before=parameter_digest(model);prefix=runtime.prefix_digest(model)
        gate=json.loads((parent/'gate.json').read_text())['checks']['semantic_all']
        if before!=gate['parameter_sha256'] or prefix!=gate['prefix_sha256']:raise ValueError('wrong checkpoint/prefix')
        references={(x['group'],x['truth']):x for x in map(json.loads,
            (parent/'results/semantic_all/scores.jsonl').read_text().splitlines())}
        rows=0;max_error=0.
        with (folder/'scores.jsonl').open('w') as sf,(folder/'ranks.jsonl').open('w') as rf:
            for group in dataset['groups']:
                for truth in range(8):
                    actual=score(model,probe,group,truth);expected=references[(group['id'],truth)]
                    error=max(abs(a-b) for a,b in zip(actual['candidate_logits'],expected['candidate_logits']))
                    max_error=max(max_error,error)
                    if error!=0 or actual['answer_nll']!=expected['answer_nll']:
                        raise ValueError('read-only replay changed candidate logits/loss')
                    if any(a['selected_by_kv_group']!=b['selected_by_kv_group'] for a,b in zip(actual['routes'],expected['routes'])):
                        raise ValueError('read-only replay changed semantic routes')
                    if len(probe.ranking)!=24:raise ValueError('missing layer ranks')
                    profile=dict(group=group['id'],data_seed=group['data_seed'],truth=truth,
                        interference=group['interference'],layers=probe.ranking)
                    sf.write(json.dumps(actual,allow_nan=False)+'\n');sf.flush()
                    rf.write(json.dumps(profile,allow_nan=False)+'\n');rf.flush();rows+=1
                write(root/'progress.json',dict(rows=rows,backgrounds=rows//8,last_group=group['id'],
                    max_candidate_logit_error=max_error,last_instrumented_seconds=actual['instrumented_forward_seconds']))
                print('RANK_PROBE_SCORED',rows,'backgrounds',rows//8,'max_error',max_error,
                    'seconds',actual['instrumented_forward_seconds'],flush=True)
        if rows!=96:raise ValueError('incomplete rank-probe cases')
        if parameter_digest(model)!=before or runtime.prefix_digest(model)!=prefix:raise ValueError('model/prefix changed')
        write(root/'complete.json',dict(complete=True,rows=rows,backgrounds=12,
            max_candidate_logit_error=max_error,parameter_sha256=before,prefix_sha256=prefix,
            plan_sha256=digest(root/'plan.json'),source_sha256=digest(root/'source-sha256.json'),
            scores_sha256=digest(folder/'scores.jsonl'),ranks_sha256=digest(folder/'ranks.jsonl'),
            gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID']))
        print('RANK_PROBE_COMPLETE',flush=True)
    except BaseException as exc:
        write(root/'FAILED.json',dict(type=type(exc).__name__,message=str(exc)));raise


def entries(rows,method,layers):
    return [head for row in rows for layer in row['layers'] if layer['layer'] in layers
            for head in layer['methods'][method]]


def summarize(selected):
    return dict(query_group_observations=len(selected),top1_is_fact=statistics.mean(x['top1_is_fact'] for x in selected),
        mean_top1_key_norm_percentile=statistics.mean(x['top1_key_norm_percentile'] for x in selected),
        top1_first_eight_blocks=statistics.mean(x['top_blocks'][0]<8 for x in selected),
        fact_recall_at={str(k):statistics.mean(x['fact_recall_at'][str(k)] for x in selected) for k in CUTOFFS},
        both_at={str(k):statistics.mean(x['both_at'][str(k)] for x in selected) for k in CUTOFFS},
        facts={kind:dict(mean_rank_min=statistics.mean(x['facts'][kind]['rank_min'] for x in selected),
            median_rank_min=statistics.median(x['facts'][kind]['rank_min'] for x in selected),
            median_rank_max=statistics.median(x['facts'][kind]['rank_max'] for x in selected),
            mrr_optimistic=statistics.mean(1/x['facts'][kind]['rank_min'] for x in selected),
            ties_fraction=statistics.mean(x['facts'][kind]['rank_min']!=x['facts'][kind]['rank_max'] for x in selected),
            max_winner_within_fact=(statistics.mean(x['facts'][kind]['winner_within_fact'] for x in selected)
                if 'winner_within_fact' in selected[0]['facts'][kind] else None)) for kind in ['relation','value']})


def paired_background_delta(rows,left,right,metric):
    deltas={}
    for group in sorted({r['group'] for r in rows}):
        subset=[r for r in rows if r['group']==group]
        a=entries(subset,left,range(16,24));b=entries(subset,right,range(16,24))
        if metric=='top1':f=lambda x:x['top1_is_fact']
        else:f=lambda x:x['both_at']['2']
        deltas[group]=statistics.mean(f(x) for x in a)-statistics.mean(f(x) for x in b)
    return dict(mean_delta=statistics.mean(deltas.values()),by_background=deltas)


def report(root):
    plan,parent,dataset=verify(root)
    if not (root/'complete.json').exists():
        write(root/'INCOMPLETE.json',dict(complete=False));raise RuntimeError('rank probe incomplete')
    done=json.loads((root/'complete.json').read_text())
    for key,path in [('plan_sha256',root/'plan.json'),('source_sha256',root/'source-sha256.json'),
        ('scores_sha256',root/'results/scores.jsonl'),('ranks_sha256',root/'results/ranks.jsonl')]:
        if done[key]!=digest(path):raise ValueError('probe evidence changed')
    gate=json.loads((parent/'gate.json').read_text())['checks']['semantic_all']
    if any(done[k]!=gate[k] for k in ['parameter_sha256','prefix_sha256']):raise ValueError('wrong model identity')
    if done['max_candidate_logit_error']!=0:raise ValueError('probe changed model outputs')
    rows=[json.loads(x) for x in (root/'results/ranks.jsonl').read_text().splitlines()]
    wanted={(g['id'],i) for g in dataset['groups'] for i in range(8)}
    if len(rows)!=96 or {(r['group'],r['truth']) for r in rows}!=wanted:raise ValueError('rank coverage')
    for row in rows:
        if len(row['layers'])!=24:raise ValueError('layer coverage')
        for l,layer in enumerate(row['layers']):
            if layer['layer']!=l or set(layer['methods'])!=set(METHODS):raise ValueError('method/layer mismatch')
            for method,heads in layer['methods'].items():
                if len(heads)!=2:raise ValueError('KV-group coverage')
                for head in heads:
                    if len(head['top_blocks'])!=16 or len(set(head['top_blocks']))!=16 or any(j>=252 or j<0 for j in head['top_blocks']):
                        raise ValueError('invalid candidate top16')
                    for fact in head['facts'].values():
                        if not 1<=fact['rank_min']<=fact['rank_max']<=252 or not math.isfinite(fact['score']):
                            raise ValueError('invalid fact rank')
    results={method:dict(all_layers=summarize(entries(rows,method,range(24))),
        late_layers=summarize(entries(rows,method,range(16,24))),
        by_layer={str(l):summarize(entries(rows,method,[l])) for l in range(24)},
        by_background={g['id']:summarize(entries([r for r in rows if r['group']==g['id']],method,range(16,24)))
            for g in dataset['groups']}) for method in METHODS}
    contrasts={m:{metric:paired_background_delta(rows,m,'mean_raw',metric) for metric in ['top1','both_at2']}
        for m in METHODS if m!='mean_raw'}
    write(root/'REPORT.json',dict(complete=True,results=results,contrasts=contrasts,scope=plan['scope'],
        semantic_replay_max_logit_error=done['max_candidate_logit_error'],
        note='Ranks share identical semantic hidden states; max-token scores were measured but never used for attention routing.'))
    lines=['# Mean-landmark versus token-maximum ranking probe','',plan['scope'],'',
        '| Scoring method | Late top1 contains a fact | Late both facts in top2 | Late both facts in top16 | Median relation rank | Median value rank |',
        '|---|---:|---:|---:|---:|---:|']
    for method,value in results.items():
        x=value['late_layers'];lines.append(f"| {method} | {x['top1_is_fact']:.1%} | {x['both_at']['2']:.1%} | {x['both_at']['16']:.1%} | {x['facts']['relation']['median_rank_min']:.1f} | {x['facts']['value']['median_rank_min']:.1f} |")
    lines+=['','Late means layers16-23 and two shared KV groups. Cutoffs use descending score with lower block ID breaking ties; '
        'fact rank intervals preserve exact ties. All 96 semantic outputs/losses/routes reproduced exactly. '
        'These are 12 reused diagnostic backgrounds with eight paired labels each, not independent samples per layer/head.',
        '', 'This diagnostic measures ranking sensitivity on one frozen trajectory. It does not measure end-to-end accuracy under maximum-token routing.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('RANK_PROBE_REPORT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['evaluate','report']);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    if a.action=='evaluate':evaluate(a.root)
    else:report(a.root)
