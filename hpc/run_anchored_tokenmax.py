"""Fresh end-to-end ablation of preserving the top token-max candidate."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import sys
import statistics

from anchored_tokenmax_router import POLICIES,make_controller
from anchored_tokenmax_data import build_dataset


def digest(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def verify(root,need_data=True):
    plan=json.loads((root/'plan.json').read_text())
    if plan['policies']!=list(POLICIES):raise ValueError('policy matrix changed')
    for name,sha in json.loads((root/'source-sha256.json').read_text()).items():
        if digest(root/'release'/name)!=sha:raise ValueError('anchored source changed: '+name)
    parent=Path(plan['parent_root'])
    for name,sha in plan['parent_hashes'].items():
        if digest(parent/name)!=sha:raise ValueError('parent evidence changed: '+name)
    for name,sha in plan['exclusion_files'].items():
        if digest(Path(name))!=sha:raise ValueError('excluded dataset changed')
    if need_data:
        identity=json.loads((root/'dataset-identity.json').read_text())
        if digest(root/'dataset.json')!=identity['file_sha256']:raise ValueError('fresh anchored data changed')
        data=json.loads((root/'dataset.json').read_text())
    else:data=None
    sys.path.insert(0,str(parent/'release/hpc'))
    import run_tokenmax_pair as old
    return plan,parent,data,old


def model_for(root):
    plan,parent,data,old=verify(root)
    _,_,_,runtime,model=old.base_model(parent)
    return plan,parent,data,old,runtime,model


def attach(model,policy):
    import tokenmax_pair_router as parent_module
    graph=importlib.import_module('virtualsink.attention.temporal_ppr')
    control=make_controller(policy,graph,parent_module)
    importlib.import_module('virtualsink.uptraining.temporal_ppr').route=control
    return control,parent_module.install_features(model,control)


def prepare(root):
    plan,parent,_,old=verify(root,False)
    original=Path(json.loads((parent/'plan.json').read_text())['original_root'])
    sys.path.insert(0,str(original/'release/hpc'))
    import ppr_distance_benchmark as benchmark
    import late_complement_data as builder
    from tokenizers import Tokenizer
    token_path=original/'tokenizer.json'
    if digest(token_path)!=plan['tokenizer_sha256']:raise ValueError('wrong tokenizer')
    tokenizer=Tokenizer.from_file(str(token_path))
    excluded=dict(groups=json.loads((parent/'dataset.json').read_text())['groups'])
    for filename in plan['exclusion_files']:
        excluded['groups']+=json.loads(Path(filename).read_text())['groups']
    data=build_dataset(lambda t:tokenizer.encode(t,add_special_tokens=False).ids,benchmark,builder,excluded)
    write(root/'dataset.json',data)
    write(root/'dataset-identity.json',dict(file_sha256=digest(root/'dataset.json'),
        template_hashes={g['id']:builder.template_hash(g) for g in data['groups']},
        generation_seeds=data['generation_seeds'],backgrounds=12,examples=96,
        neutral_backgrounds=data['neutral_backgrounds'],interfering_backgrounds=data['interfering_backgrounds']))
    print('ANCHOR_DATA_FROZEN',digest(root/'dataset.json'),'contexts=12 cases=96',flush=True)
    _,_,_,_,runtime,model=model_for(root)
    from run_ppr_distance import score
    from evaluate_ppr_gate_crossover import parameter_digest
    before=parameter_digest(model);prefix=runtime.prefix_digest(model)
    expected=json.loads((parent/'gate.json').read_text())
    if before!=expected['parameter_sha256'] or prefix!=expected['prefix_sha256']:raise ValueError('wrong common model')
    old_group=next(g for g in json.loads((parent/'dataset.json').read_text())['groups'] if g['data_seed']==11001)
    checks={}
    for policy in POLICIES:
        control,handles=attach(model,policy);actual=score(model,control,old_group,0)
        error=None
        if not policy.startswith('anchor_'):
            reference=next(r for r in map(json.loads,(parent/'results'/policy/'scores.jsonl').read_text().splitlines())
                if r['group']==old_group['id'] and r['truth']==0)
            error=max(abs(a-b) for a,b in zip(actual['candidate_logits'],reference['candidate_logits']))
            if error!=0 or actual['answer_nll']!=reference['answer_nll']:raise ValueError('control reproduction failed')
            for a,b in zip(actual['routes'],reference['routes']):
                if a['selected_by_kv_group']!=b['selected_by_kv_group']:raise ValueError('control routes changed')
                if a.get('candidates_by_kv_group')!=b.get('candidates_by_kv_group'):raise ValueError('control candidates changed')
        checks[policy]=dict(max_candidate_logit_error=error,preflight_seconds=actual['instrumented_forward_seconds'])
        for h in handles:h.remove()
        print('ANCHOR_PREFLIGHT',policy,json.dumps(checks[policy]),flush=True)
    if before!=parameter_digest(model) or prefix!=runtime.prefix_digest(model):raise ValueError('preflight mutated model')
    write(root/'gate.json',dict(passed=True,checks=checks,parameter_sha256=before,prefix_sha256=prefix,
        dataset_sha256=digest(root/'dataset.json')))
    print('ANCHOR_GATE_PASSED',flush=True)


def evaluate(root,index):
    policy=POLICIES[index];folder=root/'results'/policy;folder.mkdir(parents=True,exist_ok=False)
    try:
        plan,parent,data,old,runtime,model=model_for(root);control,handles=attach(model,policy)
        from run_ppr_distance import score
        from ppr_fact_diagnostic import summarize_trace
        from evaluate_ppr_gate_crossover import parameter_digest
        import torch
        gate=json.loads((root/'gate.json').read_text());before=parameter_digest(model);prefix=runtime.prefix_digest(model)
        if not gate['passed'] or before!=gate['parameter_sha256'] or prefix!=gate['prefix_sha256']:
            raise ValueError('preflight or shared model gate failed')
        count=0
        with (folder/'scores.jsonl').open('w') as stream:
            for group in data['groups']:
                for truth in range(8):
                    row=score(model,control,group,truth)
                    row.update(policy=policy,interference=group['interference'],fact_trace=summarize_trace(row,group))
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();count+=1
                write(folder/'progress.json',dict(policy=policy,rows=count,group=group['id'],
                    last_instrumented_seconds=row['instrumented_forward_seconds']))
                print('ANCHOR_SCORED',policy,count,'seconds',row['instrumented_forward_seconds'],flush=True)
        if count!=96:raise ValueError('missing anchored cases')
        if before!=parameter_digest(model) or prefix!=runtime.prefix_digest(model):raise ValueError('model/prefix changed')
        write(folder/'complete.json',dict(complete=True,policy=policy,rows=count,parameter_sha256=before,
            prefix_sha256=prefix,scores_sha256=digest(folder/'scores.jsonl'),plan_sha256=digest(root/'plan.json'),
            source_sha256=digest(root/'source-sha256.json'),dataset_sha256=digest(root/'dataset.json'),
            job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name()))
        print('ANCHOR_POLICY_COMPLETE',policy,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(type=type(exc).__name__,message=str(exc),policy=policy));raise


def summarize(rows,old):
    result=old.summarize(rows)
    retained=[];fact_dropped=[]
    for row in rows:
        wanted=set(row['required_blocks'])
        for layer in row['routes'][16:]:
            for selected,pool in zip(layer['selected_by_kv_group'],layer['candidates_by_kv_group']):
                retained.append(selected[0]==pool[0])
                fact_dropped.append(pool[0] in wanted and pool[0] not in selected)
    result.update(rank1_retained_fraction=statistics.mean(retained),rank1_fact_dropped_fraction=statistics.mean(fact_dropped))
    return result


def report(root):
    plan,parent,data,old=verify(root);gate=json.loads((root/'gate.json').read_text());all_rows={};missing=[]
    wanted={(g['id'],t) for g in data['groups'] for t in range(8)}
    for policy in POLICIES:
        folder=root/'results'/policy
        if not (folder/'complete.json').exists():missing.append(policy);continue
        done=json.loads((folder/'complete.json').read_text())
        for k,p in [('scores_sha256',folder/'scores.jsonl'),('plan_sha256',root/'plan.json'),
            ('source_sha256',root/'source-sha256.json'),('dataset_sha256',root/'dataset.json')]:
            if done[k]!=digest(p):raise ValueError('anchored result identity mismatch')
        if any(done[k]!=gate[k] for k in ['parameter_sha256','prefix_sha256']):raise ValueError('wrong model identity')
        rows=[json.loads(s) for s in (folder/'scores.jsonl').read_text().splitlines()]
        if len(rows)!=96 or {(r['group'],r['truth']) for r in rows}!=wanted:raise ValueError('case coverage')
        all_rows[policy]=rows
    if missing:
        write(root/'INCOMPLETE.json',dict(complete=False,missing=missing));raise RuntimeError('missing anchored policies')
    baseline={(r['group'],r['truth']):r for r in all_rows['max_raw_late']}
    for policy,rows in all_rows.items():
        same_norm='max_cosine_late' if 'cosine' in policy else 'max_raw_late'
        norm_rows={(r['group'],r['truth']):r for r in all_rows[same_norm]}
        for row in rows:
            if not math.isfinite(row['answer_nll']) or len(row['routes'])!=24:raise ValueError('invalid forward')
            previous=baseline[(row['group'],row['truth'])]
            if any(a['selected_by_kv_group']!=b['selected_by_kv_group'] for a,b in zip(row['routes'][:16],previous['routes'][:16])):
                raise ValueError('early semantic controls differ')
            if row['routes'][16]['candidates_by_kv_group']!=norm_rows[(row['group'],row['truth'])]['routes'][16]['candidates_by_kv_group']:
                raise ValueError('first active-layer candidate pool differs')
            for layer in row['routes'][16:]:
                for selected,pool in zip(layer['selected_by_kv_group'],layer['candidates_by_kv_group']):
                    if len(selected)!=len(set(selected)) or len(selected)!=2 or len(pool)!=len(set(pool)) or len(pool)!=16:
                        raise ValueError('candidate/attention budget')
                    if any(j<0 or j>=252 for j in pool) or not set(selected)<=set(pool):raise ValueError('noncausal candidate')
                    if policy.startswith(('anchor_','max_')) and selected[0]!=pool[0]:raise ValueError('rank1 not preserved')
                    if policy.startswith('max_') and selected!=pool[:2]:raise ValueError('direct top2 changed')
    results={p:summarize(rows,old) for p,rows in all_rows.items()}
    for policy,rows in all_rows.items():
        results[policy]['by_background']={g['id']:summarize([r for r in rows if r['group']==g['id']],old) for g in data['groups']}
        results[policy]['by_background_type']={name:summarize([r for r in rows if r['interference']==flag],old)
            for name,flag in [('neutral',False),('interfering',True)]}
    contrasts={a+'-minus-'+b:old.contrast(all_rows[a],all_rows[b]) for a,b in [
        ('anchor_raw_late','pair_raw_late'),('anchor_raw_late','max_raw_late'),
        ('anchor_cosine_late','pair_cosine_late'),('anchor_cosine_late','max_cosine_late')]}
    write(root/'REPORT.json',dict(complete=True,results=results,contrasts=contrasts,scope=plan['scope']))
    lines=['# Preserve-rank1 token-max ablation','',plan['scope'],'',
        '| Router | Eight-choice accuracy | Greedy accuracy | Late both-fact access | Rank1 retained | Target NLL |',
        '|---|---:|---:|---:|---:|---:|']
    for policy,x in results.items():
        lines.append(f"| {policy} | {x['choice_accuracy']:.1%} | {x['greedy_accuracy']:.1%} | {x['late_joint_coverage']:.1%} | {x['rank1_retained_fraction']:.1%} | {x['answer_nll']:.4f} |")
    lines+=['','Primary contrast: '+json.dumps(contrasts['anchor_raw_late-minus-pair_raw_late']),
        '', 'The score and its normalization populations are identical to the frozen unrestricted pair implementation; '
        'the anchored argmax is restricted to pairs containing rank1. Candidate pools evolve along each live trajectory. '
        'All policies share early semantic routes and identical candidate pools at the first active layer16. '
        'Twelve fresh backgrounds with eight paired labels each, one checkpoint; exploratory paired-background intervals.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('ANCHOR_REPORT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','evaluate','report'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.action=='prepare':prepare(a.root)
    elif a.action=='evaluate':evaluate(a.root,a.index)
    else:report(a.root)
