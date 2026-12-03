"""Fresh end-to-end late token-max routing with fixed two-block attention."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys

from tokenmax_pair_router import POLICIES,make_controller,install_features
from tokenmax_pair_data import build_dataset


def digest(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def verify(root,need_data=True):
    plan=json.loads((root/'plan.json').read_text())
    if plan['policies']!=list(POLICIES):raise ValueError('policy matrix order changed')
    for name,sha in json.loads((root/'source-sha256.json').read_text()).items():
        if digest(root/'release'/name)!=sha:raise ValueError('pair release changed: '+name)
    parent=Path(plan['parent_root'])
    for name,sha in plan['parent_hashes'].items():
        if digest(parent/name)!=sha:raise ValueError('parent evidence changed: '+name)
    original=Path(plan['original_root'])
    for name,sha in plan['original_hashes'].items():
        if digest(original/name)!=sha:raise ValueError('original evidence changed: '+name)
    if need_data:
        identity=json.loads((root/'dataset-identity.json').read_text())
        if digest(root/'dataset.json')!=identity['file_sha256']:raise ValueError('fresh pair data changed')
        data=json.loads((root/'dataset.json').read_text())
    else:data=None
    return plan,parent,original,data


def base_model(root):
    plan,parent,original,data=verify(root)
    sys.path.insert(0,str(parent/'release/hpc'))
    from run_late_complement import setup_model
    _,_,_,runtime,_,model,_,handles=setup_model(parent,'semantic_all')
    for h in handles:h.remove()
    return plan,parent,data,runtime,model


def attach(model,policy):
    graph=importlib.import_module('virtualsink.attention.temporal_ppr')
    control=make_controller(policy,graph)
    importlib.import_module('virtualsink.uptraining.temporal_ppr').route=control
    return control,install_features(model,control)


def prepare(root):
    plan,parent,original,_=verify(root,False)
    sys.path.insert(0,str(parent/'release/hpc'));sys.path.insert(0,str(original/'release/hpc'))
    import ppr_distance_benchmark as benchmark
    import late_complement_data as builder
    from tokenizers import Tokenizer
    token_path=original/'tokenizer.json'
    if digest(token_path)!=plan['tokenizer_sha256']:raise ValueError('tokenizer changed')
    tokenizer=Tokenizer.from_file(str(token_path))
    excluded=dict(groups=json.loads((parent/'dataset.json').read_text())['groups']+
        json.loads((original/'dataset.json').read_text())['groups'])
    data=build_dataset(lambda t:tokenizer.encode(t,add_special_tokens=False).ids,benchmark,builder,excluded)
    write(root/'dataset.json',data)
    write(root/'dataset-identity.json',dict(file_sha256=digest(root/'dataset.json'),
        template_hashes={g['id']:builder.template_hash(g) for g in data['groups']},
        generation_seeds=data['generation_seeds'],backgrounds=12,examples=96,
        neutral_backgrounds=data['neutral_backgrounds'],interfering_backgrounds=data['interfering_backgrounds']))
    print('PAIR_DATA_FROZEN',digest(root/'dataset.json'),'contexts=12 cases=96',flush=True)
    _,_,_,runtime,model=base_model(root)
    from run_ppr_distance import score
    from evaluate_ppr_gate_crossover import parameter_digest
    before=parameter_digest(model);prefix=runtime.prefix_digest(model)
    expected_model=json.loads((parent/'gate.json').read_text())['checks']['semantic_all']
    if before!=expected_model['parameter_sha256'] or prefix!=expected_model['prefix_sha256']:
        raise ValueError('wrong shared checkpoint/prefix')
    old_group=next(g for g in json.loads((parent/'dataset.json').read_text())['groups'] if g['data_seed']==4101)
    checks={}
    for policy,reference in [('semantic_mean_all','semantic_all'),('ppr_late','ppr_late'),
                             ('pair_raw_late',None),('pair_cosine_late',None)]:
        control,handles=attach(model,policy)
        actual=score(model,control,old_group,0)
        error=None
        if reference:
            old=next(r for r in map(json.loads,(parent/'results'/reference/'scores.jsonl').read_text().splitlines())
                if r['group']==old_group['id'] and r['truth']==0)
            error=max(abs(a-b) for a,b in zip(actual['candidate_logits'],old['candidate_logits']))
            if error!=0 or actual['answer_nll']!=old['answer_nll']:raise ValueError('feature instrumentation changed baseline')
            if any(a['selected_by_kv_group']!=b['selected_by_kv_group'] for a,b in zip(actual['routes'],old['routes'])):
                raise ValueError('baseline routes changed')
        checks[policy]=dict(max_candidate_logit_error=error,
            preflight_instrumented_seconds=actual['instrumented_forward_seconds'])
        for h in handles:h.remove()
        print('PAIR_PREFLIGHT',policy,json.dumps(checks[policy]),flush=True)
    if before!=parameter_digest(model) or prefix!=runtime.prefix_digest(model):raise ValueError('preflight mutated model')
    write(root/'gate.json',dict(passed=True,checks=checks,parameter_sha256=before,
        prefix_sha256=prefix,dataset_sha256=digest(root/'dataset.json')))
    print('PAIR_GATE_PASSED',flush=True)


def evaluate(root,index):
    policy=POLICIES[index];folder=root/'results'/policy;folder.mkdir(parents=True,exist_ok=False)
    try:
        plan,parent,data,runtime,model=base_model(root);control,handles=attach(model,policy)
        from run_ppr_distance import score
        from ppr_fact_diagnostic import summarize_trace
        from evaluate_ppr_gate_crossover import parameter_digest
        import torch
        gate=json.loads((root/'gate.json').read_text())
        before=parameter_digest(model);prefix=runtime.prefix_digest(model)
        if not gate['passed'] or before!=gate['parameter_sha256'] or prefix!=gate['prefix_sha256']:
            raise ValueError('gate or model identity failed')
        count=0
        with (folder/'scores.jsonl').open('w') as stream:
            for group in data['groups']:
                for truth in range(8):
                    row=score(model,control,group,truth)
                    row.update(policy=policy,interference=group['interference'],fact_trace=summarize_trace(row,group))
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();count+=1
                write(folder/'progress.json',dict(policy=policy,rows=count,group=group['id'],
                    last_instrumented_seconds=row['instrumented_forward_seconds']))
                print('PAIR_SCORED',policy,count,'seconds',row['instrumented_forward_seconds'],flush=True)
        if count!=96:raise ValueError('missing pair cases')
        if before!=parameter_digest(model) or prefix!=runtime.prefix_digest(model):raise ValueError('model/prefix changed')
        write(folder/'complete.json',dict(complete=True,policy=policy,rows=count,
            parameter_sha256=before,prefix_sha256=prefix,scores_sha256=digest(folder/'scores.jsonl'),
            plan_sha256=digest(root/'plan.json'),source_sha256=digest(root/'source-sha256.json'),
            dataset_sha256=digest(root/'dataset.json'),job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name()))
        print('PAIR_POLICY_COMPLETE',policy,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(type=type(exc).__name__,message=str(exc),policy=policy));raise


def summarize(rows):
    output=dict(examples=len(rows),backgrounds=len({r['group'] for r in rows}),
        choice_accuracy=statistics.mean(r['choice_correct'] for r in rows),
        greedy_accuracy=statistics.mean(r['greedy_correct'] for r in rows),
        answer_nll=statistics.mean(r['answer_nll'] for r in rows),
        choice_nll=statistics.mean(r['choice_nll'] for r in rows),
        late_joint_coverage=statistics.mean(l['both_fraction'] for r in rows for l in r['fact_trace']['layers'][16:]),
        late_fact_recall=statistics.mean(r['mean_group_recall'] for row in rows for r in row['routes'][16:]))
    pools=[layer['candidate_joint_fraction'] for r in rows for layer in r['routes'][16:] if 'candidate_joint_fraction' in layer]
    output['late_candidate_joint_coverage']=statistics.mean(pools) if pools else None
    return output


def contrast(left,right):
    deltas={}
    for group in sorted({r['group'] for r in left}):
        deltas[group]=statistics.mean(r['choice_correct'] for r in left if r['group']==group)-statistics.mean(r['choice_correct'] for r in right if r['group']==group)
    values=list(deltas.values());rng=random.Random(20261106)
    samples=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(10000))
    return dict(accuracy_delta=statistics.mean(values),by_background=deltas,
        exploratory_paired_background_interval95=[samples[249],samples[9749]])


def report(root):
    plan,parent,original,data=verify(root);gate=json.loads((root/'gate.json').read_text());all_rows={};missing=[]
    wanted={(g['id'],i) for g in data['groups'] for i in range(8)}
    for policy in POLICIES:
        folder=root/'results'/policy
        if not (folder/'complete.json').exists():missing.append(policy);continue
        done=json.loads((folder/'complete.json').read_text())
        for key,path in [('scores_sha256',folder/'scores.jsonl'),('plan_sha256',root/'plan.json'),
            ('source_sha256',root/'source-sha256.json'),('dataset_sha256',root/'dataset.json')]:
            if done[key]!=digest(path):raise ValueError('pair result identity mismatch')
        if any(done[k]!=gate[k] for k in ['parameter_sha256','prefix_sha256']):raise ValueError('shared model differs')
        rows=[json.loads(s) for s in (folder/'scores.jsonl').read_text().splitlines()]
        if len(rows)!=96 or {(r['group'],r['truth']) for r in rows}!=wanted:raise ValueError('background/label coverage')
        if any(not math.isfinite(r['answer_nll']) or len(r['routes'])!=24 for r in rows):raise ValueError('invalid forward')
        all_rows[policy]=rows
    if missing:
        write(root/'INCOMPLETE.json',dict(complete=False,missing=missing));raise RuntimeError('missing pair policies')
    baseline={(r['group'],r['truth']):r for r in all_rows['semantic_mean_all']}
    for policy,rows in all_rows.items():
        for row in rows:
            old=baseline[(row['group'],row['truth'])]
            if any(a['selected_by_kv_group']!=b['selected_by_kv_group'] for a,b in zip(row['routes'][:16],old['routes'][:16])):
                raise ValueError('early semantic controls differ')
            required=set(row['required_blocks'])
            for layer in row['routes'][16:]:
                for selected in layer['selected_by_kv_group']:
                    if len(selected)!=len(set(selected)) or len(selected)!=2 or any(j<0 or j>=252 for j in selected):
                        raise ValueError('invalid two-block attention budget')
                if 'candidates_by_kv_group' in layer:
                    for pool,selected in zip(layer['candidates_by_kv_group'],layer['selected_by_kv_group']):
                        if len(pool)!=len(set(pool)) or len(pool)!=16 or any(j<0 or j>=252 for j in pool):raise ValueError('invalid candidate pool')
                        if policy!='oracle_raw_late' and not set(selected)<=set(pool):raise ValueError('pool escaped')
                        if policy=='candidate_oracle_raw_late' and required&set(selected)!=required&set(pool):
                            raise ValueError('candidate oracle failed to select available facts')
                if policy=='oracle_raw_late' and any(not required<=set(z) for z in layer['selected_by_kv_group']):
                    raise ValueError('unrestricted oracle missed a fact')
    results={p:summarize(rows) for p,rows in all_rows.items()}
    for policy,rows in all_rows.items():
        results[policy]['by_background']={g['id']:summarize([r for r in rows if r['group']==g['id']]) for g in data['groups']}
        results[policy]['by_background_type']={name:summarize([r for r in rows if r['interference']==flag])
            for name,flag in [('neutral',False),('interfering',True)]}
    contrasts={a+'-minus-'+b:contrast(all_rows[a],all_rows[b]) for a,b in [
        ('pair_raw_late','max_raw_late'),('pair_cosine_late','max_cosine_late'),
        ('max_raw_late','semantic_mean_all'),('max_cosine_late','semantic_mean_all')]}
    write(root/'REPORT.json',dict(complete=True,results=results,contrasts=contrasts,scope=plan['scope']))
    lines=['# Fresh token-max candidate pair routing','',plan['scope'],'',
        '| Router | Eight-choice accuracy | Greedy accuracy | Late both-fact access | Both facts in candidates | Target NLL |',
        '|---|---:|---:|---:|---:|---:|']
    for p,x in results.items():
        candidates='n/a' if x['late_candidate_joint_coverage'] is None else f"{x['late_candidate_joint_coverage']:.1%}"
        lines.append(f"| {p} | {x['choice_accuracy']:.1%} | {x['greedy_accuracy']:.1%} | {x['late_joint_coverage']:.1%} | {candidates} | {x['answer_nll']:.4f} |")
    lines+=['','Primary paired contrast: '+json.dumps(contrasts['pair_raw_late-minus-max_raw_late']),
        '', 'Candidate coverage is measured along each live policy trajectory. '
        'Both oracle controls use the raw candidate scorer on non-scored query blocks. '
        'All twelve fresh backgrounds and all eight labels remain included. '
        'Bootstrap resamples whole paired backgrounds; multiple contrasts are exploratory. '
        'One shared frozen checkpoint; no serving-speed or bounded-memory claim.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('PAIR_REPORT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','evaluate','report'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.action=='prepare':prepare(a.root)
    elif a.action=='evaluate':evaluate(a.root,a.index)
    else:report(a.root)
