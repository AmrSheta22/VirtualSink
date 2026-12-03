"""Frozen fresh-background test of autonomous late-layer complementary routing."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys

from late_complement_router import POLICIES,install_query_capture,make_controller
from late_complement_data import build_fresh,template_hash
from ppr_fact_diagnostic import digest,summarize_trace


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def verify(root,dataset_required=True):
    plan=json.loads((root/'plan.json').read_text())
    for name,expected in json.loads((root/'source-sha256.json').read_text()).items():
        if digest(root/'release'/name)!=expected:raise ValueError('new release changed: '+name)
    parent=Path(plan['parent_root'])
    for name,expected in plan['parent_hashes'].items():
        if digest(parent/name)!=expected:raise ValueError('parent evidence changed: '+name)
    if dataset_required:
        identity=json.loads((root/'dataset-identity.json').read_text())
        if digest(root/'dataset.json')!=identity['file_sha256']:raise ValueError('fresh dataset changed')
        dataset=json.loads((root/'dataset.json').read_text())
    else:dataset=None
    return plan,parent,dataset


def setup_model(root,policy):
    plan,parent,dataset=verify(root)
    sys.path.insert(0,str(parent/'release/hpc'))
    from run_ppr_distance import model_for
    base='swa192' if policy=='swa192' else 'ppr_dyadic_k8' if policy=='ppr_all' else 'semantic'
    _,source,runtime,old_data,model,_=model_for(parent,base)
    graph=importlib.import_module('virtualsink.attention.temporal_ppr')
    controller=make_controller(policy,graph)
    importlib.import_module('virtualsink.uptraining.temporal_ppr').route=controller
    handles=install_query_capture(model,controller)
    return plan,parent,dataset,runtime,old_data,model,controller,handles


def prepare(root):
    plan,parent,_=verify(root,False)
    sys.path.insert(0,str(parent/'release/hpc'))
    from tokenizers import Tokenizer
    import ppr_distance_benchmark as benchmark
    path=parent/'tokenizer.json'
    if digest(path)!=plan['tokenizer_sha256']:raise ValueError('wrong pinned tokenizer')
    tokenizer=Tokenizer.from_file(str(path));old=json.loads((parent/'dataset.json').read_text())
    dataset=build_fresh(lambda t:tokenizer.encode(t,add_special_tokens=False).ids,benchmark,old)
    write(root/'dataset.json',dataset)
    write(root/'dataset-identity.json',dict(file_sha256=digest(root/'dataset.json'),
        template_hashes={g['id']:template_hash(g) for g in dataset['groups']},backgrounds=12,examples=96,
        seeds=dataset['generation_seeds'],neutral_backgrounds=dataset['neutral_backgrounds'],
        interfering_backgrounds=dataset['interfering_backgrounds'],plan_sha256=digest(root/'plan.json')))
    print('FRESH_DATASET_FROZEN',digest(root/'dataset.json'),'backgrounds=12 examples=96',flush=True)
    # Compare new instrumentation to old 8K scored rows without touching fresh outcomes.
    from run_ppr_distance import score
    from evaluate_ppr_gate_crossover import parameter_digest
    import torch
    checks={};gate=json.loads((parent/'gate.json').read_text())
    for policy,base in [('semantic_all','semantic'),('ppr_all','ppr_dyadic_k8')]:
        _,_,_,runtime,old_data,model,controller,handles=setup_model(root,policy)
        group=next(g for g in old_data['groups'] if g['primary'] and g['hops']==2
            and g['requested_distance']==6144 and g['data_seed']==1729)
        expected=next(json.loads(s) for s in (parent/'results'/base/'scores.jsonl').read_text().splitlines()
            if json.loads(s)['group']==group['id'] and json.loads(s)['truth']==0)
        before=parameter_digest(model);prefix=runtime.prefix_digest(model)
        actual=score(model,controller,group,0)
        error=max(abs(a-b) for a,b in zip(actual['candidate_logits'],expected['candidate_logits']))
        if error!=0 or actual['answer_nll']!=expected['answer_nll']:raise ValueError('instrumented baseline not exact')
        if any(a['selected_by_kv_group']!=b['selected_by_kv_group'] for a,b in zip(actual['routes'],expected['routes'])):
            raise ValueError('instrumentation changed baseline routes')
        if before!=parameter_digest(model) or before!=gate['parameter_sha256']:
            raise ValueError('wrong/mutated frozen weights')
        if prefix!=runtime.prefix_digest(model) or prefix!=gate['prefix_sha256']:raise ValueError('frozen KV changed')
        checks[policy]=dict(max_logit_error=error,parameter_sha256=before,prefix_sha256=prefix)
        for h in handles:h.remove()
        del model,controller,handles;torch.cuda.empty_cache()
        print('BASELINE_CAPTURE_EXACT',policy,flush=True)
    write(root/'gate.json',dict(passed=True,checks=checks,dataset_sha256=digest(root/'dataset.json')))
    print('FRESH_PREPARATION_COMPLETE',flush=True)


def evaluate(root,index):
    policy=POLICIES[index];folder=root/'results'/policy;folder.mkdir(parents=True,exist_ok=False)
    try:
        plan,parent,dataset,runtime,_,model,controller,handles=setup_model(root,policy)
        from run_ppr_distance import score
        from evaluate_ppr_gate_crossover import parameter_digest
        import torch
        gate=json.loads((root/'gate.json').read_text())
        if not gate['passed']:raise ValueError('preparation gate failed')
        before=parameter_digest(model);prefix=runtime.prefix_digest(model)
        expected=gate['checks']['semantic_all']
        if before!=expected['parameter_sha256'] or prefix!=expected['prefix_sha256']:
            raise ValueError('model/prefix identity mismatch')
        rows=[]
        with (folder/'scores.jsonl').open('w') as stream:
            for group in dataset['groups']:
                for truth in range(8):
                    row=score(model,controller,group,truth)
                    row.update(policy=policy,interference=group['interference'],fact_trace=summarize_trace(row,group))
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();rows.append(row)
                write(folder/'progress.json',dict(policy=policy,rows=len(rows),group=group['id']))
                print('FRESH_SCORED',policy,len(rows),'seconds',row['instrumented_forward_seconds'],flush=True)
        if len(rows)!=96:raise ValueError('missing fresh examples')
        if before!=parameter_digest(model) or prefix!=runtime.prefix_digest(model):raise ValueError('model/prefix mutated')
        write(folder/'complete.json',dict(complete=True,policy=policy,rows=len(rows),
            scores_sha256=digest(folder/'scores.jsonl'),parameter_sha256=before,prefix_sha256=prefix,
            plan_sha256=digest(root/'plan.json'),source_sha256=digest(root/'source-sha256.json'),
            dataset_sha256=digest(root/'dataset.json'),job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name()))
        print('FRESH_POLICY_COMPLETE',policy,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(policy=policy,type=type(exc).__name__,message=str(exc)));raise


def summarize(rows):
    def margin(r):return r['candidate_logits'][r['truth']]-max(v for i,v in enumerate(r['candidate_logits']) if i!=r['truth'])
    return dict(examples=len(rows),backgrounds=len({r['group'] for r in rows}),
        choice_accuracy=statistics.mean(r['choice_correct'] for r in rows),
        greedy_accuracy=statistics.mean(r['greedy_correct'] for r in rows),
        answer_nll=statistics.mean(r['answer_nll'] for r in rows),
        choice_nll=statistics.mean(r['choice_nll'] for r in rows),
        target_margin=statistics.mean(margin(r) for r in rows),
        late_joint_group_coverage=statistics.mean(l['both_fraction'] for r in rows for l in r['fact_trace']['layers'][16:]),
        any_late_joint_coverage=statistics.mean(any(l['both_fraction']>0 for l in r['fact_trace']['layers'][16:]) for r in rows),
        late_relation_coverage=statistics.mean(l['relation_fraction'] for r in rows for l in r['fact_trace']['layers'][16:]),
        late_value_coverage=statistics.mean(l['value_fraction'] for r in rows for l in r['fact_trace']['layers'][16:]))


def paired_bootstrap(left,right):
    groups=sorted({r['group'] for r in left});deltas=[]
    for group in groups:
        a=[r for r in left if r['group']==group];b=[r for r in right if r['group']==group]
        deltas.append(statistics.mean(r['choice_correct'] for r in a)-statistics.mean(r['choice_correct'] for r in b))
    rng=random.Random(20261106)
    draws=sorted(statistics.mean(rng.choices(deltas,k=len(deltas))) for _ in range(10000))
    return dict(accuracy_delta=statistics.mean(deltas),background_deltas=dict(zip(groups,deltas)),
        exploratory_background_bootstrap_interval95=[draws[249],draws[9749]],
        note='Resample whole paired backgrounds with all eight labels retained. One checkpoint; exploratory multiple contrasts, no familywise significance claim.')


def report(root):
    plan,parent,dataset=verify(root);all_rows={};missing=[]
    gate=json.loads((root/'gate.json').read_text())['checks']['semantic_all']
    expected={(g['id'],truth) for g in dataset['groups'] for truth in range(8)}
    for policy in POLICIES:
        folder=root/'results'/policy
        if not (folder/'complete.json').exists():missing.append(policy);continue
        done=json.loads((folder/'complete.json').read_text())
        for key,path in [('scores_sha256',folder/'scores.jsonl'),('dataset_sha256',root/'dataset.json'),
            ('plan_sha256',root/'plan.json'),('source_sha256',root/'source-sha256.json')]:
            if done[key]!=digest(path):raise ValueError('identity mismatch: '+policy)
        if any(done[key]!=gate[key] for key in ['parameter_sha256','prefix_sha256']):raise ValueError('wrong common model')
        rows=[json.loads(s) for s in (folder/'scores.jsonl').read_text().splitlines()]
        if len(rows)!=96 or {(r['group'],r['truth']) for r in rows}!=expected:raise ValueError('condition/label coverage')
        if any(not math.isfinite(r['answer_nll']) or len(r['routes'])!=24 for r in rows):raise ValueError('invalid forward')
        all_rows[policy]=rows
    if missing:
        write(root/'INCOMPLETE.json',dict(complete=False,missing=missing));raise RuntimeError('missing fresh policies')
    baseline={(r['group'],r['truth']):r for r in all_rows['semantic_all']}
    for policy in ['ppr_late','diverse_late','bridge_late','complement_late','oracle_late']:
        for row in all_rows[policy]:
            old=baseline[(row['group'],row['truth'])]
            if any(a['selected_by_kv_group']!=b['selected_by_kv_group'] for a,b in zip(row['routes'][:16],old['routes'][:16])):
                raise ValueError('early-layer control differs: '+policy)
            if policy=='oracle_late' and any(l['both_fraction']!=1 for l in row['fact_trace']['layers'][16:]):
                raise ValueError('late oracle missed a fact')
    for group in dataset['groups']:
        values=[r for r in all_rows['swa192'] if r['group']==group['id']]
        if any(r['candidate_logits']!=values[0]['candidate_logits'] for r in values[1:]):
            raise ValueError('SWA dependence beyond full receptive field')
    results={}
    for policy,rows in all_rows.items():
        results[policy]=summarize(rows)
        results[policy]['by_background']={g['id']:summarize([r for r in rows if r['group']==g['id']]) for g in dataset['groups']}
        results[policy]['by_background_type']={name:summarize([r for r in rows if r['interference']==flag])
            for name,flag in [('neutral',False),('interfering',True)]}
    contrasts={f'complement_late-minus-{base}':paired_bootstrap(all_rows['complement_late'],all_rows[base])
        for base in ['semantic_all','ppr_late','bridge_late','diverse_late']}
    write(root/'REPORT.json',dict(complete=True,results=results,contrasts=contrasts,scope=plan['scope'],
        fresh_oracle_policy='All 12 backgrounds retained regardless of oracle accuracy; oracle performance is a capability reference, not an inclusion filter.'))
    lines=['# Fresh-background late-layer complementary routing','',plan['scope'],'',
        '| Router | Eight-choice accuracy | Greedy accuracy | Late both-fact group coverage | Target NLL |',
        '|---|---:|---:|---:|---:|']
    for policy,x in results.items():
        lines.append(f"| {policy} | {x['choice_accuracy']:.1%} | {x['greedy_accuracy']:.1%} | {x['late_joint_group_coverage']:.1%} | {x['answer_nll']:.4f} |")
    lines+=['','Primary paired contrast: '+json.dumps(contrasts['complement_late-minus-semantic_all']),
        '', 'Eight labels share each of 12 fresh generated backgrounds. These are the same task template and one trained checkpoint. '
        'Late arms share semantic routes through layer15, then switch at16. Oracle evidence is supplied only to the scored block; '
        'autonomous policies apply to every block and receive no evidence metadata. Full KV stays resident and instrumentation adds overhead.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('FRESH_REPORT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','evaluate','report'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.action=='prepare':prepare(a.root)
    elif a.action=='evaluate':evaluate(a.root,a.index)
    else:report(a.root)
