"""Slurm-only long-distance router comparison with one shared fixed checkpoint."""
import argparse
from dataclasses import replace
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import urllib.request

import torch

from evaluate_ppr_gate_crossover import import_original,load_adapter,parameter_digest,sha256,validate_scores,write
from ppr_distance_benchmark import build_dataset,materialize,payload_hash,validate_dataset
from ppr_distance_router import POLICIES,RouteIntervention,graph_distance


def verify(root,require_dataset=True):
    plan=json.loads((root/'plan.json').read_text())
    for name,digest in json.loads((root/'source-sha256.json').read_text()).items():
        if sha256(root/'release'/name)!=digest:raise ValueError('experiment source changed: '+name)
    source=Path(plan['source_root'])
    for name,digest in plan['original_root_hashes'].items():
        if sha256(source/name)!=digest:raise ValueError('original experiment changed: '+name)
    checkpoint=source/plan['checkpoint_directory']
    for name,digest in plan['checkpoint_hashes'].items():
        if sha256(checkpoint/name)!=digest:raise ValueError('common checkpoint changed: '+name)
    runtime=import_original(source);runtime.verify(source)
    if require_dataset:
        identity=json.loads((root/'dataset-identity.json').read_text())
        if sha256(root/'dataset.json')!=identity['file_sha256']:raise ValueError('dataset file changed')
        dataset=json.loads((root/'dataset.json').read_text())
        if payload_hash(dataset)!=identity['payload_sha256']:raise ValueError('dataset payload changed')
    else:dataset=None
    return plan,source,runtime,dataset


def model_for(root,policy):
    plan,source,runtime,dataset=verify(root)
    runtime.setup(1729)
    cfg=runtime.RouterConfig(block_size=32,window=192 if policy=='swa192' else 128,
        remote_blocks=2,steps=8,alpha=.15,semantic_mix=.5,gate='none',backend='triton',
        method='swa' if policy=='swa192' else 'ppr')
    model=runtime.configure(runtime.load_native(source/'assets/model',32).cuda(),source,cfg)
    state=torch.load(source/plan['checkpoint_directory']/'adapter.pt',map_location='cpu')
    load_adapter(model,state,runtime.parameter_groups);del state
    routing=importlib.import_module('virtualsink.uptraining.temporal_ppr')
    graph=importlib.import_module('virtualsink.attention.temporal_ppr')
    intervention=RouteIntervention(policy,graph);routing.route=intervention
    return plan,source,runtime,dataset,model,intervention


def prepare(root):
    plan,source,runtime,_=verify(root,False)
    path=root/'tokenizer.json'
    if not path.exists():
        url='https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/'+plan['model_revision']+'/tokenizer.json?download=true'
        with urllib.request.urlopen(url,timeout=60) as response:path.write_bytes(response.read())
    if sha256(path)!=plan['tokenizer_sha256']:raise ValueError('tokenizer differs from pinned original')
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(path))
    dataset=build_dataset(lambda text:tokenizer.encode(text,add_special_tokens=False).ids)
    write(root/'dataset.json',dataset)
    write(root/'dataset-identity.json',dict(file_sha256=sha256(root/'dataset.json'),
        payload_sha256=payload_hash(dataset),tokenizer_sha256=sha256(path),plan_sha256=sha256(root/'plan.json'),
        primary_groups=24,alignment_stress_groups=6,primary_examples=192,alignment_stress_examples=48))
    print('DATASET_FROZEN',sha256(root/'dataset.json'),'primary=192 stress=48',flush=True)
    # Check the interception against the original semantic path on a small
    # real-model forward before launching long examples.
    runtime.setup(1729)
    old=json.loads((source/plan['checkpoint_directory']/'complete.json').read_text())
    cfg=runtime.RouterConfig(**old['identity']['case']['router'],backend='triton')
    model=runtime.configure(runtime.load_native(source/'assets/model',32).cuda(),source,cfg)
    load_adapter(model,torch.load(source/plan['checkpoint_directory']/'adapter.pt',map_location='cpu'),runtime.parameter_groups)
    data=runtime.data_sets(source,json.loads((source/'plan.json').read_text()))
    reproduction={}
    for split,count,old_key in [('validation',4,'final_validation'),('test',8,'test')]:
        scores=runtime.evaluate(model,data[split],count,32)
        reproduction[split]=validate_scores(scores,old[old_key],1e-6)
    runtime.install_temporal_ppr(model,replace(cfg,method='semantic',window=128,gate='none'))
    ids=data['validation'][0][None].cuda()
    with torch.no_grad():expected=model.model(ids).last_hidden_state
    routing=importlib.import_module('virtualsink.uptraining.temporal_ppr')
    graph=importlib.import_module('virtualsink.attention.temporal_ppr')
    hook=RouteIntervention('semantic',graph);hook.begin(dict(query_block=15,evidence=[dict(block=0)],base_group='parity'))
    routing.route=hook
    with torch.no_grad():actual=model.model(ids).last_hidden_state
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    write(root/'gate.json',dict(passed=True,max_hidden_error=(actual-expected).abs().max().item(),
        checkpoint_reproduction_max_ce_error=reproduction,
        parameter_sha256=parameter_digest(model),prefix_sha256=runtime.prefix_digest(model),
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),dataset_sha256=sha256(root/'dataset.json')))
    print('INTERCEPTION_GATE_PASSED',flush=True)


@torch.no_grad()
def score(model,hook,group,truth,control='retrieval'):
    ids=materialize(group,truth,control);hook.begin(group)
    tokens=torch.tensor(ids,device='cuda',dtype=torch.long)[None]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    hidden=model.model(tokens).last_hidden_state[0,-1]
    logits=model.lm_head(hidden).float()
    candidates=torch.tensor(group['candidates'],device='cuda')
    selected=logits.index_select(0,candidates)
    target=group['candidates'][truth]
    choice=int(selected.argmax());greedy=int(logits.argmax())
    nll=float(logits.logsumexp(0)-logits[target]);choice_nll=float(selected.logsumexp(0)-selected[truth])
    torch.cuda.synchronize();elapsed=time.monotonic()-start
    if not math.isfinite(nll) or len(hook.records)!=len(model.model.layers):raise ValueError('invalid forward/route records')
    required={s['block'] for s in group['evidence']}
    all_hits=set(j for row in hook.records for j in row['union_hits'])
    return dict(group=group['id'],base_group=group['base_group'],data_seed=group['data_seed'],
        nominal_context=group['nominal_context'],input_tokens=len(ids),hops=group['hops'],
        alignment=group['alignment'],primary=group['primary'],control=control,truth=truth,
        predicted_choice=choice,choice_correct=choice==truth,greedy_correct=greedy==target,
        predicted_vocab_token=greedy,answer_nll=nll,choice_nll=choice_nll,
        candidate_logits=selected.cpu().tolist(),
        requested_distance=group['requested_distance'],actual_label_distance=group['actual_label_distance'],
        required_blocks=sorted(required),last_layer_recall=hook.records[-1]['mean_group_recall'],
        mean_layer_recall=statistics.mean(x['mean_group_recall'] for x in hook.records),
        any_layer_union_recall=len(all_hits)/len(required),routes=hook.records,
        local_k8_reachable=[graph_distance(group['query_block'],j,dyadic=False)<=8 for j in sorted(required)],
        dyadic_k1_reachable=[graph_distance(group['query_block'],j,dyadic=True)<=1 for j in sorted(required)],
        instrumented_forward_seconds=elapsed,peak_allocated_bytes=torch.cuda.max_memory_allocated())


def qualify(root):
    # Each process loads the same common weights. No model-specific task tuning.
    rows=[];checks={}
    for control,policy in [('repeat_near','swa192'),('retrieval','oracle'),('missing','oracle')]:
        plan,source,runtime,dataset,model,hook=model_for(root,policy)
        groups=[g for g in dataset['groups'] if g['primary'] and g['data_seed']==1729
                and g['nominal_context']==8192 and g['requested_distance']==6144]
        if control=='missing':groups=[g for g in dataset['groups'] if g['primary']]
        before=parameter_digest(model);prefix_before=runtime.prefix_digest(model)
        for group in groups:
            truths=range(8) if control!='missing' else [0]
            for truth in truths:
                row=score(model,hook,group,truth,control)
                if control=='missing':
                    # One identical prompt per group, evaluated against eight
                    # counterfactual truths. Do not count eight model forwards.
                    row['balanced_missing_accuracy']=1/8
                rows.append(row)
            write(root/'qualification-progress.json',dict(control=control,group=group['id'],rows=len(rows)))
            print('QUALIFICATION',control,group['id'],'rows',len(rows),flush=True)
        if parameter_digest(model)!=before or runtime.prefix_digest(model)!=prefix_before:
            raise ValueError('qualification changed weights or frozen KV')
        checks[control]=dict(parameter_sha256=before,prefix_sha256=runtime.prefix_digest(model))
        # Remove the route hook before dropping this model; the next model
        # creates a new controller around the untouched original graph route.
        del model,hook;torch.cuda.empty_cache()
    competence={}
    for hops in [1,2]:
        near=[r for r in rows if r['control']=='repeat_near' and r['hops']==hops]
        oracle=[r for r in rows if r['control']=='retrieval' and r['hops']==hops]
        a=statistics.mean(r['choice_correct'] for r in near);b=statistics.mean(r['choice_correct'] for r in oracle)
        competence[str(hops)]=dict(near_accuracy=a,oracle_accuracy=b,
            qualified_for_answer_comparison=a>=.75 and b>=.5)
    if len({c['parameter_sha256'] for c in checks.values()})!=1:raise ValueError('qualification checkpoint mismatch')
    write(root/'qualification.json',dict(complete=True,rows=rows,checks=checks,competence=competence,
        policy='Failed task competence is a scientific outcome, not a dropped row. All routing arms still run; answer-accuracy claims for unqualified tasks are prohibited.'))
    print('QUALIFICATION_COMPLETE',json.dumps(competence),flush=True)


def evaluate(root,index):
    policy=POLICIES[index]
    plan,source,runtime,dataset,model,hook=model_for(root,policy)
    if not json.loads((root/'gate.json').read_text())['passed']:raise ValueError('interception gate failed')
    folder=root/'results'/policy;folder.mkdir(parents=True,exist_ok=False)
    try:
        before=parameter_digest(model);prefix=runtime.prefix_digest(model)
        qualification=json.loads((root/'qualification.json').read_text())
        if before!=qualification['checks']['retrieval']['parameter_sha256']:raise ValueError('different common weights')
        rows=0
        with (folder/'scores.jsonl').open('w') as stream:
            for group in dataset['groups']:
                for truth in range(8):
                    row=score(model,hook,group,truth);row['policy']=policy
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();rows+=1
                write(folder/'progress.json',dict(groups=rows//8,rows=rows,last_group=group['id']))
                print('EVALUATED',policy,rows,group['id'],row['instrumented_forward_seconds'],flush=True)
        if rows!=240:raise ValueError('incomplete label/group coverage')
        if before!=parameter_digest(model) or prefix!=runtime.prefix_digest(model):raise ValueError('evaluation mutated weights')
        write(folder/'complete.json',dict(complete=True,policy=policy,rows=rows,
            parameter_sha256=before,prefix_sha256=prefix,plan_sha256=sha256(root/'plan.json'),
            source_sha256=sha256(root/'source-sha256.json'),dataset_sha256=sha256(root/'dataset.json'),
            scores_sha256=sha256(folder/'scores.jsonl'),job=os.environ['SLURM_JOB_ID'],
            gpu=torch.cuda.get_device_name(),scope=plan['scope']))
        print('POLICY_COMPLETE',policy,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(policy=policy,type=type(exc).__name__,message=str(exc)));raise


def summarize(rows):
    return dict(examples=len(rows),choice_accuracy=statistics.mean(r['choice_correct'] for r in rows),
        greedy_accuracy=statistics.mean(r['greedy_correct'] for r in rows),
        answer_nll=statistics.mean(r['answer_nll'] for r in rows),
        last_layer_group_recall_at2=statistics.mean(r['last_layer_recall'] for r in rows),
        mean_layer_group_recall_at2=statistics.mean(r['mean_layer_recall'] for r in rows),
        any_layer_union_recall=statistics.mean(r['any_layer_union_recall'] for r in rows),
        median_instrumented_forward_seconds=statistics.median(r['instrumented_forward_seconds'] for r in rows))


def report(root):
    plan,source,runtime,dataset=verify(root)
    qualification=json.loads((root/'qualification.json').read_text())
    if any(r['balanced_missing_accuracy']!=.125 for r in qualification['rows'] if r['control']=='missing'):
        raise ValueError('missing-answer counterfactual balance failed')
    results={};missing=[]
    for policy in POLICIES:
        folder=root/'results'/policy
        if not (folder/'complete.json').exists():missing.append(policy);continue
        done=json.loads((folder/'complete.json').read_text())
        if done['scores_sha256']!=sha256(folder/'scores.jsonl'):raise ValueError('score evidence changed')
        for key,name in [('plan_sha256','plan.json'),('source_sha256','source-sha256.json'),('dataset_sha256','dataset.json')]:
            if done[key]!=sha256(root/name):raise ValueError('identity mismatch')
        if done['parameter_sha256']!=qualification['checks']['retrieval']['parameter_sha256']:
            raise ValueError('weights differ between routers')
        rows=[json.loads(x) for x in (folder/'scores.jsonl').read_text().splitlines()]
        if len(rows)!=240 or len({(r['group'],r['truth']) for r in rows})!=240:raise ValueError('score coverage')
        if any(not math.isfinite(r['answer_nll']) for r in rows):raise ValueError('nonfinite answer loss')
        by_condition={}
        for n,d in [(4096,256),(4096,2048),(8192,2048),(8192,6144)]:
            for hops in [1,2]:
                subset=[r for r in rows if r['primary'] and r['nominal_context']==n and r['requested_distance']==d and r['hops']==hops]
                if len(subset)!=24:raise ValueError('condition coverage')
                by_condition[f'n{n}-d{d}-hop{hops}']=summarize(subset)
        results[policy]=dict(primary=summarize([r for r in rows if r['primary']]),
            alignment_stress=summarize([r for r in rows if not r['primary']]),by_condition=by_condition)
        if policy=='oracle' and any(r['last_layer_recall']!=1 for r in rows):raise ValueError('oracle routing failed')
        if policy=='swa192':
            far=[r for r in rows if r['primary'] and r['requested_distance']==6144]
            for group in {r['group'] for r in far}:
                values=[r for r in far if r['group']==group]
                if any(r['candidate_logits']!=values[0]['candidate_logits'] for r in values[1:]):
                    raise ValueError('SWA counterfactual dependence beyond full-model receptive field')
                if sum(r['choice_correct'] for r in values)!=1:raise ValueError('SWA far-distance balance failed')
    if missing:
        write(root/'INCOMPLETE.json',dict(complete=False,missing=missing));raise RuntimeError('missing routing policies')
    write(root/'REPORT.json',dict(complete=True,policies=results,qualification=qualification['competence'],scope=plan['scope']))
    lines=['# Long-distance T-PPR routing screen','',plan['scope'],'',
        '| Router | Primary choice accuracy | Last-layer group recall@2 | Mean-layer group recall@2 |',
        '|---|---:|---:|---:|']
    for policy,r in results.items():
        x=r['primary'];lines.append(f"| {policy} | {x['choice_accuracy']:.4f} | {x['last_layer_group_recall_at2']:.4f} | {x['mean_layer_group_recall_at2']:.4f} |")
    lines+=['','Oracle task qualification: '+json.dumps(qualification['competence']),
        '', 'Answer accuracy for an unqualified task is not evidence comparing router quality. All rows remain reported. The local K*W bound is a router bound, not the receptive field of the complete multilayer network.',
        '', 'One common wider-SWA-trained checkpoint (seed1729); three independent data-generation seeds with counterfactual labels. No new training. Fixed 128 local +2x32 remote per KV group versus 192 local, plus four frozen KV. Full historical KV stays resident. Instrumented timings include route-record collection and are not production throughput.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','qualify','evaluate','report'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.action=='prepare':prepare(a.root)
    elif a.action=='qualify':qualify(a.root)
    elif a.action=='evaluate':evaluate(a.root,a.index)
    else:report(a.root)
