"""Train the missing selector control using the unchanged frozen pilot runtime."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

import torch

from evaluate_ppr_gate_crossover import (
    import_original,load_adapter,parameter_digest,sha256,validate_scores,write,
)
from ungated_selector_plan import validate_matched_plan


def verify(root):
    follow=json.loads((root/'followup-plan.json').read_text())
    for name,digest in json.loads((root/'control-source-sha256.json').read_text()).items():
        if sha256(root/'control-release'/name)!=digest: raise ValueError('follow-up source changed')
    source=Path(follow['source_root'])
    for name,digest in follow['original_root_hashes'].items():
        if sha256(source/name)!=digest: raise ValueError('original pilot changed: '+name)
    for name in ['source-sha256.json','assets-sha256.json','frozen-prefix.pt','gate-triton.json']:
        if sha256(root/name)!=follow['original_root_hashes'][name]:
            raise ValueError('copied original evidence changed: '+name)
    for name in ['release','assets']:
        if (root/name).resolve()!=(source/name).resolve():raise ValueError('wrong original runtime/assets')
    original=json.loads((source/'plan.json').read_text())
    plan=json.loads((root/'plan.json').read_text())
    if sha256(root/'plan.json')!=follow['training_plan_sha256']: raise ValueError('follow-up plan changed')
    validate_matched_plan(plan,original,follow['extra_blocks'])
    runtime=import_original(source)
    runtime.verify(root)
    return follow,source,plan,runtime


def completed(folder):
    return json.loads((folder/'complete.json').read_text())


def check_trial_files(folder,row):
    for field,name in [('adapter_sha256','adapter.pt'),('metrics_sha256','metrics.jsonl'),('config_sha256','config.json')]:
        if sha256(folder/name)!=row[field]: raise ValueError('trial artifact changed: '+name)


def validate_reproduction(actual,original,new_folder,old_folder):
    """Same backend/runtime and seed must reproduce the PPR controls exactly."""
    for key in ['initial_validation','final_validation','test']:
        if actual[key]['per_block_ce']!=original[key]['per_block_ce']:
            raise ValueError('PPR score reproduction not bitwise identical: '+key)
    old_metrics=[json.loads(x) for x in (old_folder/'metrics.jsonl').read_text().splitlines()]
    new_metrics=[json.loads(x) for x in (new_folder/'metrics.jsonl').read_text().splitlines()]
    if len(old_metrics)!=len(new_metrics): raise ValueError('PPR step coverage changed')
    for old,new in zip(old_metrics,new_metrics):
        for field in ['step','ce','grad_norm','lr']:
            if old[field]!=new[field]: raise ValueError('PPR training trajectory changed: '+field)
    old_state=torch.load(old_folder/'adapter.pt',map_location='cpu')
    new_state=torch.load(new_folder/'adapter.pt',map_location='cpu')
    if set(old_state)!=set(new_state): raise ValueError('PPR checkpoint tensor names changed')
    for name in old_state:
        if not torch.equal(old_state[name],new_state[name]):
            raise ValueError('PPR trained tensor not bitwise identical: '+name)
    return dict(passed=True,training_trace_exact=True,trained_attention_tensors_exact=True,
                pilot_validation_and_test_exact=True)


def train(root,index):
    follow,source,plan,runtime=verify(root)
    case=plan['cases'][index]
    # This is the exact original function, including optimizer, LR schedule,
    # clipping, evaluation, checkpointing, dtype and deterministic CUDA flags.
    runtime.trial(root,index,'triton',1)
    folder=root/'results'/case['id']/'attempt-1';row=completed(folder)
    check_trial_files(folder,row)
    if case['method']=='ppr_semantic_k8_ungated':
        old=source/'results'/case['id']/'attempt-1'
        try: result=validate_reproduction(row,completed(old),folder,old)
        except BaseException as exc:
            write(folder/'REPRODUCTION-FAILED.json',dict(type=type(exc).__name__,message=str(exc)))
            raise
        write(folder/'reproduction.json',result)
        print('PPR_REPRODUCTION_EXACT',case['id'],flush=True)


class SelectedBlocks:
    def __init__(self,data,indices): self.data,self.indices=data,indices
    def __getitem__(self,index): return self.data[self.indices[index]]
    def __len__(self): return len(self.indices)


def extra_evaluation(root,index):
    follow,source,plan,runtime=verify(root)
    item=follow['evaluations'][index];case=item['case'];runtime.setup(case['seed'])
    checkpoint_root=root if item['origin']=='new' else source
    checkpoint=checkpoint_root/'results'/case['id']/'attempt-1'
    previous=completed(checkpoint);check_trial_files(checkpoint,previous)
    folder=root/'additional-results'/case['id'];folder.mkdir(parents=True,exist_ok=False)
    try:
        model=runtime.configure(runtime.load_native(source/'assets/model',plan['chunk_size']).cuda(),source,
                                runtime.RouterConfig(**case['router'],backend='triton'))
        load_adapter(model,torch.load(checkpoint/'adapter.pt',map_location='cpu'),runtime.parameter_groups)
        before=parameter_digest(model);prefix=runtime.prefix_digest(model)
        data=runtime.data_sets(source,plan);scores={};token_hashes={};errors={}
        for split,old_count,old_key in [('validation',plan['validation_blocks'],'final_validation'),
                                        ('test',plan['test_blocks'],'test')]:
            pilot=runtime.evaluate(model,data[split],old_count,plan['chunk_size'])
            errors[split]=validate_scores(pilot,previous[old_key],follow['reproduction_ce_atol'])
            indices=follow['extra_blocks'][split]
            digest=hashlib.sha256()
            for i in indices: digest.update(data[split][i].numpy().tobytes())
            token_hashes[split]=digest.hexdigest()
            scores[split]=runtime.evaluate(model,SelectedBlocks(data[split],indices),len(indices),plan['chunk_size'])
            validate_scores(scores[split])
            print('ADDITIONAL_SCORE',case['id'],split,scores[split]['ce'],flush=True)
        after=parameter_digest(model)
        if before!=after or prefix!=runtime.prefix_digest(model): raise ValueError('evaluation mutated model')
        write(folder/'complete.json',dict(case=case,origin=item['origin'],scores=scores,
            token_hashes=token_hashes,block_indices=follow['extra_blocks'],
            parameter_sha256_before=before,parameter_sha256_after=after,prefix_sha256=prefix,
            pilot_reproduction_max_ce_error=errors,adapter_sha256=previous['adapter_sha256'],
            original_complete_sha256=sha256(checkpoint/'complete.json'),
            plan_sha256=sha256(root/'plan.json'),followup_plan_sha256=sha256(root/'followup-plan.json'),
            control_source_sha256=sha256(root/'control-source-sha256.json'),
            gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID']))
        print('ADDITIONAL_COMPLETE',case['id'],flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(case=case,type=type(exc).__name__,message=str(exc)));raise


def report(root):
    follow,source,plan,runtime=verify(root)
    training={};additional={};missing=[]
    for case in plan['cases']:
        folder=root/'results'/case['id']/'attempt-1'
        if not (folder/'complete.json').exists():missing.append('train:'+case['id']);continue
        row=completed(folder);check_trial_files(folder,row)
        if row['identity']['case']!=case or row['steps']!=24 or row['input_tokens']!=12288:
            raise ValueError('training case or budget changed')
        if row['identity']['plan_sha256']!=sha256(root/'plan.json'):raise ValueError('training plan mismatch')
        if row['final_prefix_sha256']!=row['identity']['prefix_tensor_sha256']:raise ValueError('prefix mutated')
        order=plan['training_order'][str(case['seed'])]
        order_hash=hashlib.sha256(b''.join(int(i).to_bytes(8,'little',signed=True) for i in order)).hexdigest()
        if row['identity']['training_order_sha256']!=order_hash:raise ValueError('training data order changed')
        for key in ['initial_validation','final_validation','test']:validate_scores(row[key])
        if case['method']=='ppr_semantic_k8_ungated':
            old=source/'results'/case['id']/'attempt-1'
            validate_reproduction(row,completed(old),folder,old)
            if not (folder/'reproduction.json').exists():raise ValueError('missing reproduction evidence')
        training[case['id']]=row
    input_identity=None
    for item in follow['evaluations']:
        case=item['case'];folder=root/'additional-results'/case['id']
        if not (folder/'complete.json').exists():missing.append('evaluate:'+case['id']);continue
        row=completed(folder)
        if row['case']!=case or row['origin']!=item['origin']:raise ValueError('evaluation case changed')
        for field,name in [('plan_sha256','plan.json'),('followup_plan_sha256','followup-plan.json'),
                           ('control_source_sha256','control-source-sha256.json')]:
            if row[field]!=sha256(root/name):raise ValueError('evaluation provenance mismatch')
        checkpoint_root=root if item['origin']=='new' else source
        checkpoint=checkpoint_root/'results'/case['id']/'attempt-1'
        if sha256(checkpoint/'adapter.pt')!=row['adapter_sha256']:raise ValueError('evaluation checkpoint changed')
        if sha256(checkpoint/'complete.json')!=row['original_complete_sha256']:raise ValueError('checkpoint result changed')
        if row['block_indices']!=follow['extra_blocks']:raise ValueError('held-out block selection changed')
        if row['parameter_sha256_before']!=row['parameter_sha256_after']:raise ValueError('evaluation changed weights')
        if row['prefix_sha256']!=completed(checkpoint)['final_prefix_sha256']:raise ValueError('wrong prefix')
        if input_identity is None: input_identity=row['token_hashes']
        if row['token_hashes']!=input_identity:raise ValueError('held-out input mismatch')
        for split,count in [('validation',16),('test',32)]:
            validate_scores(row['scores'][split])
            if len(row['scores'][split]['per_block_ce'])!=count:raise ValueError('evaluation coverage')
            if row['pilot_reproduction_max_ce_error'][split]>follow['reproduction_ce_atol']:
                raise ValueError('checkpoint failed reload reproduction')
        additional[case['id']]=row
    if missing:
        write(root/'INCOMPLETE.json',dict(complete=False,missing=missing));raise RuntimeError('missing follow-up cases')
    original=json.loads((source/'REPORT.json').read_text())
    originals={r['identity']['case']['id']:r for r in original['results']}
    groups={}
    for method in ['frozen_budget_swa','ppr_semantic_k8_ungated','semantic_topk_ungated']:
        items=sorted([r for r in additional.values() if r['case']['method']==method],key=lambda r:r['case']['seed'])
        if [r['case']['seed'] for r in items]!=plan['seeds']:raise ValueError('seed coverage')
        groups[method]={}
        for split,pilot_key in [('validation','final_validation'),('test','test')]:
            baseline={r['case']['seed']:r for r in additional.values() if r['case']['method']=='frozen_budget_swa'}
            deltas=[r['scores'][split]['ce']-baseline[r['case']['seed']]['scores'][split]['ce'] for r in items]
            pilot=[]
            for r in items:
                case=r['case'];old=originals[case['id']] if method=='frozen_budget_swa' else training[case['id']]
                pilot.append(old[pilot_key]['ce'])
            groups[method][split]=dict(pilot_ce=statistics.mean(pilot),
                additional_ce=statistics.mean(r['scores'][split]['ce'] for r in items),
                additional_paired_delta_vs_swa=statistics.mean(deltas),
                seed_additional_ce={str(r['case']['seed']):r['scores'][split]['ce'] for r in items})
    result=dict(complete=True,training_cases=6,evaluation_cases=9,groups=groups,
                training_results=list(training.values()),additional_results=list(additional.values()),scope=follow['scope'])
    write(root/'REPORT.json',result)
    lines=['# Ungated semantic top-k versus ungated PPR','',follow['scope'],'',
           'Six training runs and nine additional evaluations verified. PPR controls reproduce their original attention tensors and training trajectory exactly.','',
           '| Method | Pilot validation | Pilot test | Additional validation | Additional test |','|---|---:|---:|---:|---:|']
    for method,g in groups.items():
        lines.append(f"| {method} | {g['validation']['pilot_ce']:.6f} | {g['test']['pilot_ce']:.6f} | {g['validation']['additional_ce']:.6f} | {g['test']['additional_ce']:.6f} |")
    lines+=['','Additional blocks were fixed before training, disjoint from the pilot scored blocks, but remain from the same previously used corpus. Three data-order seeds share evaluated inputs. No long-context or general performance claim follows.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(groups,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','evaluate','report'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.action=='train':train(a.root,a.index)
    elif a.action=='evaluate':extra_evaluation(a.root,a.index)
    else:report(a.root)
