"""Slurm-only pretrained/uptrained x identical frozen-sinks on/off diagnostic."""
import argparse
import gc
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from ppr_hf_reference import load_hf_from_native,install_reference,HFDecoder,shared_state_digest
from ppr_checkpoint_sink_factorial import compare_shared_states


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def prefix_digest(pairs):
    h=hashlib.sha256()
    for pair in pairs:
        for t in pair:h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load(root):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('CUDA Slurm allocation required')
    plan=json.loads((root/'protocol.json').read_text())
    for n,h in json.loads((root/'source-sha256.json').read_text()).items():
        if sha(root/'release'/n)!=h:raise ValueError('factorial source changed: '+n)
    for group in ('parent','audit'):
        base=Path(plan[group+'_root'])
        for n,h in plan[group+'_hashes'].items():
            if sha(base/n)!=h:raise ValueError('frozen evidence changed: '+group+'/'+n)
    import transformers
    if transformers.__version__!='4.51.3' or str(torch.__version__)!='2.6.0+cu124':raise ValueError('wrong pinned GPU environment')
    parent=Path(plan['parent_root']);sys.path.insert(0,str(parent/'release/hpc'))
    old=importlib.import_module('run_ppr_clean');parent_plan,data,tokenizer=old.verify(parent)
    runtime,up=old.load_model(parent_plan)
    original_plan=json.loads((Path(parent_plan['original_root'])/'plan.json').read_text())
    source=Path(original_plan['source_root'])
    runtime.setup(1729)
    base=runtime.load_native(source/'assets/model',32).float().eval().requires_grad_(False)
    cases=[json.loads(s) for s in (parent/'qualification/scores.jsonl').read_text().splitlines()]
    cases=[r for r in cases if r['policy'] in ('full_attention','near_full_attention')]
    cases.sort(key=lambda r:(data['families'].index(r['family']),r['background'],r['label'],r['policy']))
    if len(cases)!=48:raise ValueError('wrong case matrix')
    reference={(r['background'],r['label'],r['policy']):r for r in map(json.loads,
        (Path(plan['audit_root'])/'results/comparisons.jsonl').read_text().splitlines())}
    if set(reference)!={(r['background'],r['label'],r['policy']) for r in cases}:raise ValueError('reference coverage changed')
    return plan,data,tokenizer,runtime,up,base,cases,reference


def score(hf,arm,row,unit,cell,tokenizer,reference):
    from ppr_clean_benchmark import materialize
    from ppr_answer_readout import answer_line,normalize_answer,strict_normalize
    ids=materialize(unit,cell,row['label'],lambda s:tokenizer.encode(s,add_special_tokens=False).ids,
                    near=row['policy']=='near_full_attention')['input_ids']
    identity=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
    if identity!=reference['input_sha256']:raise ValueError('inputs differ from audited case')
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    decoder=HFDecoder(hf);first=decoder.run(ids);torch.cuda.synchronize();prefill=time.monotonic()-started
    if not torch.isfinite(first).all():raise ValueError('nonfinite prefill logits')
    target_first=unit['answer_tokens'][row['label']][0]
    rank=int((first>first[target_first]).sum())+1
    first_nll=float(first.logsumexp(0)-first[target_first]);logps=[];decoded_tokens=0
    canonical_started=time.monotonic()
    for answer in unit['answer_tokens']:
        fork=decoder.fork();logits=first;value=0.
        for i,token in enumerate(answer):
            if not torch.isfinite(logits).all():raise ValueError('nonfinite canonical logits')
            value+=float(logits[token]-logits.logsumexp(0))
            if i+1<len(answer):logits=fork.run([token],True);decoded_tokens+=1
        logps.append(value);del fork
    torch.cuda.synchronize();canonical_seconds=time.monotonic()-canonical_started
    eos={tokenizer.token_to_id(t) for t in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
    fork=decoder.fork();logits=first;generated=[];reason='token_cap';terminated=False
    generation_started=time.monotonic()
    for i in range(16):
        if not torch.isfinite(logits).all():raise ValueError('nonfinite generation logits')
        token=int(logits.argmax());generated.append(token);ended=token in eos
        raw=tokenizer.decode(generated[:-1] if ended else generated,skip_special_tokens=False)
        answer,finished,why=answer_line(raw,ended=ended)
        if finished:reason=why;terminated=True;break
        if i<15:logits=fork.run([token],True);decoded_tokens+=1
    torch.cuda.synchronize();generation_seconds=time.monotonic()-generation_started
    label=row['label'];nll=-logps[label]
    replay=None
    if arm=='uptrained_on':
        replay=dict(generated_ids_equal=generated==reference['archived_generated_ids'],
            max_candidate_logp_delta=max(abs(a-b) for a,b in zip(logps,reference['hf_candidate_logps'])),
            gold_nll_delta=nll-reference['hf_gold_nll'])
    return dict(arm=arm,weights=arm.rsplit('_',1)[0],sinks=arm.rsplit('_',1)[1],
        background=row['background'],family=row['family'],label=label,policy=row['policy'],cell=row['cell'],
        adaptation_seed=1729,input_sha256=identity,input_tokens=len(ids),target_text=unit['answer_texts'][label],
        generated_ids=generated,raw_generated_text=raw,generated_text=answer,end_reason=reason,truncated=not terminated,
        generated_correct=normalize_answer(answer)==normalize_answer(unit['answer_texts'][label]),
        strict_generated_correct=strict_normalize(answer)==strict_normalize(unit['answer_texts'][label]),
        intermediate_entity_output=normalize_answer(answer)==normalize_answer(unit['bridge']),
        candidate_logps=logps,forced_choice_correct=max(range(8),key=logps.__getitem__)==label,
        answer_nll=nll,answer_token_nll=nll/len(unit['answer_tokens'][label]),
        first_gold_token_rank=rank,first_gold_token_nll=first_nll,uptrained_on_replay=replay,
        timing=dict(prefill_seconds=prefill,canonical_seconds=canonical_seconds,generation_seconds=generation_seconds,
            total_seconds=time.monotonic()-started,incremental_tokens=decoded_tokens),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())


def run(root):
    started=time.monotonic();folder=root/'results';folder.mkdir(exist_ok=False)
    try:
        plan,data,tokenizer,runtime,up,base,cases,reference=load(root)
        from evaluate_ppr_gate_crossover import parameter_digest
        from transformers.models.qwen2 import modeling_qwen2
        from transformers import cache_utils
        import transformers
        native_sha=parameter_digest(up);sink_sha=runtime.prefix_digest(up)
        if native_sha!=plan['uptrained_native_sha256'] or sink_sha!=plan['prefix_sha256']:raise ValueError('wrong original checkpoint/sinks')
        pairs=[(l.self_attn.frozen_sink_keys.detach().clone(),l.self_attn.frozen_sink_values.detach().clone()) for l in up.model.layers]
        if prefix_digest(pairs)!=sink_sha:raise ValueError('prefix copy changed')
        hf,up_identity=load_hf_from_native(up)
        if up_identity['shared_state_sha256']!=plan['audited_hf_shared_sha256']:raise ValueError('uptrained shared state differs')
        shared_names=list(hf.state_dict())
        state_check=compare_shared_states({n:up.state_dict()[n] for n in shared_names},
                                         {n:base.state_dict()[n] for n in shared_names})
        write(root/'checkpoint-differences.json',state_check)
        del up;gc.collect()
        write(root/'environment.json',dict(torch=str(torch.__version__),transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(),python=sys.version,tf32=torch.backends.cuda.matmul.allow_tf32,
            hf_qwen2_source_sha256=sha(inspect.getfile(modeling_qwen2)),hf_cache_source_sha256=sha(inspect.getfile(cache_utils))))
        units={u['id']:u for u in data['units']};count=0;identities={}
        with (folder/'scores.jsonl').open('x') as stream:
            for weights,sink_order in [('uptrained',('on','off')),('pretrained',('off','on'))]:
                if weights=='uptrained':identity=up_identity
                else:
                    hf,identity=load_hf_from_native(base);hf=hf.cuda();del base;gc.collect()
                identities[weights]=identity
                write(root/'weight-identities.json',dict(identities=identities,frozen_prefix_sha256=sink_sha))
                for sink in sink_order:
                    arm=weights+'_'+sink
                    install_reference(hf,pairs if sink=='on' else None,coordinate_window=128,query_chunk=64)
                    for row in cases:
                        if time.monotonic()-started>plan['gpu_budget_seconds']-120:raise RuntimeError('diagnostic budget exhausted; preserve partial data')
                        unit=units[row['background']];cell=next(c for c in unit['cells'] if c['id']==row['cell'])
                        result=score(hf,arm,row,unit,cell,tokenizer,reference[(row['background'],row['label'],row['policy'])])
                        stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush();count+=1
                        write(folder/'progress.json',dict(rows=count,total=192,arm=arm,family=row['family'],
                            policy=row['policy'],last_seconds=result['timing']['total_seconds']))
                        print('CHECKPOINT_SINK_SCORED',count,'of192',arm,row['family'],row['policy'],
                              'seconds',round(result['timing']['total_seconds'],2),flush=True)
                    if shared_state_digest(hf)!=identity['shared_state_sha256'] or prefix_digest(pairs)!=sink_sha:
                        raise ValueError('weights or frozen sinks changed during scoring')
                del hf;gc.collect();torch.cuda.empty_cache()
        if count!=192:raise ValueError('incomplete factorial')
        write(folder/'complete.json',dict(complete=True,rows=count,scores_sha256=sha(folder/'scores.jsonl'),
            protocol_sha256=sha(root/'protocol.json'),source_sha256=sha(root/'source-sha256.json'),
            prefix_sha256=sink_sha,identities=identities,checkpoint_differences_sha256=sha(root/'checkpoint-differences.json'),
            elapsed_seconds=time.monotonic()-started,scope='Fixed checkpoint/sink diagnostic; no task-accuracy gate/PPR efficacy claim'))
        print('CHECKPOINT_SINK_COMPLETE',count,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(type=type(exc).__name__,message=str(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):run(args.root)
