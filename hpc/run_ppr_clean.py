"""Registered Stage-A competence/replication; no confirmation/PPR launch path."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import statistics

from ppr_clean_benchmark import materialize
from ppr_clean_model import CleanDecoder,DIRECT,CONTROLS
from ppr_answer_readout import strict_normalize,normalize_answer,answer_line,competence


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def verify(root):
    plan=json.loads((root/'protocol.json').read_text())
    for name,h in json.loads((root/'source-sha256.json').read_text()).items():
        if sha(root/'release'/name)!=h: raise ValueError('release changed: '+name)
    for name,h in plan['dependency_hashes'].items():
        if sha(Path(plan['original_root'])/name)!=h: raise ValueError('original dependency changed: '+name)
    if sha(root/'development.json')!=plan['development_sha256']: raise ValueError('development changed')
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
    if sha(root/'tokenizer.json')!=plan['tokenizer_sha256']: raise ValueError('tokenizer changed')
    return plan,json.loads((root/'development.json').read_text()),tokenizer


def load_model(plan):
    sys.path.insert(0,str(Path(plan['original_root'])/'release/hpc'))
    import run_ppr_distance as old
    _,_,runtime,_,model,_=old.model_for(Path(plan['original_root']),'semantic')
    import importlib
    importlib.import_module('virtualsink.uptraining.temporal_ppr').route=importlib.import_module('virtualsink.attention.temporal_ppr').route
    from dataclasses import replace
    for layer in model.model.layers:
        a=layer.self_attn
        a.temporal_ppr_config=replace(a.temporal_ppr_config,method='semantic',gate='none')
    from evaluate_ppr_gate_crossover import parameter_digest
    if parameter_digest(model)!=plan['parameter_sha256'] or runtime.prefix_digest(model)!=plan['prefix_sha256']:
        raise ValueError('wrong shared weights/prefix')
    return runtime,model


def normalize(text): return normalize_answer(text)


def score(runtime,model,policy,unit,cell,label,tokenizer):
    import torch
    encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
    rendered=materialize(unit,cell,label,encode,near=policy in ('near_copy','near_full_attention'))
    evidence=sorted({s['block'] for s in rendered['evidence']})
    decoder=CleanDecoder(model,runtime,policy,cell['query_start'],evidence)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    logits=decoder.run(rendered['input_ids']);prefill=time.monotonic()-started
    if not torch.isfinite(logits).all():raise ValueError('nonfinite prefill')
    logps=[];total_decode_tokens=0;decode_started=time.monotonic()
    candidate_timings={k:0. for k in decoder.timing}
    for target in unit['answer_tokens']:
        fork=decoder.fork();next_logits=logits;lp=0.
        for i,token in enumerate(target):
            if not torch.isfinite(next_logits).all():raise ValueError('nonfinite candidate logits')
            lp+=float(next_logits[token]-next_logits.logsumexp(0))
            if i+1<len(target):next_logits=fork.run([token],incremental=True);total_decode_tokens+=1
        logps.append(lp)
        for k,v in fork.timing.items():candidate_timings[k]+=v
    candidate_seconds=time.monotonic()-decode_started
    del fork
    generation=decoder.fork();next_logits=logits;generated=[];terminated=False;reason='token_cap'
    eos={tokenizer.token_to_id(t) for t in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
    gen_started=time.monotonic()
    for step in range(16):
        if not torch.isfinite(next_logits).all():raise ValueError('nonfinite generated logits')
        token=int(next_logits.argmax());generated.append(token)
        ended=token in eos
        content=generated[:-1] if ended else generated
        decoded=tokenizer.decode(content,skip_special_tokens=False)
        text,finished,end_reason=answer_line(decoded,ended=ended)
        if finished:terminated=True;reason=end_reason;break
        if step<15:next_logits=generation.run([token],incremental=True);total_decode_tokens+=1
    torch.cuda.synchronize();generation_seconds=time.monotonic()-gen_started
    nll=-logps[label]
    if not math.isfinite(nll): raise ValueError('nonfinite answer score')
    return dict(background=unit['id'],family=unit['family'],cell=cell['id'],label=label,
        policy=policy,training_seed=1729,forced_choice_correct=max(range(8),key=logps.__getitem__)==label,
        generated_correct=normalize(text)==normalize(rendered['answer_text']),generated_text=text,
        strict_generated_correct=strict_normalize(text)==strict_normalize(rendered['answer_text']),
        intermediate_entity_output=normalize(text)==normalize(unit['bridge']),
        raw_generated_text=decoded,end_reason=reason,
        target_text=rendered['answer_text'],generated_ids=generated,truncated=not terminated,
        answer_nll=nll,answer_token_nll=nll/len(rendered['answer_tokens']),candidate_logps=logps,
        factors={k:cell[k] for k in ('distractors','distance','fact_order','query_phase')},
        timing=dict(prefill_seconds=prefill,candidate_seconds=candidate_seconds,generation_seconds=generation_seconds,
            total_seconds=time.monotonic()-started,prefill_parts=decoder.timing,candidate_parts=candidate_timings,
            generation_parts=generation.timing,incremental_tokens_processed=total_decode_tokens),
        storage=dict(cache_policy='all historical Q/K/V resident; no bounded-memory claim',
            persistent_qkv_bytes=decoder.storage_bytes(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),host_transfer_input_bytes=8*(len(rendered['input_ids'])+total_decode_tokens),
            transfer_accounting='Input token bytes only; diagnostic D2H scalars/lists require profiler. No serving-efficiency conclusion.'),
        trace=decoder.trace)


def cache_gate(runtime,model,tokenizer):
    """Independent full/gather reference and incremental-versus-parallel suffix.

    A small, non-scored prompt; no scientific endpoints enter release gating.
    """
    import torch
    ids=tokenizer.encode('The archive contains roads and maps.\n'*60,add_special_tokens=False).ids[:288]
    checks={}
    reference=model.lm_head(model.model(torch.tensor(ids,device='cuda')[None]).last_hidden_state[0,-1]).float()
    parity=CleanDecoder(model,runtime,'mean_stale',len(ids)).run(ids)
    torch.testing.assert_close(parity,reference,atol=1e-4,rtol=1e-4)
    checks['pinned_context_parity']=float((parity-reference).abs().max())
    for policy in DIRECT+CONTROLS:
        a=CleanDecoder(model,runtime,policy,256,evidence=(0,1))
        a.run(ids)
        for token in (123,456,789):actual=a.run([token],incremental=True)
        b=CleanDecoder(model,runtime,policy,256,evidence=(0,1))
        expected=b.run(ids+[123,456,789])
        torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)
        checks[policy]=float((actual-expected).abs().max())
    return checks


def run(root,stage):
    import torch
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    plan,data,tokenizer=verify(root)
    folder=root/('qualification' if stage=='qualify' else 'replication')
    folder.mkdir(exist_ok=False)
    start=time.monotonic()
    try:
        runtime,model=load_model(plan)
        write(folder/'cache-gate.json',dict(passed=True,max_error=cache_gate(runtime,model,tokenizer)))
        from evaluate_ppr_gate_crossover import parameter_digest
        policies=CONTROLS if stage=='qualify' else DIRECT
        spent=plan.get('prior_campaign_gpu_seconds',plan.get('prior_failed_gpu_seconds',0.))
        if stage!='qualify':
            gate=json.loads((root/'qualification/complete.json').read_text())
            if not gate['competence_screen_passed']: raise ValueError('task competence failed; no replication')
            spent+=gate['elapsed_seconds']
        rows=[]
        with (folder/'scores.jsonl').open('x') as stream:
            for policy in policies:
                for unit in data['units']:
                    cells=[c for c in unit['cells'] if (stage!='qualify' or c['id']=='d0-s6144-ovalue_first-q23')]
                    for cell in cells:
                        for label in unit['labels']:
                            if spent+time.monotonic()-start>plan['stage_a_gpu_hours']*3600:
                                raise RuntimeError('registered Stage A compute cap exceeded; preserve incomplete run')
                            row=score(runtime,model,policy,unit,cell,label,tokenizer);rows.append(row)
                            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                            write(folder/'progress.json',dict(stage=stage,rows=len(rows),policy=policy,
                                background=unit['id'],last_seconds=row['timing']['total_seconds']))
                            print('CLEAN_SCORED',stage,policy,len(rows),'seconds',round(row['timing']['total_seconds'],3),flush=True)
        if parameter_digest(model)!=plan['parameter_sha256'] or runtime.prefix_digest(model)!=plan['prefix_sha256']:
            raise ValueError('weights/frozen sinks changed')
        summaries={}
        for policy in policies:
            summaries[policy]={}
            for family in data['families']:
                subset=[r for r in rows if r['policy']==policy and r['family']==family]
                summaries[policy][family]={k:statistics.mean(float(r[k]) for r in subset)
                    for k in ('forced_choice_correct','generated_correct','strict_generated_correct',
                              'intermediate_entity_output','answer_nll','answer_token_nll','truncated')}
        competent=competence(summaries,data['families']) if stage=='qualify' else None
        write(folder/'complete.json',dict(complete=True,stage=stage,rows=len(rows),
            competence_screen_passed=competent,summaries=summaries,
            elapsed_seconds=time.monotonic()-start,scores_sha256=sha(folder/'scores.jsonl'),
            protocol_sha256=sha(root/'protocol.json'),source_sha256=sha(root/'source-sha256.json'),
            model_sha256=parameter_digest(model),prefix_sha256=runtime.prefix_digest(model)))
        print('CLEAN_COMPLETE',stage,'competence',competent,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(type=type(exc).__name__,message=str(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('qualify','replicate'))
    p.add_argument('--root',type=Path,required=True);args=p.parse_args();run(args.root,args.stage)
