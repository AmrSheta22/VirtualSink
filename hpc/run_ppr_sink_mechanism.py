"""Measure sink/evidence attention and live value/position interventions."""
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
from ppr_hf_reference import load_hf_from_native,HFDecoder,shared_state_digest
from ppr_sink_measurement import MODES,Observer,install_measured,evidence_groups,save_trace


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
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('CUDA Slurm required')
    plan=json.loads((root/'protocol.json').read_text())
    for n,h in json.loads((root/'source-sha256.json').read_text()).items():
        if sha(root/'release'/n)!=h:raise ValueError('measurement source changed: '+n)
    for label in ('parent','factorial'):
        base=Path(plan[label+'_root'])
        for n,h in plan[label+'_hashes'].items():
            if sha(base/n)!=h:raise ValueError('frozen evidence changed: '+label+'/'+n)
    import transformers
    if transformers.__version__!='4.51.3' or str(torch.__version__)!='2.6.0+cu124':raise ValueError('wrong pinned environment')
    parent=Path(plan['parent_root']);sys.path.insert(0,str(parent/'release/hpc'))
    old=importlib.import_module('run_ppr_clean');pp,data,tokenizer=old.verify(parent);runtime,native=old.load_model(pp)
    from evaluate_ppr_gate_crossover import parameter_digest
    if parameter_digest(native)!=plan['native_parameter_sha256'] or runtime.prefix_digest(native)!=plan['prefix_sha256']:
        raise ValueError('model or frozen prefix identity changed')
    pairs=[(l.self_attn.frozen_sink_keys.detach().clone(),l.self_attn.frozen_sink_values.detach().clone()) for l in native.model.layers]
    hf,identity=load_hf_from_native(native);del native;gc.collect()
    if identity['shared_state_sha256']!=plan['hf_shared_state_sha256'] or prefix_digest(pairs)!=plan['prefix_sha256']:
        raise ValueError('HF state or prefix copy differs')
    prior=[json.loads(s) for s in (Path(plan['factorial_root'])/'results/scores.jsonl').read_text().splitlines()]
    lookup={(r['background'],r['label'],r['policy'],r['arm']):r for r in prior}
    cases=[r for r in prior if r['arm']=='uptrained_on']
    order={'phrase_bridge':0,'color_bridge':1,'code_lookup':2}
    cases.sort(key=lambda r:(order[r['family']],r['background'],r['label'],r['policy']))
    if len(cases)!=48:raise ValueError('wrong case coverage')
    return plan,data,tokenizer,hf,identity,pairs,cases,lookup


def score(root,hf,mode,observer,case,unit,cell,tokenizer,lookup,index):
    from ppr_clean_benchmark import materialize
    from ppr_answer_readout import answer_line,normalize_answer,strict_normalize
    near=case['policy']=='near_full_attention'
    rendered=materialize(unit,cell,case['label'],lambda s:tokenizer.encode(s,add_special_tokens=False).ids,near=near)
    rendered['near_copy']=near;ids=rendered['input_ids'];input_hash=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
    if input_hash!=case['input_sha256']:raise ValueError('inputs differ from completed factorial')
    groups=evidence_groups(unit,cell,case['label'],tokenizer,rendered)
    observer.reset(cell['query_start'],groups)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    decoder=HFDecoder(hf);logits=decoder.run(ids);first=logits.clone()
    if not torch.isfinite(first).all():raise ValueError('nonfinite prefill')
    torch.cuda.synchronize();prefill=time.monotonic()-started
    observer.phase='candidate';logps=[]
    for tokens in unit['answer_tokens']:
        fork=decoder.fork();next_logits=first;lp=0.
        for i,token in enumerate(tokens):
            if not torch.isfinite(next_logits).all():raise ValueError('nonfinite canonical logits')
            lp+=float(next_logits[token]-next_logits.logsumexp(0))
            if i+1<len(tokens):next_logits=fork.run([token],True)
        logps.append(lp);del fork
    observer.phase='generation';fork=decoder.fork();next_logits=first;generated=[];reason='token_cap';terminated=False
    eos={tokenizer.token_to_id(t) for t in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
    for i in range(16):
        if not torch.isfinite(next_logits).all():raise ValueError('nonfinite generated logits')
        token=int(next_logits.argmax());generated.append(token);ended=token in eos
        raw=tokenizer.decode(generated[:-1] if ended else generated,skip_special_tokens=False)
        answer,finished,why=answer_line(raw,ended=ended)
        if finished:reason=why;terminated=True;break
        if i<15:next_logits=fork.run([token],True)
    trace_name=f'traces/case-{index:03d}.npz';measurement=save_trace(observer,root/trace_name)
    if measurement['shape'][:2]!=[hf.config.num_hidden_layers,hf.config.num_attention_heads]:raise ValueError('missing layer/head measurements')
    if measurement['queries']!=cell['length']-cell['query_start']+len(generated)-1:raise ValueError('missing question/generation queries')
    label=case['label'];nll=-logps[label];replay=None
    if mode in ('clamped','off'):
        old=lookup[(case['background'],label,case['policy'],'uptrained_on' if mode=='clamped' else 'uptrained_off')]
        replay=dict(generated_ids_equal=generated==old['generated_ids'],max_candidate_logp_delta=max(abs(a-b) for a,b in zip(logps,old['candidate_logps'])))
    torch.cuda.synchronize();last=measurement['last_question']
    return dict(arm=mode,mode=mode,background=case['background'],family=case['family'],label=label,policy=case['policy'],cell=case['cell'],
        input_sha256=input_hash,target_text=unit['answer_texts'][label],generated_ids=generated,raw_generated_text=raw,generated_text=answer,
        end_reason=reason,truncated=not terminated,generated_correct=normalize_answer(answer)==normalize_answer(unit['answer_texts'][label]),
        strict_generated_correct=strict_normalize(answer)==strict_normalize(unit['answer_texts'][label]),
        intermediate_entity_output=normalize_answer(answer)==normalize_answer(unit['bridge']),
        candidate_logps=logps,forced_choice_correct=max(range(8),key=logps.__getitem__)==label,
        answer_nll=nll,answer_token_nll=nll/len(unit['answer_tokens'][label]),
        first_gold_token_rank=int((first>first[unit['answer_tokens'][label][0]]).sum())+1,
        measurement=measurement,evidence_token_groups=groups,trace_file=trace_name,trace_sha256=sha(root/trace_name),replay=replay,
        sink_mass_last=last['sink_mass'],evidence_mass_last=last['actual_evidence_union'],answer_mass_last=last['actual_answer_union'],
        conditional_evidence_mass_last=last['real_conditional_evidence_union'],injection_norm_last=last['injection_norm'],dilution_norm_last=last['dilution_norm'],
        prefill_seconds=prefill,total_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())


def run(root):
    start=time.monotonic();folder=root/'results';folder.mkdir(exist_ok=False)
    try:
        plan,data,tokenizer,hf,identity,pairs,cases,lookup=load(root)
        import transformers
        from transformers.models.qwen2 import modeling_qwen2
        write(root/'environment.json',dict(torch=str(torch.__version__),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
            tf32=torch.backends.cuda.matmul.allow_tf32,hf_qwen2_source_sha256=sha(inspect.getfile(modeling_qwen2))))
        write(root/'model-identity.json',dict(identity,prefix_sha256=prefix_digest(pairs)))
        units={u['id']:u for u in data['units']};observer=Observer();count=0
        with (folder/'scores.jsonl').open('x') as stream:
            for case in cases:
                unit=units[case['background']];cell=next(c for c in unit['cells'] if c['id']==case['cell'])
                for mode in MODES:
                    if time.monotonic()-start>plan['gpu_budget_seconds']-180:raise RuntimeError('measurement budget exhausted; retain incomplete cases')
                    install_measured(hf,pairs,mode,observer)
                    result=score(root,hf,mode,observer,case,unit,cell,tokenizer,lookup,count)
                    stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush();count+=1
                    write(folder/'progress.json',dict(rows=count,total=192,mode=mode,family=case['family'],policy=case['policy'],last_seconds=result['total_seconds']))
                    print('SINK_MEASURED',count,'of192',mode,case['family'],case['policy'],'seconds',round(result['total_seconds'],2),flush=True)
        if count!=192:raise ValueError('incomplete measurement matrix')
        if shared_state_digest(hf)!=identity['shared_state_sha256'] or prefix_digest(pairs)!=plan['prefix_sha256']:
            raise ValueError('weights or immutable source prefix changed')
        write(folder/'complete.json',dict(complete=True,rows=count,scores_sha256=sha(folder/'scores.jsonl'),protocol_sha256=sha(root/'protocol.json'),
            source_sha256=sha(root/'source-sha256.json'),hf_shared_state_sha256=identity['shared_state_sha256'],prefix_sha256=prefix_digest(pairs),
            elapsed_seconds=time.monotonic()-start,scope='Sink mechanism diagnostic, no PPR routing/accuracy cutoff'))
        print('SINK_MEASUREMENT_COMPLETE',count,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(type=type(exc).__name__,message=str(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):run(args.root)
