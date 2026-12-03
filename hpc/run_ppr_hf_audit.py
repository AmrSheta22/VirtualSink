"""Slurm-only, exact archived48-case HF/native implementation comparison."""
import argparse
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
from ppr_hf_reference import (load_hf_from_native,install_reference,restore_hf,HFDecoder,
                              Capture,compare_logits,compare_layers,shared_state_digest)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def load(root):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('CUDA Slurm allocation required')
    plan=json.loads((root/'protocol.json').read_text())
    for n,h in json.loads((root/'source-sha256.json').read_text()).items():
        if sha(root/'release'/n)!=h:raise ValueError('audit source changed: '+n)
    parent=Path(plan['parent_root'])
    for n,h in plan['parent_hashes'].items():
        if sha(parent/n)!=h:raise ValueError('archived parent changed: '+n)
    import transformers
    if transformers.__version__!='4.51.3' or str(torch.__version__)!='2.6.0+cu124':
        raise ValueError('use the registered pinned GPU runtime')
    sys.path.insert(0,str(parent/'release/hpc'))
    old=importlib.import_module('run_ppr_clean')
    parent_plan,data,tokenizer=old.verify(parent)
    runtime,model=old.load_model(parent_plan)
    if any(a.self_attn.window_size!=128 for a in model.model.layers):raise ValueError('unexpected frozen sink coordinates')
    rows=[json.loads(line) for line in (parent/'qualification/scores.jsonl').read_text().splitlines()]
    selected=[r for r in rows if r['policy'] in ('full_attention','near_full_attention')]
    selected.sort(key=lambda r:(data['families'].index(r['family']),r['background'],r['label'],r['policy']))
    if len(selected)!=48 or len({(r['background'],r['label'],r['policy']) for r in selected})!=48:
        raise ValueError('archived case coverage')
    return plan,parent,parent_plan,data,tokenizer,runtime,model,selected


def ordinary_bridge(hf,ids):
    restore_hf(hf);stock=HFDecoder(hf);expected=[stock.run(ids).cpu()]
    for token in (123,456,789):expected.append(stock.run([token],True).cpu())
    del stock
    install_reference(hf,prefixes=None,query_chunk=64)
    actual=HFDecoder(hf);results=[compare_logits(actual.run(ids),expected[0])]
    for i,token in enumerate((123,456,789),1):results.append(compare_logits(actual.run([token],True),expected[i]))
    return dict(comparisons=results,allclose=all(r['allclose'] for r in results),
                argmax_agreement=all(r['argmax_match'] for r in results))


def autonomous(decoder,first_logits,tokenizer):
    from ppr_answer_readout import answer_line
    eos={tokenizer.token_to_id(t) for t in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
    fork=decoder.fork();logits=first_logits;tokens=[];reason='token_cap'
    for step in range(16):
        token=int(logits.argmax());tokens.append(token);ended=token in eos
        decoded=tokenizer.decode(tokens[:-1] if ended else tokens,skip_special_tokens=False)
        answer,finished,why=answer_line(decoded,ended=ended)
        if finished:reason=why;break
        if step<15:logits=fork.run([token],True)
    return dict(generated_ids=tokens,generated_text=answer,raw_generated_text=decoded,end_reason=reason)


def audit_case(row,unit,cell,tokenizer,runtime,native,hf,ncap,hcap,refresh):
    from ppr_clean_benchmark import materialize
    from ppr_clean_model import CleanDecoder
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
    rendered=materialize(unit,cell,row['label'],encode,near=row['policy']=='near_full_attention')
    ids=rendered['input_ids'];facts=sorted({s['block'] for s in rendered['evidence']})
    nd=CleanDecoder(native,runtime,row['policy'],cell['query_start'],facts);hd=HFDecoder(hf)
    ncap.reset();hcap.reset();nl=nd.run(ids);hl=hd.run(ids)
    first_n=nl.clone();first_h=hl.clone()
    prefill=compare_logits(hl,nl,target=unit['answer_tokens'][row['label']][0])
    prefill_layers=compare_layers(hcap.values,ncap.values)
    nll=[];hll=[];candidate_steps=[]
    for answer in unit['answer_tokens']:
        nn=nd.fork();hh=hd.fork();na=first_n;ha=first_h;np=0.;hp=0.;steps=[]
        for i,token in enumerate(answer):
            np+=float(na[token]-na.logsumexp(0));hp+=float(ha[token]-ha.logsumexp(0))
            steps.append(compare_logits(ha,na,target=token))
            if i+1<len(answer):na=nn.run([token],True);ha=hh.run([token],True)
        nll.append(np);hll.append(hp);candidate_steps.append(steps)
        del nn,hh
    ng=nd.fork();hg=hd.fork();na=first_n;ha=first_h;generation=[];saved={}
    requested={1,len(row['generated_ids'])-1} if refresh else set()
    for i,token in enumerate(row['generated_ids']):
        if i:
            ncap.reset();hcap.reset()
            na=ng.run([row['generated_ids'][i-1]],True);ha=hg.run([row['generated_ids'][i-1]],True)
        comparison=compare_logits(ha,na,target=token)
        comparison.update(step=i,position=len(ids)-1+i,archived_token=token,
            native_replays_archived=int(na.argmax())==token,hf_replays_archived=int(ha.argmax())==token)
        layers=prefill_layers if i==0 else compare_layers(hcap.values,ncap.values)
        comparison['first_different_layer_boundary']=next((r for r in layers if not r['allclose']),None)
        comparison['max_layer_boundary_error']=max(r['max_abs'] for r in layers)
        generation.append(comparison)
        if i in requested:saved[i]=(na.detach().cpu(),ha.detach().cpu())
    refresh_results=[]
    for i,(cached_n,cached_h) in saved.items():
        whole=ids+row['generated_ids'][:i]
        fresh_n=CleanDecoder(native,runtime,row['policy'],cell['query_start'],facts)
        fresh_h=HFDecoder(hf)
        an=fresh_n.run(whole);ah=fresh_h.run(whole)
        refresh_results.append(dict(step=i,input_tokens=len(whole),
            native_fresh_vs_cached=compare_logits(an,cached_n),hf_fresh_vs_cached=compare_logits(ah,cached_h),
            fresh_hf_vs_native=compare_logits(ah,an)))
        del fresh_n,fresh_h
    hf_auto=None;native_auto=None
    if not all(r['hf_replays_archived'] for r in generation):hf_auto=autonomous(hd,first_h,tokenizer)
    if not all(r['native_replays_archived'] for r in generation):native_auto=autonomous(nd,first_n,tokenizer)
    native_archive_error=max(abs(a-b) for a,b in zip(nll,row['candidate_logps']))
    gold=row['label'];candidate_error=max(abs(a-b) for a,b in zip(hll,nll))
    torch.cuda.synchronize()
    return dict(background=row['background'],family=row['family'],cell=row['cell'],label=gold,policy=row['policy'],
        input_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),input_tokens=len(ids),
        target_text=row['target_text'],archived_generated_ids=row['generated_ids'],
        archived_generated_text=row['generated_text'],archived_generated_correct=row['generated_correct'],
        prefill=prefill,prefill_layer_boundaries=prefill_layers,generation_comparisons=generation,
        native_archive_max_candidate_logp_error=native_archive_error,
        native_candidate_logps=nll,hf_candidate_logps=hll,max_candidate_logp_delta=candidate_error,
        native_choice=max(range(8),key=nll.__getitem__),hf_choice=max(range(8),key=hll.__getitem__),
        native_gold_nll=-nll[gold],hf_gold_nll=-hll[gold],gold_nll_delta=nll[gold]-hll[gold],
        native_gold_token_nll=-nll[gold]/len(unit['answer_tokens'][gold]),
        hf_gold_token_nll=-hll[gold]/len(unit['answer_tokens'][gold]),
        candidate_token_comparisons=candidate_steps,long_cache_refresh=refresh_results,
        hf_autonomous_if_different=hf_auto,native_autonomous_if_different=native_auto,
        all_generation_argmax_match=all(r['argmax_match'] for r in generation),
        native_exact_archived_token_replay=all(r['native_replays_archived'] for r in generation),
        seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved())


def run(root):
    started=time.monotonic();folder=root/'results';folder.mkdir(exist_ok=False)
    try:
        plan,parent,parent_plan,data,tokenizer,runtime,native,rows=load(root)
        import transformers
        from transformers.models.qwen2 import modeling_qwen2
        from transformers import cache_utils
        from evaluate_ppr_gate_crossover import parameter_digest
        before=parameter_digest(native);prefix=runtime.prefix_digest(native)
        hf,identity=load_hf_from_native(native)
        write(root/'environment.json',dict(torch=str(torch.__version__),transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(),python=sys.version,tf32=torch.backends.cuda.matmul.allow_tf32,
            hf_qwen2_source_sha256=sha(inspect.getfile(modeling_qwen2)),hf_cache_source_sha256=sha(inspect.getfile(cache_utils))))
        write(root/'weight-identity.json',dict(identity,native_parameter_sha256=before,frozen_prefix_sha256=prefix))
        units={u['id']:u for u in data['units']};bridges=[];chosen=set()
        prefixes=[(l.self_attn.frozen_sink_keys.detach(),l.self_attn.frozen_sink_values.detach()) for l in native.model.layers]
        from ppr_clean_benchmark import materialize
        for family in data['families']:
            row=next(r for r in rows if r['family']==family and r['policy']=='full_attention')
            unit=units[row['background']];cell=next(c for c in unit['cells'] if c['id']==row['cell'])
            ids=materialize(unit,cell,row['label'],lambda s:tokenizer.encode(s,add_special_tokens=False).ids)['input_ids']
            result=ordinary_bridge(hf,ids);result.update(family=family,background=row['background'],label=row['label'])
            bridges.append(result);chosen.add((row['background'],row['label'],row['policy']))
            write(root/'ordinary-hf-bridge.json',dict(complete=len(bridges)==3,checks=bridges))
            print('INDEPENDENT_HF_BRIDGE',family,'allclose',result['allclose'],flush=True)
        install_reference(hf,prefixes,coordinate_window=128,query_chunk=64)
        ncap=Capture(native);hcap=Capture(hf)
        count=0
        with (folder/'comparisons.jsonl').open('x') as stream:
            for row in rows:
                if time.monotonic()-started>plan['gpu_budget_seconds']-120:
                    raise RuntimeError('diagnostic compute budget exhausted; preserve incomplete cases')
                unit=units[row['background']];cell=next(c for c in unit['cells'] if c['id']==row['cell'])
                result=audit_case(row,unit,cell,tokenizer,runtime,native,hf,ncap,hcap,
                                  (row['background'],row['label'],row['policy']) in chosen)
                stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush();count+=1
                write(folder/'progress.json',dict(rows=count,total=48,family=row['family'],policy=row['policy'],
                    background=row['background'],last_seconds=result['seconds']))
                print('INDEPENDENT_CASE',count,'of48',row['family'],row['policy'],'seconds',round(result['seconds'],2),
                    'generation_match',result['all_generation_argmax_match'],flush=True)
        ncap.close();hcap.close()
        if before!=parameter_digest(native) or prefix!=runtime.prefix_digest(native):raise ValueError('native weights or sinks changed')
        if shared_state_digest(hf)!=identity['shared_state_sha256']:raise ValueError('independent HF weights changed')
        write(folder/'complete.json',dict(complete=True,cases=count,comparisons_sha256=sha(folder/'comparisons.jsonl'),
            ordinary_bridge_sha256=sha(root/'ordinary-hf-bridge.json'),
            environment_sha256=sha(root/'environment.json'),weight_identity_sha256=sha(root/'weight-identity.json'),
            protocol_sha256=sha(root/'protocol.json'),source_sha256=sha(root/'source-sha256.json'),
            parent_scores_sha256=sha(parent/'qualification/scores.jsonl'),native_parameter_sha256=before,
            frozen_prefix_sha256=prefix,elapsed_seconds=time.monotonic()-started,
            scope='Implementation diagnostic, not task competence/PPR efficacy confirmation'))
        print('INDEPENDENT_AUDIT_COMPLETE',count,flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(type=type(exc).__name__,message=str(exc)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args()
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):run(args.root)
