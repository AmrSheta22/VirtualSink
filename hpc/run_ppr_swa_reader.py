"""Frozen three-arm SWA reader diagnostic; no sinks-off or PPR run path."""
import argparse
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

from ppr_hf_reference import HFDecoder,load_hf_from_native,shared_state_digest
from ppr_sparse_reader import ARMS,ReaderState,install_reader
from ppr_clean_benchmark import materialize
from ppr_answer_readout import answer_line,normalize_answer,strict_normalize
from ppr_clean_analysis import paired_background_effect


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)


def prefix_digest(pairs):
    result=hashlib.sha256()
    for pair in pairs:
        for tensor in pair:result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def load(root):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('CUDA Slurm required')
    plan=json.loads((root/'protocol.json').read_text())
    for name,digest in json.loads((root/'source-sha256.json').read_text()).items():
        if sha(root/'release'/name)!=digest:raise ValueError('frozen source changed: '+name)
    parent=Path(plan['parent_root'])
    for name,digest in plan['parent_hashes'].items():
        if sha(parent/name)!=digest:raise ValueError('archived dependency changed: '+name)
    import transformers
    from transformers.models.qwen2 import modeling_qwen2
    if transformers.__version__!='4.51.3' or str(torch.__version__)!='2.6.0+cu124':raise ValueError('wrong runtime')
    if sha(modeling_qwen2.__file__)!=plan['hf_engine_sha256']:raise ValueError('HF engine changed')
    sys.path.insert(0,str(parent/'release/hpc'))
    old=importlib.import_module('run_ppr_clean');pp,data,tokenizer=old.verify(parent)
    runtime,native=old.load_model(pp)
    pairs=[(a.self_attn.frozen_sink_keys.detach().clone(),a.self_attn.frozen_sink_values.detach().clone()) for a in native.model.layers]
    hf,identity=load_hf_from_native(native);del native;gc.collect()
    if identity['shared_state_sha256']!=plan['hf_shared_state_sha256'] or prefix_digest(pairs)!=plan['prefix_sha256']:
        raise ValueError('shared weights or sink identity mismatch')
    return plan,data,tokenizer,hf,identity,pairs


def cache_digest(cache):
    result=hashlib.sha256()
    for tensors in (cache.key_cache,cache.value_cache,list(cache.reader_raw_keys.values())):
        for tensor in tensors:result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def storage_bytes(cache):
    return sum(t.numel()*t.element_size() for tensors in
        (cache.key_cache,cache.value_cache,list(cache.reader_raw_keys.values())) for t in tensors)


def cache_gate(hf,state):
    state.reset('local',256,(0,1),(1,33));state.phase='context'
    base=HFDecoder(hf);base.run([42]*256);checks={}
    digest=cache_digest(base.cache)
    for arm in ARMS:
        state.reset(arm,256,(0,1),(1,33));parallel=base.fork().run([43,44,45],True)
        state.reset(arm,256,(0,1),(1,33));fork=base.fork()
        for token in (43,44,45):cached=fork.run([token],True)
        torch.testing.assert_close(cached,parallel,atol=1e-4,rtol=1e-4)
        if cache_digest(base.cache)!=digest:raise ValueError('fork mutated shared SWA context')
        checks[arm]=float((cached-parallel).abs().max())
    return dict(passed=True,max_logit_error=checks,context_forks_unchanged=True)


def score(hf,state,base,arm,unit,cell,label,rendered,tokenizer,context_hash,context_seconds):
    groups=sorted({span['block'] for span in rendered['evidence']})
    facts=sorted({p for span in rendered['evidence'] for p in range(span['start'],span['end'])})
    state.reset(arm,cell['query_start'],groups,facts)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    decoder=base.fork();logits=decoder.run(rendered['input_ids'][cell['query_start']:],True)
    if not torch.isfinite(logits).all():raise ValueError('nonfinite question logits')
    torch.cuda.synchronize();question_seconds=time.monotonic()-started
    state.phase='candidate';logps=[];candidate_started=time.monotonic();candidate_tokens=0
    for target in unit['answer_tokens']:
        fork=decoder.fork();next_logits=logits;lp=0.
        for offset,token in enumerate(target):
            if not torch.isfinite(next_logits).all():raise ValueError('nonfinite candidate logits')
            lp+=float(next_logits[token]-next_logits.logsumexp(0))
            if offset+1<len(target):next_logits=fork.run([token],True);candidate_tokens+=1
        logps.append(lp);del fork
    torch.cuda.synchronize();candidate_seconds=time.monotonic()-candidate_started
    state.phase='generation';generation=decoder.fork();next_logits=logits;generated=[];terminated=False
    gen_started=time.monotonic();reason='token_cap';eos={tokenizer.token_to_id(s) for s in ('<|endoftext|>','<|im_end|>')}
    eos.discard(None)
    for step in range(16):
        if not torch.isfinite(next_logits).all():raise ValueError('nonfinite generated logits')
        token=int(next_logits.argmax());generated.append(token);ended=token in eos
        raw=tokenizer.decode(generated[:-1] if ended else generated,skip_special_tokens=False)
        answer,finished,why=answer_line(raw,ended=ended)
        if finished:terminated=True;reason=why;break
        if step<15:next_logits=generation.run([token],True)
    torch.cuda.synchronize();generation_seconds=time.monotonic()-gen_started;nll=-logps[label]
    if not math.isfinite(nll):raise ValueError('nonfinite NLL')
    question_traces=[t for t in state.traces if t['phase']=='question']
    selections=[s for t in question_traces for s in t['selections']]
    if arm=='local' and selections:raise ValueError('local baseline performed remote reads')
    expected=(state.last_layer-state.first_layer)*(cell['length']-cell['query_start']) if arm!='local' else 0
    if len(selections)!=expected:raise ValueError('missing/extra question retrieval layers or queries')
    if any(t['selections'] and not state.first_layer<=t['layer']<state.last_layer for t in state.traces):raise ValueError('remote reads in wrong layer')
    coverage=statistics.mean(x for s in selections for x in s['evidence_coverage']) if selections else 0.
    joint=statistics.mean(x for s in selections for x in s['joint_evidence']) if selections else 0.
    if arm=='oracle' and (coverage!=1 or joint!=1):raise ValueError('oracle did not retrieve both evidence blocks')
    ranks=[x for s in selections for group in s.get('evidence_ranks',[]) for x in group]
    probabilities=[x for s in selections for x in s.get('evidence_probability',[])]
    return dict(policy=arm,arm=arm,background=unit['id'],family=unit['family'],cell=cell['id'],label=label,training_seed=1729,
        factors={k:cell[k] for k in ('distractors','distance','fact_order','query_phase')},
        input_sha256=hashlib.sha256(json.dumps(rendered['input_ids'],separators=(',',':')).encode()).hexdigest(),
        shared_swa_context_sha256=context_hash,target_text=rendered['answer_text'],generated_ids=generated,
        raw_generated_text=raw,generated_text=answer,end_reason=reason,truncated=not terminated,
        generated_correct=normalize_answer(answer)==normalize_answer(rendered['answer_text']),
        strict_generated_correct=strict_normalize(answer)==strict_normalize(rendered['answer_text']),
        intermediate_entity_output=normalize_answer(answer)==normalize_answer(unit['bridge']),
        forced_choice_correct=max(range(8),key=logps.__getitem__)==label,candidate_logps=logps,
        answer_nll=nll,answer_token_nll=nll/len(rendered['answer_tokens']),
        question_evidence_coverage=coverage,question_joint_evidence=joint,
        mean_evidence_rank=statistics.mean(ranks) if ranks else None,
        mean_content_evidence_probability=statistics.mean(probabilities) if probabilities else None,
        question_sink_mass=statistics.mean(x for t in question_traces for head in t['sink_mass'] for x in head),
        question_evidence_attention_mass=statistics.mean(x for t in question_traces for head in t['evidence_mass'] for x in head),
        reconstruction_allclose=state.reconstruction_allclose,reconstruction_max_abs=state.reconstruction_max_abs,
        routing_calls_including_candidates=state.routing_calls,scanned_vectors_including_candidates=state.scanned_vectors,
        timing=dict(shared_context_seconds=context_seconds,question_seconds=question_seconds,candidate_seconds=candidate_seconds,
            generation_seconds=generation_seconds,total_with_context_seconds=context_seconds+time.monotonic()-started,
            candidate_tokens=candidate_tokens),
        storage=dict(cache_bytes=storage_bytes(generation.cache),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            policy='All historical rotated K, raw K, and V resident on GPU; no bounded-memory/optimized-serving claim'),
        trace=state.traces)


def expected_cases(data):
    for unit in data['units']:
        for order in ('value_first','relation_first'):
            cell=next(c for c in unit['cells'] if c['id']==f'd0-s6144-o{order}-q23')
            for label in unit['labels']:yield unit,cell,label


def report(root,data,rows):
    metrics=('generated_correct','strict_generated_correct','forced_choice_correct','answer_nll','answer_token_nll',
             'truncated','question_evidence_coverage','question_joint_evidence','question_sink_mass','question_evidence_attention_mass')
    expected={(arm,u['id'],c['id'],label) for u,c,label in expected_cases(data) for arm in ARMS}
    if len(rows)!=144 or {(r['arm'],r['background'],r['cell'],r['label']) for r in rows}!=expected:raise ValueError('incomplete/duplicate reader outcomes')
    for u,c,label in expected_cases(data):
        subset=[r for r in rows if (r['background'],r['cell'],r['label'])==(u['id'],c['id'],label)]
        if len({r['input_sha256'] for r in subset})!=1 or len({r['shared_swa_context_sha256'] for r in subset})!=1:
            raise ValueError('arm input/context mismatch')
    summaries={a:{f:{m:statistics.mean(float(r[m]) for r in rows if r['arm']==a and r['family']==f)
                    for m in metrics} for f in data['families']} for a in ARMS}
    by_order={o:{a:{f:{m:statistics.mean(float(r[m]) for r in rows if r['arm']==a and r['family']==f and r['factors']['fact_order']==o)
                    for m in metrics} for f in data['families']} for a in ARMS} for o in ('value_first','relation_first')}
    contrasts={f'{a}_minus_{b}':{m:paired_background_effect(rows,a,b,m) for m in metrics}
               for a,b in (('oracle','local'),('oracle','direct'),('direct','local'))}
    result=dict(complete=True,rows=144,backgrounds=12,training_replicates=1,summaries=summaries,by_fact_order=by_order,
        primary=contrasts['oracle_minus_local']['generated_correct'],contrasts=contrasts,
        minimum_useful_effect=.05,all_attention_reconstruction_within_tolerance=all(r['reconstruction_allclose'] for r in rows),
        max_attention_reconstruction_abs=max(r['reconstruction_max_abs'] for r in rows),
        confirmation=False,scope='Development SWA reader/selection diagnostic; frozen sinks in all arms; no PPR efficacy or streaming-efficiency claim')
    write(root/'REPORT.json',result)
    lines=['# Fixed-sink SWA: local, oracle and direct retrieval','',
        'All 144 outcomes, 12 backgrounds, both fact orders and one checkpoint. All arms use SWA during context construction and retain identical original frozen sinks.',
        '', '| Arm | Task | Generated | Forced choice | Gold sequence NLL | Evidence coverage | Both evidence blocks |',
        '|---|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        for f,s in summaries[a].items():lines.append(f"| {a} | {f} | {s['generated_correct']:.1%} | {s['forced_choice_correct']:.1%} | {s['answer_nll']:.4f} | {s['question_evidence_coverage']:.1%} | {s['question_joint_evidence']:.1%} |")
    lines+=['','Primary oracle-minus-local generated-answer contrast (background-clustered):',json.dumps(result['primary'],indent=2),'',
        'All per-order outcomes, exact outputs, attention/selection traces, timing and storage are retained. Labels/orders/heads/forwards are not independent replication. No automatic task-accuracy cutoff or PPR launch follows this report.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(root):
    start=time.monotonic();folder=root/'results';folder.mkdir(exist_ok=False)
    try:
        plan,data,tokenizer,hf,identity,pairs=load(root)
        state=ReaderState();install_reader(hf,pairs,state)
        write(root/'model-identity.json',dict(identity,prefix_sha256=prefix_digest(pairs)))
        write(root/'environment.json',dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
            tf32=torch.backends.cuda.matmul.allow_tf32,engine='HF 4.51.3 + gathered math-SDPA; SWA128 + four frozen slots'))
        write(folder/'cache-gate.json',cache_gate(hf,state));print('SWA_CACHE_GATE_PASSED',flush=True)
        rows=[];encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
        with (folder/'scores.jsonl').open('x') as stream:
            for unit,cell,label in expected_cases(data):
                rendered=materialize(unit,cell,label,encode)
                state.reset('local',cell['query_start'],(),());state.phase='context'
                torch.cuda.synchronize();context_started=time.monotonic();base=HFDecoder(hf)
                base.run(rendered['input_ids'][:cell['query_start']]);torch.cuda.synchronize()
                context_seconds=time.monotonic()-context_started;context_hash=cache_digest(base.cache)
                for arm in ARMS:
                    if time.monotonic()-start>plan['gpu_budget_seconds']-180:raise RuntimeError('registered budget exhausted; preserve incomplete study')
                    row=score(hf,state,base,arm,unit,cell,label,rendered,tokenizer,context_hash,context_seconds)
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();rows.append(row)
                    write(folder/'progress.json',dict(rows=len(rows),total=144,arm=arm,family=unit['family'],
                        fact_order=cell['fact_order'],last_seconds=row['timing']['total_with_context_seconds']))
                    print('SWA_READER_SCORED',len(rows),'of144',arm,unit['family'],cell['fact_order'],round(row['timing']['total_with_context_seconds'],2),flush=True)
                if cache_digest(base.cache)!=context_hash:raise ValueError('an arm mutated shared SWA context')
                del base
        if shared_state_digest(hf)!=identity['shared_state_sha256'] or prefix_digest(pairs)!=plan['prefix_sha256']:
            raise ValueError('weights or frozen sinks mutated')
        report(root,data,rows)
        write(folder/'complete.json',dict(complete=True,rows=len(rows),elapsed_seconds=time.monotonic()-start,
            scores_sha256=sha(folder/'scores.jsonl'),report_sha256=sha(root/'REPORT.json'),
            protocol_sha256=sha(root/'protocol.json'),source_sha256=sha(root/'source-sha256.json')))
        print('SWA_READER_COMPLETE',len(rows),flush=True)
    except BaseException as exc:
        write(folder/'FAILED.json',dict(type=type(exc).__name__,message=str(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):run(args.root)
