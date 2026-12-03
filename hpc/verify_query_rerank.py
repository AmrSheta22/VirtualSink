"""Collect compact evidence and independently audit the forward-only decision."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics
import torch
from bibalex_remote import connect

REPO=Path(__file__).resolve().parents[1]
LOCAL=REPO/'artifacts/swa-query-rerank-diagnostic-20261106-r2'
REMOTE='/cluster/users/alex116u1/data/swa-query-rerank-diagnostic-20261106-r2'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(xs):return statistics.mean(xs)


def collect(proof=False):
    client=connect();dest=LOCAL/'evidence'
    try:
        with client.open_sftp() as s:
            def fetch(name):
                path=dest/name;path.parent.mkdir(parents=True,exist_ok=True);s.get(REMOTE+'/'+name,str(path))
            for n in ['plan.json','source-sha256.json','probe.json','identity.json','frozen-prefix.pt','jobs.tsv','budget-benchmark.json','benchmark-inputs.pt']:
                try:fetch(n)
                except FileNotFoundError:pass
            for case in read(LOCAL/'plan.json')['cases']:
                base='results/'+case['id']
                try:attempts=s.listdir(REMOTE+'/'+base)
                except FileNotFoundError:continue
                for attempt in attempts:
                    if not attempt.startswith('attempt-'):continue
                    folder=base+'/'+attempt
                    for n in s.listdir(REMOTE+'/'+folder):
                        if n in ['config.json','progress.json','complete.json','FAILED.json','retrieval.json','coverage.json','final-prefix.pt']:
                            fetch(folder+'/'+n)
        if proof:
            code=r'''import hashlib,json
from pathlib import Path
r=Path(ROOT)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
identity=json.loads((r/'identity.json').read_text())
manifest=json.loads((r/'source-sha256.json').read_text())
out={'assets':{p:sha(p) for p in identity['assets']},'source':{p:sha(r/'release'/p) for p in manifest},'files':{},'root_files':{n:sha(r/n) for n in ['budget-benchmark.json','benchmark-inputs.pt'] if (r/n).exists()}}
for p in (r/'results').glob('*/attempt-*/complete.json'):
 names=['complete.json','config.json','retrieval.json','coverage.json','final-prefix.pt']
 out['files'][str(p.parent.relative_to(r))]={n:sha(p.parent/n) for n in names}
print(json.dumps(out))
'''.replace('ROOT',repr(REMOTE))
            command='/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python -c '+shlex.quote(code)
            _,out,_=client.exec_command(command);out.channel.set_combine_stderr(True);raw=out.read().decode()
            if out.channel.recv_exit_status():raise RuntimeError(raw)
            (dest/'remote-proof.json').write_text(json.dumps(json.loads(raw),indent=2)+'\n')
    finally:client.close()


def verify():
    root=LOCAL/'evidence';plan=read(LOCAL/'plan.json');probe=read(LOCAL/'probe.json')
    result=dict(complete=False,verified_methods=0,verified_probe_forwards=0,results=[],missing=[],failures=[],independent_proof_missing=[])
    if not (root/'identity.json').exists():
        result['missing']=['identity'];(LOCAL/'partial-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return
    identity=read(root/'identity.json');proof=read(root/'remote-proof.json') if (root/'remote-proof.json').exists() else None
    canonical=read(REPO/'artifacts/swa-diffusion-warmstart-20261104-r1/evidence/bibalex/identity.json')
    assert identity['assets']==canonical['assets'] and identity['manifest']==canonical['manifest']
    for n in ['plan.json','probe.json','source-sha256.json']:assert sha(root/n)==sha(LOCAL/n)
    assert identity['plan_sha256']==sha(root/'plan.json')
    assert identity['gate']['passed'] and identity['rerank_gate']['passed'] and identity['rerank_gate']['eta0_bitwise']
    assert sha(root/'frozen-prefix.pt')==identity['prefix_file_sha256']==plan['canonical_prefix_file_sha256']
    assert hashlib.sha256(json.dumps(probe,sort_keys=True,separators=(',',':')).encode()).hexdigest()==plan['probe_content_sha256']
    assert len(probe['groups'])==16 and {g['seed'] for g in probe['groups']}==set(plan.get('probe_background_seeds',[607,809,1009,1201]))
    if plan.get('joint_normalization'):assert identity['rerank_gate']['joint_full_wide_passed']
    if plan.get('block_routing'):
        assert identity['block_gate']['passed'] and identity['block_gate']['adjacent_native156_passed']
        for name,key in [('budget-benchmark.json','benchmark_sha256'),('benchmark-inputs.pt','benchmark_inputs_sha256')]:
            assert sha(root/name)==identity['block_gate'][key]
            if proof:assert proof['root_files'][name]==sha(root/name)
        benchmark=read(root/'budget-benchmark.json');assert benchmark['shape']==[1,14,512,64]
        assert benchmark['inputs_sha256']==sha(root/'benchmark-inputs.pt')
        inputs=torch.load(root/'benchmark-inputs.pt',map_location='cpu',weights_only=True)
        assert set(inputs)=={'q','k','v','sink_logits','sink_values'} and all(torch.isfinite(x).all() for x in inputs.values())
        assert all(inputs[k].shape==(1,14,512,64) for k in ['q','k','v'])
        assert inputs['sink_logits'].shape==(1,14,512,4) and inputs['sink_values'].shape==(14,4,64)
        base=sum(min(32,512-start)*(min(512,start+32)-max(0,start-124+1)) for start in range(0,512,32))
        expected_budget=dict(qk_dots_per_head=base+512*32,av_dots_per_head=base+512*36,
            precomputed_sink_qk_dots_per_head=512*4,remote_slots_issued=512*32,
            valid_physical_edges=sum(min(156,i+1) for i in range(512)))
        assert benchmark['matmul_budget']==expected_budget
        assert benchmark['core_matmul_flops']==2*14*64*(expected_budget['qk_dots_per_head']+expected_budget['av_dots_per_head'])
        for name,samples in benchmark['samples_seconds'].items():
            assert len(samples)==5 and all(math.isfinite(s) and s>0 for s in samples)
            assert statistics.median(samples)==benchmark['median_seconds'][name]
        assert set(benchmark['samples_seconds'])=={'native_swa156','split_adjacent156','shared_block156'}
        result['attention_budget_benchmark']=benchmark
    groups={g['id']:g for g in probe['groups']}
    for g in groups.values():
        assert len(g['template'])==512 and 511-g['label_position']==g['distance']
        assert g['fact_start']+g['label_offset']==g['label_position'] and g['fact_end']-g['fact_start']<=32
        cf=[]
        for c in probe['candidates']:
            row=g['template'].copy();row[g['label_position']]=c;cf.append(row)
        assert all([i for i,(a,b) in enumerate(zip(cf[0],r)) if a!=b]==[g['label_position']] for r in cf[1:])
    prefix=torch.load(root/'frozen-prefix.pt',map_location='cpu',weights_only=True)
    h=hashlib.sha256()
    for k,v in prefix:h.update(k.numpy().tobytes());h.update(v.numpy().tobytes())
    assert h.hexdigest()==identity['prefix_tensor_sha256']==plan['canonical_prefix_tensor_sha256']
    if proof:
        assert proof['source']==read(root/'source-sha256.json') and proof['assets']==identity['assets']
    for case in plan['cases']:
        base=root/'results'/case['id']
        result['failures'] += [str(p.relative_to(root)) for p in base.glob('attempt-*/FAILED.json')]
        completed=sorted(base.glob('attempt-*/complete.json'))
        if not completed:result['missing'].append(case['id']);continue
        assert len(completed)==1,'duplicate completed executions require explicit review'
        folder=completed[0].parent;r=read(folder/'complete.json');config=read(folder/'config.json')
        assert r['case']==config['case']==case and r['forwards']==272 and r['optimizer_updates']==config['optimizer_updates']==0
        assert config['trainable_parameters']==0 and config['parameter_count']==494054608
        for key,name in [('plan_sha256','plan.json'),('identity_sha256','identity.json'),('source_manifest_sha256','source-sha256.json')]:
            assert r[key]==config[key]==sha(root/name)
        for n,value in r['files'].items():assert sha(folder/n)==value
        key=folder.relative_to(root).as_posix()
        if proof and key in proof['files']:
            for n,value in proof['files'][key].items():assert sha(folder/n)==value
        else:result['independent_proof_missing'].append(case['id'])
        final=torch.load(folder/'final-prefix.pt',map_location='cpu',weights_only=True)
        assert len(final)==48
        for i,(k,v) in enumerate(prefix):
            for name,x in [('keys',k),('values',v)]:assert torch.equal(final[f'model.layers.{i}.self_attn.frozen_sink_{name}'],x)
        assert r['initial_prefix_sha256']==r['final_prefix_sha256']==identity['prefix_tensor_sha256']
        val=r['validation'];assert val['indices']==[2,3] and all(math.isfinite(x) for x in val['per_block_ce'])
        assert abs(mean(val['per_block_ce'])-val['ce'])<1e-12 and abs(math.exp(val['ce'])-val['ppl'])<1e-10
        retrieval=read(folder/'retrieval.json');rows=retrieval['rows'];missing=retrieval['missing']
        assert len(rows)==256 and len(missing)==16
        missing={x['group']:x for x in missing};assert set(missing)==set(groups)
        for x in missing.values():
            assert len(x['candidate_log_probs'])==len(x['full_log_probs'])==8
            assert all(math.isfinite(z) for z in x['candidate_log_probs']+x['full_log_probs'])
            assert abs(sum(math.exp(z) for z in x['candidate_log_probs'])-1)<1e-5
        assert {(x['group'],x['control'],x['truth']) for x in rows}=={(g,c,t) for g in groups for c in ['near','retrieval'] for t in range(8)}
        for x in rows:
            cp=x['candidate_log_probs'];truth=x['truth'];m=missing[x['group']]
            assert x['distance']==groups[x['group']]['distance'] and len(cp)==8 and all(math.isfinite(z) for z in cp)
            assert abs(sum(math.exp(z) for z in cp)-1)<1e-5
            assert x['correct']==int(max(range(8),key=lambda j:cp[j])==truth)
            assert math.isfinite(x['target_log_prob']) and x['target_log_prob']<=cp[truth]+1e-5
            assert abs(x['candidate_gain_over_missing']-(cp[truth]-m['candidate_log_probs'][truth]))<1e-12
            assert abs(x['full_gain_over_missing']-(x['target_log_prob']-m['full_log_probs'][truth]))<1e-12
        near=mean(x['correct'] for x in rows if x['control']=='near')
        assert near==r['near_accuracy']==retrieval['near_accuracy'] and r['qualified']==retrieval['qualified']==(near>=.75)
        for d,summary in r['distance_results'].items():
            subset=[x for x in rows if x['control']=='retrieval' and x['distance']==int(d)]
            assert len(subset)==summary['total']==32 and sum(x['correct'] for x in subset)==summary['correct']
            assert summary==retrieval['distance_results'][d] and summary['accuracy']==mean(x['correct'] for x in subset)
            assert abs(summary['candidate_gain']-mean(x['candidate_gain_over_missing'] for x in subset))<1e-12
        coverage=read(folder/'coverage.json');coverage_summary={}
        if case.get('routing',case['method'] in ('query_rerank','oracle_source')):
            assert len(coverage)==128
            assert {(x['group'],x['truth']) for x in coverage}=={(g,t) for g in groups for t in range(8)}
            for record in coverage:
                assert record['control']=='retrieval' and [x['layer'] for x in record['layers']]==list(range(24))
                source=groups[record['group']]['label_position']
                for layer in record['layers']:
                    for key in ['source_covered_by_head','source_weight_by_head','fact_covered_by_head','candidate_count_by_head']:assert len(layer[key])==14
                    assert all(0<=c<=32 for c in layer['candidate_count_by_head'])
                    assert all(math.isfinite(w) and 0<=w<=1+1e-6 for w in layer['source_weight_by_head'])
                    assert all(c or w==0 for c,w in zip(layer['source_covered_by_head'],layer['source_weight_by_head']))
                    if case.get('normalization')=='joint':
                        assert len(layer['remote_mass_by_head'])==len(layer['physical_gate_by_head'])==14
                        assert all(0<=a<=b+1e-5<=1+2e-5 for a,b in zip(layer['remote_mass_by_head'],layer['physical_gate_by_head']))
                    if record['truth']==0:
                        assert len(layer['candidates_by_head'])==len(layer['candidate_weights_by_head'])==14
                        for head,(indices,weights) in enumerate(zip(layer['candidates_by_head'],layer['candidate_weights_by_head'])):
                            assert len(indices)==len(weights)==32
                            active=[i for i in indices if i>=0];assert len(active)==len(set(active))==layer['candidate_count_by_head'][head]
                            assert all(265<=i<388 for i in active)
                            assert all(math.isfinite(w) and w>=0 and (i>=0 or w==0) for i,w in zip(indices,weights))
                            if case.get('normalization')=='joint':
                                assert abs(sum(weights)-layer['remote_mass_by_head'][head])<1e-5
                            else:assert abs(sum(weights)-(1 if active else 0))<1e-5
                            assert (source in active)==layer['source_covered_by_head'][head]
                            assert abs(sum(w for i,w in zip(indices,weights) if i==source)-layer['source_weight_by_head'][head])<1e-6
                        if case.get('candidate_mode') in ('block','adjacent') and case['method']!='oracle_source':
                            assert len(set(tuple(x) for x in layer['candidates_by_head']))==1
                            active=layer['candidates_by_head'][0]
                            assert len(active)==32 and all(b==a+1 for a,b in zip(active,active[1:]))
                            if case['candidate_mode']=='adjacent':assert active==list(range(356,388))
            for d in probe['distances']:
                subset=[x for x in coverage if groups[x['group']]['distance']==d]
                coverage_summary[str(d)]=dict(source_union=mean(any(any(l['source_covered_by_head']) for l in x['layers']) for x in subset),
                    fact_union=mean(any(any(l['fact_covered_by_head']) for l in x['layers']) for x in subset),
                    mean_source_weight=mean(w for x in subset for l in x['layers'] for w in l['source_weight_by_head']))
        else:assert coverage==[]
        result['results'].append(dict(method=case['method'],normalization=case.get('normalization'),validation=val,near_accuracy=near,
            qualified=r['qualified'],distances=r['distance_results'],coverage=coverage_summary,
            median_forward_seconds=r['median_forward_seconds']))
        result['verified_methods']+=1;result['verified_probe_forwards']+=272
    result['independent_proof_present']=proof is not None
    result['complete']=not result['missing'] and not result['independent_proof_missing'] and proof is not None
    if result['complete']:
        by={x['method']:x for x in result['results']};ds=plan['decision_rule']['remote_distances']
        reference=plan.get('training_reference','frozen_swa')
        acc=lambda m:mean(by[m]['distances'][str(d)]['accuracy'] for d in ds)
        measured=dict(near_min=min(by[m]['near_accuracy'] for m in [reference,'frozen_wide_swa','query_rerank']),
            wide_remote_accuracy=acc('frozen_wide_swa'),
            source_coverage=mean(by['query_rerank']['coverage'][str(d)]['source_union'] for d in ds),
            rerank_accuracy_improvement=acc('query_rerank')-acc(reference),
            validation_ce_increase=by['query_rerank']['validation']['ce']-by[reference]['validation']['ce'])
        rule=plan['decision_rule']
        conditions={k:measured[k]>=rule[k+'_min'] for k in ['source_coverage','rerank_accuracy_improvement']}
        conditions.update(near=measured['near_min']>=rule['near_accuracy_min'],
            wide=measured['wide_remote_accuracy']>=rule['wide_remote_accuracy_min'],
            validation=measured['validation_ce_increase']<=rule['validation_ce_increase_max'])
        result['decision']=dict(reference_method=reference,measured=measured,conditions=conditions,training_warranted=all(conditions.values()))
        finish_report(result)
    name='independent-verification.json' if result['complete'] else 'partial-verification.json'
    (LOCAL/name).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['results','attention_budget_benchmark']},indent=2));return result


def finish_report(result):
    lines=['# Query-aware rereading: forward-only diagnostic','',
        f'{len(result["results"])} pretrained FP32 Qwen methods; zero optimizer updates, identical frozen nonzero KV and fixed sink coordinates. Four fresh backgrounds per distance. No final language-model test evaluation.','',
        '| Method | Validation CE (blocks2/3) | Near accuracy | Retrieval96 | Retrieval160 | Retrieval232 | Retrieval320 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in result['results']:
        label=r['method']+(f' ({r["normalization"]})' if r.get('normalization') else '')
        lines.append(f'| {label} | {r["validation"]["ce"]:.6f} | {r["near_accuracy"]:.3f} | '+' | '.join(f'{r["distances"][str(d)]["accuracy"]:.3f}' for d in [96,160,232,320])+' |')
    lines+=['','Oracle source positions are provided ONLY to the oracle control at the final query, within the same two-hop support. Its results are not deployable performance.','',
        '| Method | Distance | Source-token coverage across heads/layers | Any fact-token coverage | Mean source attention weight per head/layer |',
        '|---|---:|---:|---:|---:|']
    for r in result['results']:
        for d,c in r['coverage'].items():lines.append(f'| {r["method"]} | {d} | {c["source_union"]:.3f} | {c["fact_union"]:.3f} | {c["mean_source_weight"]:.6f} |')
    if 'attention_budget_benchmark' in result:
        bench=result['attention_budget_benchmark'];budget=bench['matmul_budget']
        lines+=['','## Attention budget and bounded core timing','',
            f'Block routing and split-adjacent SWA156 each issue {budget["qk_dots_per_head"]} QK dots and {budget["av_dots_per_head"]} attention-value dots per head over512 positions, including padding. Shared precomputed frozen-key scores add {budget["precomputed_sink_qk_dots_per_head"]} QK dots per head outside the timed region. Valid physical edges per head are {budget["valid_physical_edges"]}, exactly causal SWA156. At14 heads x64 dimensions, the timed-region attention dot-product work is {bench["core_matmul_flops"]} FLOPs per input for both split methods.',
            '',
            'This excludes selection, normalization and other elementwise FLOPs; total compute is NOT equal. Older KV/cache storage is not matched or benchmarked. Timings below include actual selection/normalization overhead for identical precomputed inputs in one K80 allocation; native SWA is also shown to expose split-backend overhead. QKV/O projections and FFN are excluded. Five alternating rounds, three calls per sample. No serving or training-throughput claim.','',
            '| Core implementation | Median milliseconds |','|---|---:|']
        for name,seconds in bench['median_seconds'].items():lines.append(f'| {name} | {seconds*1000:.3f} |')
    lines+=['','## Predeclared training decision','',json.dumps(result['decision'],indent=2),'',
        f'All{result["verified_probe_forwards"]} probe forwards,{len(result["results"])*256} retrieval/near rows and{len(result["results"])*16} missing-input rows verified. Source/model/data hashes, plan and probe identity, exact frozen KV tensors, probability normalization, gains, candidate examples and decision arithmetic checked independently. Full model logits and all intermediate selection inputs were not independently replayed.','',
        'Coverage measures final-query candidate inclusion, not whole-model causal attribution. Four backgrounds are the natural paired units, not independent answer labels. Prototype timings include instrumentation and unoptimized candidate selection; this is not a streaming/cache-saving or speed result. If the fixed decision fails, no training sweep is authorized by the protocol.']
    if not result['decision']['training_warranted']:
        by={r['method']:r for r in result['results']}
        remote=[160,232]
        pooled=lambda m:mean(by[m]['distances'][str(d)]['accuracy'] for d in remote)
        configuration='joint-normalization pretrained configuration' if by['query_rerank'].get('normalization')=='joint' else 'pretrained eta0.1 configuration'
        lines+=['','## Interpretation','',
            f'Query reranking recovered the source color into at least one final-query head/layer candidate set on {result["decision"]["measured"]["source_coverage"]*100:.3f}% of the remote examples, with pooled accuracy {pooled("query_rerank")*100:.3f}%. The position oracle reached {pooled("oracle_source")*100:.3f}%, versus {pooled("frozen_wide_swa")*100:.3f}% for ordinary wide attention. These findings apply to the fixed {configuration}.',
            '',
            'Candidate inclusion is not sufficient evidence of successful use. These observations do not identify a unique downstream cause or establish an upper bound on trained query-aware retrieval. The source-position oracle is not a perfect output oracle.',
            '',
            'All methods passed128/128 near-copy controls. Query reranking changed two-block validation CE by '+f'{result["decision"]["measured"]["validation_ce_increase"]:+.6f}'+', which is not a held-out test quality or convergence result. No optimizer update or final-test evaluation was performed. Conditional training was not launched because these fixed conditions failed: '+', '.join(k for k,v in result['decision']['conditions'].items() if not v)+'.',
            '',
            'Frozen plan, source archive, raw evidence and any execution-recovery records preserve the release history. Earlier fixed-mixture outcomes are not reclassified by a newer operator design.']
    (LOCAL/'FINAL-RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collect',action='store_true');p.add_argument('--proof',action='store_true');a=p.parse_args()
    if a.collect:collect(a.proof)
    verify()
