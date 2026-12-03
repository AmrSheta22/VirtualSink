"""Fixed-reader A/B/C/D diagnostic. Every condition uses the same oracle arm."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import ppr_bibalex_port as port


def report(root,data,rows):
    from run_ppr_swa_reader import write,expected_cases
    from ppr_clean_analysis import paired_background_effect
    from ppr_reader_factorial import CONDITIONS
    metrics=('generated_correct','strict_generated_correct','forced_choice_correct','answer_nll','answer_token_nll',
             'truncated','question_sink_mass','question_evidence_attention_mass')
    expected={(a,u['id'],c['id'],l) for a in CONDITIONS for u,c,l in expected_cases(data)}
    if len(rows)!=192 or {(r['condition'],r['background'],r['cell'],r['label']) for r in rows}!=expected:
        raise ValueError('incomplete/duplicate factorial')
    summaries={a:{f:{m:statistics.mean(float(r[m]) for r in rows if r['condition']==a and r['family']==f)
                    for m in metrics} for f in data['families']} for a in CONDITIONS}
    by_order={o:{a:{f:{m:statistics.mean(float(r[m]) for r in rows if r['condition']==a and r['family']==f and r['factors']['fact_order']==o)
                    for m in metrics} for f in data['families']} for a in CONDITIONS} for o in ('value_first','relation_first')}
    contrasts={f'{a}_minus_{b}':{m:paired_background_effect(rows,a,b,m) for m in metrics[:5]}
               for a,b in (('B','A'),('C','A'),('D','A'),('D','B'),('D','C'))}
    # Factorial interaction, averaged within each background by the same bootstrap.
    indexed={(r['condition'],r['background'],r['cell'],r['label']):r for r in rows};interaction_rows=[]
    for r in rows:
        if r['condition']!='A':continue
        group={a:indexed[(a,r['background'],r['cell'],r['label'])] for a in CONDITIONS}
        for name in ('interaction','zero'):
            v=dict(r,policy=name)
            for m in metrics[:5]:v[m]=float(group['D'][m])-float(group['B'][m])-float(group['C'][m])+float(group['A'][m]) if name=='interaction' else 0.
            interaction_rows.append(v)
    interactions={m:paired_background_effect(interaction_rows,'interaction','zero',m) for m in metrics[:5]}
    result=dict(complete=True,rows=192,independent_backgrounds=12,training_replicates=1,summaries=summaries,
        by_fact_order=by_order,primary=contrasts['B_minus_A']['generated_correct'],contrasts=contrasts,interaction=interactions,
        minimum_useful_effect=.05,confirmation=False,all_visibility_checks_passed=all(r['visibility']['passed'] for r in rows),
        all_A_replays_passed=all(r['historical_A_replay']['passed'] for r in rows if r['condition']=='A'),
        all_attention_reconstruction_within_tolerance=all(r['reconstruction_allclose'] for r in rows),
        max_attention_reconstruction_abs=max(r['reconstruction_max_abs'] for r in rows),
        scope='Exploratory reader competence; frozen sinks and oracle budget in every condition. Near-copy benefits do not isolate position; no PPR efficacy claim.')
    write(root/'REPORT.json',result)
    lines=['# Fixed-sink reader competence factorial','','| Condition | Family | Whole answer | Forced choice | Gold sequence NLL |',
           '|---|---|---:|---:|---:|']
    for a in CONDITIONS:
        for f,s in summaries[a].items():lines.append(f"| {a} | {f} | {s['generated_correct']:.1%} | {s['forced_choice_correct']:.1%} | {s['answer_nll']:.4f} |")
    lines+=['','Primary B minus A:',json.dumps(result['primary'],indent=2),'',
            'All three task families and both orders retained. Twelve backgrounds, one checkpoint; labels, orders, tokens, heads and forwards are not independent units.',
            'Near facts duplicate the original evidence: these are capability controls, not a pure position experiment.',
            'Exact and normalized whole-answer scores are unchanged. No answer-appears-somewhere rescue endpoint. Degenerate intervals from all-zero observations do not imply population certainty.',
            'B improvement motivates corrected-prompt direct versus oracle. D succeeds/B fails motivates remote-reader interface work. D fails motivates local one-hop copying then two-hop binding. Color-only improvement leaves phrase/code competence unresolved.',
            'No automatic routing, training or confirmation launch.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(root):
    import numpy as np
    port.configure();port.legacy_math()
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from ppr_hf_reference import HFDecoder,shared_state_digest
    from ppr_sparse_reader import ReaderState,install_reader
    from run_ppr_swa_reader import score,write,expected_cases,cache_digest,prefix_digest
    from ppr_reader_factorial import CONDITIONS,render,VisibilityGuard
    if str(torch.__version__)!='2.0.1+cu117' or not torch.cuda.is_available() or 'sm_37' not in torch.cuda.get_arch_list():
        raise ValueError('expected K80-compatible GPU runtime')
    folder=root/'results';folder.mkdir(exist_ok=False);started=time.monotonic()
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        plan,data,tokenizer,hf,identity,pairs=port.assets(root,'cuda')
        if port.sha(root/'historical-oracle.jsonl')!=plan['historical_oracle_sha256']:raise ValueError('A reference changed')
        references={(r['background'],r['cell'],r['label']):r for r in map(json.loads,(root/'historical-oracle.jsonl').read_text().splitlines())}
        if len(references)!=48:raise ValueError('missing historical oracle references')
        outputs,errors=port.synthetic_outputs(hf,pairs)
        ref=json.loads((root/'cpu-reference.json').read_text())
        if port.sha(root/'cpu-reference.npz')!=ref['fixture_sha256']:raise ValueError('CPU fixture changed')
        comparisons={}
        with np.load(root/'cpu-reference.npz',allow_pickle=False) as reference:
            for arm,actual in outputs.items():
                a=torch.from_numpy(actual);b=torch.from_numpy(reference[arm])
                torch.testing.assert_close(a,b,atol=1e-4,rtol=1e-4)
                if int(a.argmax())!=int(b.argmax()):raise ValueError('startup argmax mismatch')
                comparisons[arm]=dict(allclose=True,max_abs=float((a-b).abs().max()),argmax_match=True)
        write(root/'port-gate.json',dict(passed=True,cpu_gpu=comparisons,cache_errors=errors,scientific_cases=0))
        print('FACTORIAL_FULL_MODEL_PARITY_PASSED',flush=True)
        state=ReaderState();install_reader(hf,pairs,state);guard=VisibilityGuard(hf,state)
        write(root/'model-identity.json',dict(identity,prefix_sha256=prefix_digest(pairs)))
        write(root/'environment.json',dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
            engine='Unchanged gathered math SDPA, SWA128, four frozen sinks; all conditions oracle upper8/global2'))
        encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
        allocation_start=float((root.parent/'allocation-start').read_text());deadline=allocation_start+plan['total_allocation_cap_seconds']-240
        rows=[]
        try:
            with (folder/'scores.jsonl').open('x') as stream:
                for unit,cell,label in expected_cases(data):
                    for condition in CONDITIONS:
                        if time.time()>deadline:raise RuntimeError('registered allocation budget exhausted; preserve partial results')
                        rendered=render(unit,cell,label,encode,condition)
                        guard.enabled=False;state.reset('local',cell['query_start'],(),());state.phase='context'
                        torch.cuda.synchronize();context_started=time.monotonic();base=HFDecoder(hf)
                        base.run(rendered['input_ids'][:cell['query_start']]);torch.cuda.synchronize()
                        seconds=time.monotonic()-context_started;context_hash=cache_digest(base.cache)
                        guard.reset(rendered,'cuda')
                        row=score(hf,state,base,'oracle',unit,cell,label,rendered,tokenizer,context_hash,seconds)
                        row.update(policy=condition,condition=condition,intervention=rendered['intervention'],
                                   visibility=guard.finish(cell['length'],row['generated_ids']),
                                   question_original_fact_attention_mass=row['question_evidence_attention_mass'])
                        if condition=='A':
                            old=references[(unit['id'],cell['id'],label)]
                            for k in ('input_sha256','shared_swa_context_sha256','generated_ids','generated_correct','strict_generated_correct','forced_choice_correct'):
                                if row[k]!=old[k]:raise ValueError('A historical replay mismatch: '+k)
                            error=max(abs(x-y) for x,y in zip(row['candidate_logps'],old['candidate_logps']))
                            if error>1e-4:raise ValueError('A historical probability replay mismatch')
                            row['historical_A_replay']=dict(passed=True,max_candidate_logp_abs=error)
                        stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();rows.append(row)
                        write(folder/'progress.json',dict(rows=len(rows),total=192,condition=condition,family=unit['family'],
                            fact_order=cell['fact_order'],last_seconds=row['timing']['total_with_context_seconds']))
                        print('FACTORIAL_SCORED',len(rows),'of192',condition,unit['family'],cell['fact_order'],round(row['timing']['total_with_context_seconds'],2),flush=True)
                        guard.enabled=False
                        if cache_digest(base.cache)!=context_hash:raise ValueError('score mutated context cache')
                        del base
            if shared_state_digest(hf)!=identity['shared_state_sha256'] or prefix_digest(pairs)!=plan['prefix_sha256']:
                raise ValueError('checkpoint/sinks mutated')
            report(root,data,rows)
            write(folder/'complete.json',dict(complete=True,rows=len(rows),elapsed_seconds=time.monotonic()-started,
                scores_sha256=port.sha(folder/'scores.jsonl'),report_sha256=port.sha(root/'REPORT.json'),
                protocol_sha256=port.sha(root/'protocol.json'),source_sha256=port.sha(root/'source-sha256.json')))
            print('READER_FACTORIAL_COMPLETE',len(rows),flush=True)
        finally:guard.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    try:run(args.root)
    except BaseException as exc:
        (args.root/'FACTORIAL-FAILED.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc)),indent=2)+'\n')
        raise
