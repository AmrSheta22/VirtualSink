"""Ninety-six new middle-eight B/D evaluations; verified upper-eight reuse."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import ppr_bibalex_port as port


def historical(root,plan):
    for name,digest in plan['timing_inputs'].items():
        if port.sha(root/name)!=digest:raise ValueError('timing input changed: '+name)
    rows=[json.loads(s) for s in (root/'upper-BD.jsonl').read_text().splitlines()]
    if len(rows)!=96 or len({(r['condition'],r['background'],r['cell'],r['label']) for r in rows})!=96:
        raise ValueError('upper-eight B/D reference incomplete')
    return rows


def report(root,data,rows,old):
    from run_ppr_swa_reader import expected_cases,write
    from ppr_clean_analysis import paired_background_effect
    from ppr_reader_timing import CONDITIONS
    metrics=('generated_correct','strict_generated_correct','forced_choice_correct','answer_nll','answer_token_nll')
    expected={(a,u['id'],c['id'],l) for a in CONDITIONS for u,c,l in expected_cases(data)}
    for values in (rows,old):
        if len(values)!=96 or {(r['condition'],r['background'],r['cell'],r['label']) for r in values}!=expected:
            raise ValueError('incomplete/duplicate timing outcomes')
    combined=[]
    for schedule,values in (('upper',old),('middle',rows)):
        combined.extend(dict(r,schedule=schedule,policy=schedule+'_'+r['condition']) for r in values)
    policies=('upper_B','middle_B','upper_D','middle_D')
    summaries={a:{f:{m:statistics.mean(float(r[m]) for r in combined if r['policy']==a and r['family']==f)
                    for m in metrics} for f in data['families']} for a in policies}
    totals={a:{m:statistics.mean(float(r[m]) for r in combined if r['policy']==a) for m in metrics} for a in policies}
    by_order={o:{a:{f:{m:statistics.mean(float(r[m]) for r in combined if r['policy']==a and r['family']==f and r['factors']['fact_order']==o)
                    for m in metrics} for f in data['families']} for a in policies} for o in ('value_first','relation_first')}
    contrasts={f'{a}_minus_{b}':{m:paired_background_effect(combined,a,b,m) for m in metrics}
               for a,b in (('middle_B','upper_B'),('middle_D','upper_D'),('upper_D','upper_B'),('middle_D','middle_B'))}
    by_condition={a:{f:{m:paired_background_effect([r for r in combined if r['family']==f],'middle_'+a,'upper_'+a,m)
                         for m in metrics} for f in data['families']} for a in CONDITIONS}
    # Positive interaction means the new schedule reduces the local-copy gap.
    grouped={(r['policy'],r['background'],r['cell'],r['label']):r for r in combined};interaction=[]
    for r in rows:
        g={a:grouped[(a,r['background'],r['cell'],r['label'])] for a in policies}
        if r['condition']!='B':continue
        for policy in ('gap_reduction','zero'):
            v=dict(r,policy=policy)
            for m in metrics:v[m]=float(g['middle_B'][m])-float(g['upper_B'][m])-float(g['middle_D'][m])+float(g['upper_D'][m]) if policy=='gap_reduction' else 0.
            interaction.append(v)
    result=dict(complete=True,new_rows=96,reused_rows=96,independent_backgrounds=12,training_checkpoints=1,
        summaries=summaries,totals=totals,by_fact_order=by_order,contrasts=contrasts,per_family_schedule_effect=by_condition,
        primary=contrasts['middle_B_minus_upper_B']['generated_correct'],minimum_useful_effect=.05,
        gap_reduction={m:paired_background_effect(interaction,'gap_reduction','zero',m) for m in metrics},
        all_contexts_identical_to_reused_upper=all(r['context_replay']['passed'] for r in rows),
        all_schedule_budgets_passed=all(r['read_budget']['passed'] for r in rows),
        all_visibility_passed=all(r['visibility']['passed'] for r in rows),
        all_reconstruction_passed=all(r['reconstruction_allclose'] for r in rows),
        max_reconstruction_abs=max(r['reconstruction_max_abs'] for r in rows),confirmation=False,
        scope='Timing-only reader diagnostic; unchanged sinks. Reused development backgrounds/one checkpoint; no PPR efficacy or pure positional claim.')
    write(root/'REPORT.json',result)
    lines=['# Oracle read timing, fixed sinks','','96 new middle-eight outcomes; 96 verified upper-eight outcomes reused.',
        '', '| Schedule / condition | Whole answer | Strict | Forced choice | Gold sequence NLL |', '|---|---:|---:|---:|---:|']
    for a,s in totals.items():lines.append(f"| {a} | {s['generated_correct']:.2%} | {s['strict_generated_correct']:.2%} | {s['forced_choice_correct']:.2%} | {s['answer_nll']:.4f} |")
    lines+=['','Primary middle-B minus upper-B:',json.dumps(result['primary'],indent=2),'',
        'Each question/candidate/generation query gets two global blocks at eight layers. Actual total reads include generated-length differences and are recorded per phase.',
        'Strict and frozen normalized whole-answer scores, forced choice and NLL are all retained. No substring metric replaces an endpoint.',
        'Uncertainty is over twelve backgrounds, averaging labels/orders within each background, conditional on one checkpoint. Confirmation remains sealed.',
        'Earlier exposure improvement supports integration opportunity; a null result does not establish general incompetence or uniquely identify positional incompatibility.',
        'No automatic additional schedule, prompt, training, sink change or PPR launch.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def fixture(model,pairs):
    from ppr_reader_timing import middle_fixture
    out,errors=port.synthetic_outputs(model,pairs)
    out['middle_oracle'],errors['middle_oracle']=middle_fixture(model,pairs)
    return out,errors


def reference(root):
    import numpy as np
    port.configure();port.legacy_math()
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from run_ppr_swa_reader import write
    if str(torch.__version__)!='2.6.0+cu124':raise ValueError('original CPU reference runtime required')
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        plan,_,_,model,identity,pairs=port.assets(root,'cpu');historical(root,plan)
        out,errors=fixture(model,pairs)
        checks={}
        with np.load(root/'upper-reference.npz',allow_pickle=False) as archived:
            for arm in ('local','oracle','direct'):
                if not np.array_equal(out[arm],archived[arm]):raise ValueError('default upper-eight implementation differs from archived CPU fixture')
                checks[arm]=dict(bit_identical=True,max_abs=0.)
    np.savez_compressed(root/'cpu-reference.npz',**out)
    write(root/'cpu-reference.json',dict(torch=str(torch.__version__),identity=identity,fixture_sha256=port.sha(root/'cpu-reference.npz'),
        cache_errors=errors,archived_default_upper_parity=checks,scientific_cases=0,middle_layers=list(range(8,16))))
    print('TIMING_CPU_REFERENCE_AND_ARCHIVED_UPPER_PARITY_PASSED',flush=True)


def run(root):
    import numpy as np
    port.configure();port.legacy_math()
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from ppr_hf_reference import HFDecoder,shared_state_digest
    from ppr_sparse_reader import ReaderState,install_reader
    from ppr_reader_factorial import render,VisibilityGuard
    from ppr_reader_timing import CONDITIONS,ScheduleGuard
    from run_ppr_swa_reader import write,expected_cases,score,cache_digest,prefix_digest
    if str(torch.__version__)!='2.0.1+cu117' or not torch.cuda.is_available() or 'sm_37' not in torch.cuda.get_arch_list():
        raise ValueError('expected K80-compatible runtime')
    folder=root/'results';folder.mkdir(exist_ok=False);started=time.monotonic()
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        plan,data,tokenizer,hf,identity,pairs=port.assets(root,'cuda');old=historical(root,plan)
        references={(r['condition'],r['background'],r['cell'],r['label']):r for r in old}
        outputs,errors=fixture(hf,pairs);ref=json.loads((root/'cpu-reference.json').read_text())
        if port.sha(root/'cpu-reference.npz')!=ref['fixture_sha256']:raise ValueError('CPU reference changed')
        comparisons={}
        with np.load(root/'cpu-reference.npz',allow_pickle=False) as expected:
            for name,out in outputs.items():
                a=torch.from_numpy(out);b=torch.from_numpy(expected[name]);torch.testing.assert_close(a,b,atol=1e-4,rtol=1e-4)
                if int(a.argmax())!=int(b.argmax()):raise ValueError('CPU/GPU startup argmax mismatch')
                comparisons[name]=dict(passed=True,max_abs=float((a-b).abs().max()),argmax_match=True)
        write(root/'port-gate.json',dict(passed=True,cpu_gpu=comparisons,cache_errors=errors,scientific_cases=0))
        print('TIMING_UPPER_AND_MIDDLE_FULL_MODEL_PARITY_PASSED',flush=True)
        state=ReaderState(first_layer=8,last_layer=16);install_reader(hf,pairs,state)
        visibility=VisibilityGuard(hf,state);schedule=ScheduleGuard(hf,state)
        write(root/'model-identity.json',dict(identity,prefix_sha256=prefix_digest(pairs)))
        write(root/'environment.json',dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
            remote_layers=list(range(8,16)),engine='Same gathered math SDPA, SWA128, original four frozen sinks, two global oracle blocks'))
        encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
        deadline=float((root.parent/'allocation-start').read_text())+plan['total_allocation_cap_seconds']-180
        rows=[]
        try:
            with (folder/'scores.jsonl').open('x') as stream:
                for unit,cell,label in expected_cases(data):
                    for condition in CONDITIONS:
                        if time.time()>deadline:raise RuntimeError('registered allocation budget exhausted; retain incomplete study')
                        old_row=references[(condition,unit['id'],cell['id'],label)]
                        rendered=render(unit,cell,label,encode,condition)
                        if rendered['intervention']!=old_row['intervention']:raise ValueError('input/intervention changed from reused baseline')
                        schedule.reset();visibility.enabled=False;state.reset('local',cell['query_start'],(),());state.phase='context'
                        torch.cuda.synchronize();context_started=time.monotonic();base=HFDecoder(hf)
                        base.run(rendered['input_ids'][:cell['query_start']]);torch.cuda.synchronize()
                        context_seconds=time.monotonic()-context_started;context_hash=cache_digest(base.cache)
                        if context_hash!=old_row['shared_swa_context_sha256']:raise ValueError('context changed from verified upper-eight run')
                        visibility.reset(rendered,'cuda')
                        row=score(hf,state,base,'oracle',unit,cell,label,rendered,tokenizer,context_hash,context_seconds)
                        if row['input_sha256']!=old_row['input_sha256']:raise ValueError('input hash mismatch')
                        row.update(condition=condition,policy='middle_'+condition,schedule='middle',remote_layers=list(range(8,16)),
                            intervention=rendered['intervention'],visibility=visibility.finish(cell['length'],row['generated_ids']),
                            read_budget=schedule.finish(cell['query_start'],len(cell['query_tokens']),row['timing']['candidate_tokens'],len(row['generated_ids'])),
                            context_replay=dict(passed=True,upper_context_sha256=old_row['shared_swa_context_sha256']),
                            question_original_fact_attention_mass=row['question_evidence_attention_mass'])
                        stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();rows.append(row)
                        write(folder/'progress.json',dict(rows=len(rows),total=96,condition=condition,family=unit['family'],
                            fact_order=cell['fact_order'],last_seconds=row['timing']['total_with_context_seconds']))
                        print('TIMING_SCORED',len(rows),'of96',condition,unit['family'],cell['fact_order'],round(row['timing']['total_with_context_seconds'],2),flush=True)
                        visibility.enabled=False
                        if cache_digest(base.cache)!=context_hash:raise ValueError('score mutated shared prefill cache')
                        del base
            if shared_state_digest(hf)!=identity['shared_state_sha256'] or prefix_digest(pairs)!=plan['prefix_sha256']:
                raise ValueError('checkpoint or frozen sinks mutated')
            report(root,data,rows,old)
            write(folder/'complete.json',dict(complete=True,new_rows=96,reused_rows=96,elapsed_seconds=time.monotonic()-started,
                scores_sha256=port.sha(folder/'scores.jsonl'),report_sha256=port.sha(root/'REPORT.json'),
                protocol_sha256=port.sha(root/'protocol.json'),source_sha256=port.sha(root/'source-sha256.json')))
            print('READER_TIMING_COMPLETE',len(rows),flush=True)
        finally:schedule.close();visibility.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('reference','run'));p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    try:globals()[a.action](a.root)
    except BaseException as exc:
        (a.root/'TIMING-FAILED.json').write_text(json.dumps(dict(action=a.action,type=type(exc).__name__,message=str(exc)),indent=2)+'\n')
        raise
