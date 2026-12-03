"""Mechanism report with complete traces and paired-background interventions."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from run_ppr_sink_mechanism import sha,write
from ppr_sink_measurement import MODES


def report(root):
    plan=json.loads((root/'protocol.json').read_text());done=json.loads((root/'results/complete.json').read_text())
    if not done['complete']:raise ValueError('incomplete mechanism study')
    for key,path in [('scores_sha256',root/'results/scores.jsonl'),('protocol_sha256',root/'protocol.json'),('source_sha256',root/'source-sha256.json')]:
        if sha(path)!=done[key]:raise ValueError('mechanism evidence changed')
    parent=Path(plan['parent_root']);factorial=Path(plan['factorial_root'])
    data=json.loads((parent/'development.json').read_text());units={u['id']:u for u in data['units']}
    baseline=[json.loads(x) for x in (factorial/'results/scores.jsonl').read_text().splitlines()]
    cases=[r for r in baseline if r['arm']=='uptrained_on']
    expected={(m,r['background'],r['label'],r['policy']) for m in MODES for r in cases}
    rows=[json.loads(x) for x in (root/'results/scores.jsonl').read_text().splitlines()]
    if len(rows)!=192 or {(r['mode'],r['background'],r['label'],r['policy']) for r in rows}!=expected:raise ValueError('missing/duplicate measurement cases')
    sys.path.insert(0,str(parent/'release/hpc'));sys.path.insert(0,str(factorial/'release/hpc'))
    from ppr_checkpoint_sink_factorial import contrast
    from analyze_ppr_clean import whole_answer_match
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(parent/'tokenizer.json'));eos={tokenizer.token_to_id(x) for x in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
    reference={(r['background'],r['label'],r['policy'],r['arm']):r for r in baseline}
    head_tables={};layer0={};reconstruction=True;max_error=0.;replays=[]
    measurement_metrics=('sink_mass','real_mass','actual_evidence_union','actual_answer_union',
        'real_conditional_evidence_union','actual_far_answer','actual_near_answer','injection_norm','dilution_norm',
        'matched_state_clamped_sink_mass','matched_state_absolute_sink_mass')
    for row in rows:
        unit=units[row['background']];target=unit['answer_texts'][row['label']]
        if row['target_text']!=target or row['input_sha256']!=reference[(row['background'],row['label'],row['policy'],'uptrained_on')]['input_sha256']:
            raise ValueError('immutable input/target mismatch')
        ids=row['generated_ids'];raw=tokenizer.decode(ids[:-1] if ids[-1] in eos else ids,skip_special_tokens=False)
        if raw!=row['raw_generated_text'] or row['generated_correct']!=whole_answer_match(row['generated_text'],target):raise ValueError('raw/generation mismatch')
        if row['strict_generated_correct']!=(row['generated_text'].strip().casefold()==target.casefold()):raise ValueError('strict endpoint mismatch')
        if row['forced_choice_correct']!=(max(range(8),key=row['candidate_logps'].__getitem__)==row['label']):raise ValueError('canonical choice mismatch')
        nll=-row['candidate_logps'][row['label']]
        if not math.isclose(row['answer_nll'],nll,abs_tol=1e-9) or not math.isclose(row['answer_token_nll'],nll/len(unit['answer_tokens'][row['label']]),abs_tol=1e-9):raise ValueError('NLL mismatch')
        path=root/row['trace_file']
        if sha(path)!=row['trace_sha256']:raise ValueError('trace changed')
        with np.load(path,allow_pickle=False) as trace:
            mask=trace['phases']==0;last=np.nonzero(mask)[0][-1]
            cell=next(c for c in unit['cells'] if c['id']==row['cell'])
            if trace['sink_mass'].shape[:2]!=(24,14) or not np.array_equal(trace['positions'][mask],np.arange(cell['query_start'],cell['length'])):
                raise ValueError('incomplete layer/head/question traces')
            for name in trace.files:
                if not np.isfinite(trace[name]).all():raise ValueError('nonfinite trace')
            if not np.allclose(trace['sink_mass']+trace['real_mass'],1.,atol=1e-6):raise ValueError('attention mass not normalized')
            if row['mode']=='off' and np.max(np.abs(trace['sink_mass']))!=0:raise ValueError('off condition has sink mass')
            if row['mode'] in ('off','zero_value') and np.max(np.abs(trace['injection_norm']))!=0:raise ValueError('zero/off condition injects values')
            for name in measurement_metrics:
                observed=float(trace[name][:,:,last].mean())
                if not math.isclose(observed,row['measurement']['last_question'][name],abs_tol=1e-7):raise ValueError('measurement summary mismatch')
            if row['mode'] in ('clamped','zero_value'):
                layer0[(row['background'],row['label'],row['policy'],row['mode'])]=trace['sink_mass'][0][:,mask].copy()
            key=(row['mode'],row['policy'],row['family'])
            head_tables.setdefault(key,[]).append({name:trace[name][:,:,last].copy() for name in measurement_metrics})
        reconstruction &= row['measurement']['reconstruction_allclose'];max_error=max(max_error,row['measurement']['reconstruction_max_abs'])
        if row['replay'] is not None:replays.append(row['replay'])
    layer0_error=max(float(np.abs(value-layer0[(b,label,p,'zero_value')]).max())
        for (b,label,p,m),value in layer0.items() if m=='clamped')
    endpoints=('generated_correct','strict_generated_correct','forced_choice_correct','answer_nll','answer_token_nll',
        'sink_mass_last','evidence_mass_last','answer_mass_last','conditional_evidence_mass_last','injection_norm_last','dilution_norm_last')
    summaries={m:{p:{f:{k:statistics.mean(float(r[k]) for r in rows if r['mode']==m and r['policy']==p and r['family']==f)
                       for k in endpoints} for f in data['families']} for p in plan['input_policies']} for m in MODES}
    contrasts={p:{m:{metric:contrast(rows,{m:1,'clamped':-1},metric,p) for metric in endpoints}
                  for m in MODES if m!='clamped'} for p in plan['input_policies']}
    result=dict(complete=True,rows=192,backgrounds=12,adaptation_training_replicates=1,
        primary_far_zero_value_minus_clamped_nll=contrasts['full_attention']['zero_value']['answer_nll'],
        summaries=summaries,contrasts=contrasts,attention_reconstruction_allclose=bool(reconstruction),
        max_reconstruction_abs=max_error,layer0_clamped_zero_value_max_mass_delta=layer0_error,
        replay_generated_ids_equal=all(r['generated_ids_equal'] for r in replays),
        max_replay_candidate_logp_delta=max(r['max_candidate_logp_delta'] for r in replays),
        scores_sha256=done['scores_sha256'],elapsed_seconds=done['elapsed_seconds'],scientific_confirmation=False,
        scope='Full-attention frozen-sink mechanism diagnostic; same-state shadows versus live interventions distinguished; no PPR claim')
    if (root/'REPORT.json').exists():raise FileExistsError('report already exists')
    write(root/'REPORT.json',result)
    with (root/'LAYER-HEAD-MEASUREMENTS.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['mode','policy','family','layer','head',*measurement_metrics])
        for (mode,policy,family),values in head_tables.items():
            averages={name:np.stack([v[name] for v in values]).mean(0) for name in measurement_metrics}
            for layer in range(24):
                for head in range(14):writer.writerow([mode,policy,family,layer,head,*[float(averages[name][layer,head]) for name in measurement_metrics]])
    lines=['# Frozen-sink mechanism measurements','',
        'All192 live interventions completed on48 archived inputs,12 background units and one checkpoint. No PPR router or task-accuracy cutoff was used.',
        '', '| Condition | Far phrase generated | Far code generated | Far color generated | Far phrase sink mass | Far phrase evidence mass | Far phrase answer-token mass |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for mode in MODES:
        far=summaries[mode]['full_attention'];phrase=far['phrase_bridge']
        lines.append(f"| {mode} | {100*phrase['generated_correct']:.1f}% | {100*far['code_lookup']['generated_correct']:.1f}% | {100*far['color_bridge']['generated_correct']:.1f}% | {100*phrase['sink_mass_last']:.2f}% | {100*phrase['evidence_mass_last']:.3f}% | {100*phrase['answer_mass_last']:.3f}% |")
    lines+=['', 'Attention columns average final-question-token mass within each example across all layers/heads, then paired backgrounds; they are not independent head/token samples. Exact near/far fact roles, conditional-on-real evidence, generation and whole-question summaries are in scores/traces; full layer/head tables are in LAYER-HEAD-MEASUREMENTS.csv.',
        '', 'Primary far gold sequence NLL contrast, zero_value minus clamped (negative means improvement):',
        json.dumps(result['primary_far_zero_value_minus_clamped_nll'],indent=2),
        '',f"Attention output reconstruction within tolerance: {result['attention_reconstruction_allclose']}; maximum absolute error: {max_error:.8g}. Layer0 clamped/zero-value maximum sink-mass difference: {layer0_error:.8g}. Archived baseline/off generated-token replay: {result['replay_generated_ids_equal']}.",
        '', 'Value-zero and absolute-position outcomes are live nonlinear interventions; later Q/K may change. Matched-state positional masses compare identical current Q/K/V locally and are separately labelled. Mass association alone is not a causal explanation. Results are conditional on reused development inputs and one checkpoint. No PPR, bounded-memory or optimized-serving conclusion follows.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('SINK_MECHANISM_REPORT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();report(args.root)
