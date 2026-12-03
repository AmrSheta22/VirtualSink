"""Complete-case factorial report, immutable targets and background inference."""
import argparse
import importlib
import json
import math
from pathlib import Path
import statistics
import sys

from ppr_checkpoint_sink_factorial import ARMS,METRICS,CONTRASTS,validate_rows,contrast
from run_ppr_checkpoint_sink import sha,write


def report(root):
    plan=json.loads((root/'protocol.json').read_text());done=json.loads((root/'results/complete.json').read_text())
    if not done['complete']:raise ValueError('incomplete factorial')
    for key,path in [('scores_sha256',root/'results/scores.jsonl'),('protocol_sha256',root/'protocol.json'),
                     ('source_sha256',root/'source-sha256.json'),('checkpoint_differences_sha256',root/'checkpoint-differences.json')]:
        if sha(path)!=done[key]:raise ValueError('factorial evidence changed: '+key)
    parent=Path(plan['parent_root']);audit=Path(plan['audit_root'])
    if sha(parent/'development.json')!=plan['parent_hashes']['development.json']:raise ValueError('inputs changed')
    if sha(audit/'results/comparisons.jsonl')!=plan['audit_hashes']['results/comparisons.jsonl']:raise ValueError('reference changed')
    data=json.loads((parent/'development.json').read_text());units={u['id']:u for u in data['units']}
    archived=[json.loads(s) for s in (parent/'qualification/scores.jsonl').read_text().splitlines()]
    archived=[r for r in archived if r['policy'] in ('full_attention','near_full_attention')]
    expected={(a,r['background'],r['label'],r['policy']) for a in ARMS for r in archived}
    rows=[json.loads(s) for s in (root/'results/scores.jsonl').read_text().splitlines()];validate_rows(rows,expected)
    reference={(r['background'],r['label'],r['policy']):r for r in map(json.loads,(audit/'results/comparisons.jsonl').read_text().splitlines())}
    sys.path.insert(0,str(parent/'release/hpc'))
    matcher=importlib.import_module('analyze_ppr_clean').whole_answer_match
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(parent/'tokenizer.json'))
    eos={tokenizer.token_to_id(t) for t in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
    for row in rows:
        unit=units[row['background']];target=unit['answer_texts'][row['label']]
        if row['target_text']!=target:raise ValueError('target differs from immutable dataset')
        if row['input_sha256']!=reference[(row['background'],row['label'],row['policy'])]['input_sha256']:
            raise ValueError('factorial input mismatch')
        ids=row['generated_ids'];raw=tokenizer.decode(ids[:-1] if ids[-1] in eos else ids,skip_special_tokens=False)
        if raw!=row['raw_generated_text']:raise ValueError('raw output mismatch')
        blanks=0;line=''
        for i,x in enumerate(raw.replace('\r\n','\n').split('\n')):
            if x.strip():line=x;break
            blanks+=1
            if blanks>2:break
        if line!=row['generated_text']:raise ValueError('parsed output mismatch')
        if row['generated_correct']!=matcher(line,target) or row['strict_generated_correct']!=(line.strip().casefold()==target.casefold()):
            raise ValueError('generated endpoint mismatch')
        if row['intermediate_entity_output']!=matcher(line,unit['bridge']):raise ValueError('alias endpoint mismatch')
        if row['forced_choice_correct']!=(max(range(8),key=row['candidate_logps'].__getitem__)==row['label']):raise ValueError('choice mismatch')
        nll=-row['candidate_logps'][row['label']]
        if not math.isclose(row['answer_nll'],nll,abs_tol=1e-9) or not math.isclose(row['answer_token_nll'],nll/len(unit['answer_tokens'][row['label']]),abs_tol=1e-9):
            raise ValueError('NLL mismatch')
    summaries={}
    for arm in ARMS:
        summaries[arm]={}
        for policy in plan['input_policies']:
            summaries[arm][policy]={}
            for family in data['families']:
                subset=[r for r in rows if r['arm']==arm and r['policy']==policy and r['family']==family]
                summaries[arm][policy][family]=dict(rows=len(subset),backgrounds=len({r['background'] for r in subset}),
                    **{k:statistics.mean(float(r[k]) for r in subset) for k in METRICS+('truncated','intermediate_entity_output')})
    contrasts={p:{name:{metric:contrast(rows,c,metric,p) for metric in METRICS}
                    for name,c in CONTRASTS.items()} for p in plan['input_policies']}
    replays=[r['uptrained_on_replay'] for r in rows if r['arm']=='uptrained_on']
    result=dict(complete=True,rows=192,backgrounds=12,adaptation_training_replicates=1,
        primary=contrasts['full_attention']['interaction']['generated_correct'],summaries=summaries,contrasts=contrasts,
        uptrained_on_token_replay=all(r['generated_ids_equal'] for r in replays),
        max_uptrained_on_reference_candidate_logp_delta=max(r['max_candidate_logp_delta'] for r in replays),
        scores_sha256=done['scores_sha256'],elapsed_seconds=done['elapsed_seconds'],
        scientific_confirmation=False,scope='Exploratory fixed checkpoint/sink diagnostic; no75percent task gate, PPR test or model-selection claim')
    if (root/'REPORT.json').exists():raise FileExistsError('report already exists')
    write(root/'REPORT.json',result)
    lines=['# Checkpoint x frozen-sink diagnostic','',
        'All four conditions ran on the same48 archived near/far inputs. Twelve background units, one fixed adaptation seed. No task-accuracy cutoff was used.',
        '', '| Weights/sinks | Access | Task | Generated | Strict | Choice | Sequence NLL | Token NLL |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for policy in plan['input_policies']:
            for family,v in summaries[arm][policy].items():
                lines.append(f"| {arm} | {policy} | {family} | {100*v['generated_correct']:.1f}% | {100*v['strict_generated_correct']:.1f}% | {100*v['forced_choice_correct']:.1f}% | {v['answer_nll']:.4f} | {v['answer_token_nll']:.4f} |")
    lines+=['', 'Primary FAR accuracy interaction, (uptrained_on-uptrained_off)-(pretrained_on-pretrained_off):',
        json.dumps(result['primary'],indent=2),'',
        f"Uptrained/sinks-on generated-token replay against the independently audited run: {result['uptrained_on_token_replay']}. Maximum canonical log-probability difference: {result['max_uptrained_on_reference_candidate_logp_delta']:.8g}.",
        '', 'All paired sink/weight effects, near-copy counterparts and NLL/choice contrasts are in REPORT.json. Positive accuracy effects are improvements; positive NLL effects are deteriorations. Intervals resample whole paired backgrounds within task families, conditional on one adaptation checkpoint. This is not sealed confirmation, a PPR result, or a serving/memory result.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('CHECKPOINT_SINK_REPORT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();report(args.root)
