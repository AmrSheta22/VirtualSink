"""Independent complete-case Stage-A analysis; never selects confirmation arms.

Confidence intervals cluster every factorial cell and label in its background.
The single training seed is explicitly conditional, not a second sample axis.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics

METRICS=('forced_choice_correct','generated_correct','answer_nll','answer_token_nll')


def whole_answer_match(text,target):
    """Independent grammar of accepted surfaces; no runner/parser imports."""
    target=re.escape(target.strip().casefold());ws=r'[ \t]*'
    alternatives=[target,target+ws+r'\.']
    for quote in ('"',"'",'`'):
        q=re.escape(quote)
        base=q+ws+target+ws+q
        alternatives += [base,base+ws+r'\.',q+ws+target+ws+r'\.'+ws+q]
    return re.fullmatch('(?:'+'|'.join(alternatives)+')',text.strip().casefold()) is not None


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def clustered_summary(rows,draws=10000):
    metrics=METRICS+tuple(k for k in ('strict_generated_correct','intermediate_entity_output','truncated')
                         if all(k in row for row in rows))
    by={}
    for row in rows:
        by.setdefault(row['background'],[]).append(row)
    values={b:{k:statistics.mean(float(r[k]) for r in v) for k in metrics} for b,v in by.items()}
    ids=sorted(values);rng=random.Random(830001);result={}
    samples={k:[] for k in metrics}
    for _ in range(draws):
        selected=rng.choices(ids,k=len(ids))
        for k in metrics:samples[k].append(statistics.mean(values[b][k] for b in selected))
    for k in metrics:
        samples[k].sort()
        result[k]=dict(mean=statistics.mean(v[k] for v in values.values()),
            exploratory_background_interval95=[samples[k][int(.025*draws)],samples[k][min(draws-1,int(.975*draws))]])
    return dict(backgrounds=len(by),rows=len(rows),training_seeds=1,metrics=result,
                scope='Exploratory, conditional on checkpoint1729; backgrounds are units, not forwards.')


def analyze(root,stage='qualification'):
    done=json.loads((root/stage/'complete.json').read_text());plan=json.loads((root/'protocol.json').read_text())
    if not done['complete'] or sha(root/stage/'scores.jsonl')!=done['scores_sha256']:raise ValueError('incomplete or changed scores')
    if sha(root/'protocol.json')!=done['protocol_sha256'] or sha(root/'source-sha256.json')!=done['source_sha256']:
        raise ValueError('release identity')
    data=json.loads((root/'development.json').read_text())
    if sha(root/'development.json')!=plan['development_sha256']:raise ValueError('data changed')
    policies=plan['qualification_policies'] if stage=='qualification' else plan['direct_policies']
    expected={(p,u['id'],c['id'],label) for p in policies for u in data['units'] for c in u['cells']
              for label in u['labels'] if stage!='qualification' or c['id']=='d0-s6144-ovalue_first-q23'}
    rows=[json.loads(line) for line in (root/stage/'scores.jsonl').read_text().splitlines()]
    repaired=plan.get('answer_readout')=='whole-answer-v2'
    actual={(r['policy'],r['background'],r['cell'],r['label']) for r in rows}
    if actual!=expected or len(rows)!=len(expected):raise ValueError('missing/duplicate cells')
    for row in rows:
        if len(row['candidate_logps'])!=8 or not all(math.isfinite(v) for v in row['candidate_logps']):raise ValueError('bad sequence probabilities')
        choice=max(range(8),key=row['candidate_logps'].__getitem__)==row['label']
        strict=row['generated_text'].strip().casefold()==row['target_text'].strip().casefold()
        generated=whole_answer_match(row['generated_text'],row['target_text']) if repaired else strict
        if row['forced_choice_correct']!=choice or row['generated_correct']!=generated:raise ValueError('endpoint arithmetic')
        if repaired and row['strict_generated_correct']!=strict:raise ValueError('strict endpoint arithmetic')
        if not math.isclose(row['answer_nll'],-row['candidate_logps'][row['label']],abs_tol=1e-9):raise ValueError('NLL')
    summaries={p:{f:clustered_summary([r for r in rows if r['policy']==p and r['family']==f])
                   for f in data['families']} for p in policies}
    result=dict(complete=True,stage=stage,summaries=summaries,rows=len(rows),
        evidence_sha256=sha(root/stage/'scores.jsonl'),protocol_sha256=sha(root/'protocol.json'),
        analysis_source_sha256=sha(Path(__file__)),scientific_confirmation=False)
    if stage=='qualification':
        if repaired:
            result['competence_screen_passed']=all(summaries['near_full_attention'][f]['metrics']['generated_correct']['mean']>=.75 and
                max(summaries[p][f]['metrics']['generated_correct']['mean'] for p in ('full_attention','whole_question_oracle'))>=.75
                for f in data['families'])
        else:
            result['competence_screen_passed']=all(max(summaries[p][f]['metrics']['generated_correct']['mean']
                for p in ('full_attention','near_copy'))>=.75 for f in data['families'])
        if result['competence_screen_passed']!=done['competence_screen_passed']:raise ValueError('screen mismatch')
        result['decision']='Proceed to direct replication only' if result['competence_screen_passed'] else 'Stop; repair task/model competence before router conclusions'
    else:
        import sys
        sys.path.insert(0,str(Path(__file__).parent))
        from ppr_clean_analysis import paired_background_effect
        result['exploratory_contrasts']={p:{k:paired_background_effect(rows,p,'mean_stale',metric=k)
            for k in METRICS} for p in policies if p!='mean_stale'}
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stage',choices=('qualification','replication'),default='qualification');args=parser.parse_args()
    path=args.root/args.stage/'INDEPENDENT-ANALYSIS.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(analyze(args.root,args.stage),indent=2,allow_nan=False)+'\n')
    print('EXPLORATORY_ANALYSIS_WRITTEN',path)
