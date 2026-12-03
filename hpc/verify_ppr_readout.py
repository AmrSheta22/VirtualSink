"""Independent raw-output and immutable-label audit for the readout amendment.

Run only on COMPLETE qualification/replication. No GPU calls, score rewriting,
threshold selection or confirmation access. Complements analyze_ppr_clean.py.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from analyze_ppr_clean import whole_answer_match,analyze


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_row(row,unit,cell,tokenizer):
    label=row['label'];target=unit['answer_texts'][label]
    if row['background']!=unit['id'] or row['family']!=unit['family'] or row['cell']!=cell['id']:
        raise ValueError('wrong immutable case')
    if row['target_text']!=target:raise ValueError('target differs from immutable dataset')
    if row['factors']!={k:cell[k] for k in ('distractors','distance','fact_order','query_phase')}:
        raise ValueError('factor mismatch')
    ids=row['generated_ids']
    if not 1<=len(ids)<=16 or any(type(i)!=int for i in ids):raise ValueError('bad unrestricted generation IDs')
    eos={tokenizer.token_to_id(t) for t in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
    content=ids[:-1] if ids[-1] in eos else ids
    decoded=tokenizer.decode(content,skip_special_tokens=False)
    if row['raw_generated_text']!=decoded:raise ValueError('raw decode mismatch')
    lines=decoded.replace('\r\n','\n').split('\n');answer='';blank=0
    for i,line in enumerate(lines):
        if line.strip():answer=line;break
        if i<len(lines)-1:
            blank+=1
            if blank>2:break
    if answer!=row['generated_text']:raise ValueError('answer parser mismatch')
    normalized=whole_answer_match(answer,target)
    strict=answer.strip().casefold()==target.strip().casefold()
    alias=whole_answer_match(answer,unit['bridge'])
    if (row['generated_correct'],row['strict_generated_correct'],row['intermediate_entity_output'])!=(normalized,strict,alias):
        raise ValueError('generation endpoint mismatch')
    lp=row['candidate_logps']
    if len(lp)!=8 or not all(math.isfinite(x) for x in lp):raise ValueError('invalid candidate scores')
    if row['forced_choice_correct']!=(max(range(8),key=lp.__getitem__)==label):raise ValueError('choice mismatch')
    if not math.isclose(row['answer_nll'],-lp[label],abs_tol=1e-9):raise ValueError('sequence NLL mismatch')
    if not math.isclose(row['answer_token_nll'],-lp[label]/len(unit['answer_tokens'][label]),abs_tol=1e-9):
        raise ValueError('token NLL mismatch')
    wanted={cell['value_block'],cell['relation_block']}
    traces=row['trace'];policy=row['policy']
    if policy in ('full_attention','near_full_attention'):
        if traces:raise ValueError('dense control has sparse trace')
    else:
        expected=list(range(24)) if policy=='whole_question_oracle' else list(range(16,24))
        if [r['layer'] for r in traces]!=expected:raise ValueError('missing layer trace')
        for layer in traces:
            if [r['position'] for r in layer['queries']]!=list(range(cell['query_start'],cell['length'])):
                raise ValueError('missing whole-question intervention')
            for q in layer['queries']:
                if q['query_feature_position']>q['position']:raise ValueError('future query feature')
                if q['eligible_blocks']!=(q['position']-127)//32:raise ValueError('wrong remote eligibility')
                for group,selected in enumerate(q['selected']):
                    if len(selected)!=2 or len(set(selected))!=2 or min(selected)<0 or max(selected)>=q['eligible_blocks']:
                        raise ValueError('remote budget/causality')
                    if policy=='whole_question_oracle' and set(selected)!=wanted:raise ValueError('oracle evidence mismatch')
                    coverage=len(set(selected)&wanted)/2
                    if q['evidence_coverage'][group]!=coverage or q['joint_evidence'][group]!=(wanted<=set(selected)):
                        raise ValueError('evidence metadata mismatch')


def verify(root,stage):
    from tokenizers import Tokenizer
    plan=json.loads((root/'protocol.json').read_text());done=json.loads((root/stage/'complete.json').read_text())
    if plan['answer_readout']!='whole-answer-v2' or not done['complete']:raise ValueError('wrong/incomplete study')
    if sha(root/'development.json')!=plan['development_sha256']:raise ValueError('data changed')
    if sha(root/stage/'scores.jsonl')!=done['scores_sha256']:raise ValueError('scores changed')
    if done['model_sha256']!=plan['parameter_sha256'] or done['prefix_sha256']!=plan['prefix_sha256']:
        raise ValueError('model or immutable sinks changed')
    if sha(root/'tokenizer.json')!=plan['tokenizer_sha256']:raise ValueError('tokenizer changed')
    data=json.loads((root/'development.json').read_text());units={u['id']:u for u in data['units']}
    tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
    count=0
    for row in map(json.loads,(root/stage/'scores.jsonl').read_text().splitlines()):
        unit=units[row['background']];cell=next(c for c in unit['cells'] if c['id']==row['cell'])
        audit_row(row,unit,cell,tokenizer);count+=1
    result=analyze(root,stage)  # also checks full case coverage and paired gate
    result.update(raw_output_audit_passed=True,raw_rows_audited=count,
        raw_auditor_sha256=sha(Path(__file__)),scientific_confirmation=False)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stage',choices=('qualification','replication'),default='qualification');args=parser.parse_args()
    path=args.root/args.stage/'INDEPENDENT-RAW-AUDIT.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(verify(args.root,args.stage),indent=2,allow_nan=False)+'\n')
    print('RAW_OUTPUT_AUDIT_COMPLETE',path)
