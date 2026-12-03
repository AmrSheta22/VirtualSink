"""Reconstruct saved outcomes and position confounding; no harness imports."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(artifacts):
    evidence={}
    for name in ('tokenmax-pair-20261106-r1','anchored-tokenmax-20261106-r1'):
        root=artifacts/name; report=json.loads((root/'REPORT.json').read_text())
        data=json.loads((root/'dataset.json').read_text());table={}
        for policy,result in report['results'].items():
            folder=root/'results'/policy;identity=json.loads((folder/'complete.json').read_text())
            if sha(folder/'scores.jsonl')!=identity['scores_sha256']:raise ValueError('historical scores changed')
            rows=[json.loads(line) for line in (folder/'scores.jsonl').read_text().splitlines()]
            if len(rows)!=96 or len({(r['base_group'],r['truth']) for r in rows})!=96:raise ValueError('coverage')
            actual=dict(choice_accuracy=statistics.mean(r['choice_correct'] for r in rows),
                greedy_accuracy=statistics.mean(r['greedy_correct'] for r in rows),
                answer_nll=statistics.mean(r['answer_nll'] for r in rows))
            if not all(math.isclose(v,result[k],abs_tol=1e-12) for k,v in actual.items()):raise ValueError('report mismatch')
            table[policy]=dict(actual,correct=sum(r['choice_correct'] for r in rows),
                unrestricted_next_token_correct=sum(r['greedy_correct'] for r in rows),
                backgrounds=len({r['base_group'] for r in rows}),forwards=len(rows))
        confound={}
        for group in data['groups']:
            key='distractor' if group['interference'] else 'neutral'
            span={s['kind']:s['block'] for s in group['evidence']}
            confound.setdefault(key,set()).add((span['value'],span['relation']))
        evidence[name]=dict(report_sha256=sha(root/'REPORT.json'),dataset_sha256=sha(root/'dataset.json'),
            outcomes=table,positions={k:sorted(v) for k,v in confound.items()},
            distractor_effect_identifiable=bool(confound['distractor']&confound['neutral']))
    evidence['decision']='No demonstrated PPR advantage. Pause complexity; qualify repaired tasks and replicate direct retrieval first.'
    evidence['interpretation']='Execution reconstruction is not scientific confirmation. Historical distractor/position contrasts are confounded. Generated multi-token answer accuracy was not measured in those studies.'
    return evidence


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--artifacts',type=Path,default=Path('artifacts'))
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=audit(args.artifacts);args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('HISTORY_RECONSTRUCTED',args.output)
