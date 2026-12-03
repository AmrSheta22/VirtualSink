"""Independent local identity and arithmetic checks for the gate intervention."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha256(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, original_report):
    plan=json.loads((root/'plan.json').read_text())
    report=json.loads((root/'REPORT.json').read_text())
    if sha256(original_report)!=plan['original_root_hashes']['REPORT.json']:
        raise ValueError('wrong original pilot report')
    previous=json.loads(original_report.read_text())
    original={r['identity']['case']['id']:r for r in previous['results']}
    expected={r['case']['id']:r for r in plan['cases']}
    if not report['complete'] or report['cases']!=18 or len(report['results'])!=18:
        raise ValueError('incomplete diagnostic')
    seen=set(); token_identity=None; errors=[]; controls=0
    for row in report['results']:
        case=row['case']; name=case['id']; folder=root/'results'/name
        if name not in expected or name in seen or case!=expected[name]['case']:
            raise ValueError('case coverage or identity mismatch')
        seen.add(name)
        if row!=json.loads((folder/'complete.json').read_text()): raise ValueError('report row mismatch')
        for field, filename in [('identity_sha256','identity.json'),('original_score_sha256','original.json'),
                                ('disabled_score_sha256','bias_disabled.json')]:
            if row[field]!=sha256(folder/filename): raise ValueError('result file hash mismatch')
        for field, filename in [('diagnostic_plan_sha256','plan.json'),('diagnostic_source_sha256','source-sha256.json')]:
            if row[field]!=sha256(root/filename): raise ValueError('diagnostic identity mismatch')
        if row['parameter_sha256_before']!=row['parameter_sha256_after']:
            raise ValueError('parameters changed')
        if row['prefix_sha256_before']!=row['prefix_sha256_after']:
            raise ValueError('prefix changed')
        if row['prefix_sha256_before']!=original[name]['final_prefix_sha256']:
            raise ValueError('canonical prefix mismatch')
        if row['original_adapter_sha256']!=expected[name]['file_hashes']['adapter.pt']:
            raise ValueError('wrong adapter')
        identity=json.loads((folder/'identity.json').read_text())
        if identity['case']!=case or identity['parameter_sha256']!=row['parameter_sha256_before']:
            raise ValueError('parameter/case identity file mismatch')
        if identity['original_root_hashes']!=plan['original_root_hashes']:
            raise ValueError('original root identity mismatch')
        tokens=identity['evaluation_token_sha256']
        if token_identity is None: token_identity=tokens
        if tokens!=token_identity: raise ValueError('input tokens differ between checkpoints')
        for mode,filename in [('original','original.json'),('bias_disabled','bias_disabled.json')]:
            if row['modes'][mode]!=json.loads((folder/filename).read_text()):
                raise ValueError('score file/report mismatch')
            for split,count in [('validation',4),('test',8)]:
                score=row['modes'][mode][split]; values=score['per_block_ce']
                if len(values)!=count or not all(math.isfinite(x) for x in values):
                    raise ValueError('loss coverage or finiteness')
                if abs(statistics.mean(values)-score['ce'])>1e-12:
                    raise ValueError('CE arithmetic')
                if abs(math.exp(score['ce'])-score['ppl'])>1e-10:
                    raise ValueError('perplexity arithmetic')
        for split in ['validation','test']:
            actual=row['modes']['original'][split]['per_block_ce']
            reference=original[name]['final_validation' if split=='validation' else 'test']['per_block_ce']
            error=max(abs(a-b) for a,b in zip(actual,reference));errors.append(error)
            if error>plan['reproduction_ce_atol']: raise ValueError('original score reproduction failed')
            delta=row['modes']['bias_disabled'][split]['ce']-row['modes']['original'][split]['ce']
            if abs(delta-row['deltas'][split])>1e-12: raise ValueError('paired delta arithmetic')
            if case['router']['gate']=='none':
                if actual!=row['modes']['bias_disabled'][split]['per_block_ce']:
                    raise ValueError('ungated no-op is not exactly reproducible')
        if case['router']['gate']=='none': controls+=1
    if seen!=set(expected) or controls!=3: raise ValueError('incomplete case/control coverage')
    for method,group in report['groups'].items():
        rows=sorted([r for r in report['results'] if r['case']['method']==method],key=lambda r:r['case']['seed'])
        if [r['case']['seed'] for r in rows]!=plan['seeds']: raise ValueError('seed coverage')
        for split in ['validation','test']:
            metric=group[split]; deltas=[r['deltas'][split] for r in rows]
            for field,mode in [('original_ce','original'),('disabled_ce','bias_disabled')]:
                if abs(statistics.mean(r['modes'][mode][split]['ce'] for r in rows)-metric[field])>1e-12:
                    raise ValueError('group score arithmetic')
            if abs(statistics.mean(deltas)-metric['mean_disabled_minus_original'])>1e-12:
                raise ValueError('group delta arithmetic')
            if metric['seed_deltas']!={str(r['case']['seed']):r['deltas'][split] for r in rows}:
                raise ValueError('seed delta mismatch')
            if metric['wins']!=sum(x<0 for x in deltas) or metric['ties']!=sum(x==0 for x in deltas):
                raise ValueError('win/tie arithmetic')
    gated=[r for r in report['results'] if r['case']['router']['gate']!='none']
    result=dict(passed=True,checkpoints=18,gated_checkpoints=15,ungated_controls=controls,
        original_reproduction_max_ce_error=max(errors),parameter_and_prefix_hashes_unchanged=True,
        same_scored_input_tokens=True,scored_sequence_evaluations=18*2*12,
        gated_checkpoints_improved_validation=sum(r['deltas']['validation']<0 for r in gated),
        gated_checkpoints_improved_test=sum(r['deltas']['test']<0 for r in gated),
        scope='Independent local result/hash/input/arithmetic checks. Remote run additionally rehashed original model/token/adapter assets and every live model parameter.')
    (root/'independent-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--original-report',type=Path,required=True);a=p.parse_args()
    print(json.dumps(verify(a.root,a.original_report),indent=2))
