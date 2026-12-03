"""Independent local verification of the matched training/evaluation evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from evaluate_ppr_gate_crossover import validate_scores
from ungated_selector_plan import validate_matched_plan


def sha256(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root,original_root):
    follow=json.loads((root/'followup-plan.json').read_text())
    plan=json.loads((root/'plan.json').read_text())
    original_plan=json.loads((original_root/'plan.json').read_text())
    previous=json.loads((original_root/'REPORT.json').read_text())
    original={r['identity']['case']['id']:r for r in previous['results']}
    validate_matched_plan(plan,original_plan,follow['extra_blocks'])
    for name in ['REPORT.json','plan.json','source-sha256.json','assets-sha256.json']:
        if sha256(original_root/name)!=follow['original_root_hashes'][name]:raise ValueError('original identity mismatch')
    report=json.loads((root/'REPORT.json').read_text())
    if not report['complete'] or report['training_cases']!=6 or report['evaluation_cases']!=9:
        raise ValueError('incomplete experiment')
    training={r['identity']['case']['id']:r for r in report['training_results']}
    if set(training)!={c['id'] for c in plan['cases']}:raise ValueError('training coverage mismatch')
    reproduced=0
    for case in plan['cases']:
        folder=root/'results'/case['id']/'attempt-1';row=training[case['id']]
        if row!=json.loads((folder/'complete.json').read_text()):raise ValueError('training report row mismatch')
        if row['identity']['case']!=case or row['steps']!=24 or row['input_tokens']!=12288:
            raise ValueError('training budget mismatch')
        if row['identity']['plan_sha256']!=sha256(root/'plan.json'):raise ValueError('wrong training plan')
        for field,name in [('config_sha256','config.json'),('metrics_sha256','metrics.jsonl')]:
            if row[field]!=sha256(folder/name):raise ValueError('training evidence hash mismatch')
        if row['final_prefix_sha256']!=row['identity']['prefix_tensor_sha256']:
            raise ValueError('prefix mutated')
        expected_prefix=next(iter(original.values()))['final_prefix_sha256']
        if row['final_prefix_sha256']!=expected_prefix:raise ValueError('wrong canonical prefix')
        order=plan['training_order'][str(case['seed'])]
        order_sha=hashlib.sha256(b''.join(int(i).to_bytes(8,'little',signed=True) for i in order)).hexdigest()
        if row['identity']['training_order_sha256']!=order_sha:raise ValueError('data order changed')
        metrics=[json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()]
        if [x['step'] for x in metrics]!=list(range(1,25)):raise ValueError('optimizer step coverage')
        for key in ['initial_validation','final_validation','test']:validate_scores(row[key])
        if case['method']=='ppr_semantic_k8_ungated':
            old=original[case['id']]
            for key in ['initial_validation','final_validation','test']:
                if row[key]['per_block_ce']!=old[key]['per_block_ce']:raise ValueError('control score mismatch')
            old_trace=root/'original-evidence/results'/case['id']/'attempt-1/metrics.jsonl'
            old_metrics=[json.loads(x) for x in old_trace.read_text().splitlines()]
            if len(old_metrics)!=24:raise ValueError('original trajectory coverage')
            for a,b in zip(metrics,old_metrics):
                if any(a[k]!=b[k] for k in ['step','ce','grad_norm','lr']):raise ValueError('control trajectory mismatch')
            evidence=json.loads((folder/'reproduction.json').read_text())
            if not all(evidence[k] for k in ['passed','training_trace_exact','trained_attention_tensors_exact','pilot_validation_and_test_exact']):
                raise ValueError('failed remote tensor replay check')
            reproduced+=1
    additional={r['case']['id']:r for r in report['additional_results']}
    if set(additional)!={i['case']['id'] for i in follow['evaluations']}:raise ValueError('evaluation coverage mismatch')
    inputs=None
    for item in follow['evaluations']:
        case=item['case'];row=additional[case['id']]
        if row!=json.loads((root/'additional-results'/case['id']/'complete.json').read_text()):
            raise ValueError('evaluation report row mismatch')
        if row['case']!=case or row['origin']!=item['origin']:raise ValueError('evaluation identity changed')
        for field,name in [('plan_sha256','plan.json'),('followup_plan_sha256','followup-plan.json'),
                           ('control_source_sha256','control-source-sha256.json')]:
            if row[field]!=sha256(root/name):raise ValueError('evaluation provenance mismatch')
        checkpoint=training[case['id']] if item['origin']=='new' else original[case['id']]
        if row['adapter_sha256']!=checkpoint['adapter_sha256']:raise ValueError('wrong evaluated adapter')
        if row['parameter_sha256_before']!=row['parameter_sha256_after']:raise ValueError('weights mutated')
        if row['prefix_sha256']!=checkpoint['final_prefix_sha256']:raise ValueError('prefix identity mismatch')
        if row['block_indices']!=follow['extra_blocks']:raise ValueError('evaluation blocks changed')
        if inputs is None:inputs=row['token_hashes']
        if inputs!=row['token_hashes']:raise ValueError('evaluation inputs differ between methods')
        for split,count in [('validation',16),('test',32)]:
            score=row['scores'][split];validate_scores(score)
            if len(score['per_block_ce'])!=count:raise ValueError('wrong block count')
            if row['pilot_reproduction_max_ce_error'][split]>1e-6:raise ValueError('reload reproduction failed')
    for method,group in report['groups'].items():
        rows=[r for r in additional.values() if r['case']['method']==method]
        if {r['case']['seed'] for r in rows}!=set(plan['seeds']):raise ValueError('seed coverage')
        for split in ['validation','test']:
            metric=group[split]
            if abs(statistics.mean(r['scores'][split]['ce'] for r in rows)-metric['additional_ce'])>1e-12:
                raise ValueError('group mean arithmetic')
            reference={r['case']['seed']:r for r in additional.values() if r['case']['method']=='frozen_budget_swa'}
            deltas=[r['scores'][split]['ce']-reference[r['case']['seed']]['scores'][split]['ce'] for r in rows]
            if abs(statistics.mean(deltas)-metric['additional_paired_delta_vs_swa'])>1e-12:
                raise ValueError('paired delta arithmetic')
    comparisons={}
    for split in ['validation','test']:
        semantic={r['case']['seed']:r for r in additional.values() if r['case']['method']=='semantic_topk_ungated'}
        ppr={r['case']['seed']:r for r in additional.values() if r['case']['method']=='ppr_semantic_k8_ungated'}
        differences={str(s):semantic[s]['scores'][split]['ce']-ppr[s]['scores'][split]['ce'] for s in plan['seeds']}
        comparisons[split]=dict(semantic_minus_ppr_by_seed=differences,
            mean_semantic_minus_ppr=statistics.mean(differences.values()),
            semantic_wins=sum(x<0 for x in differences.values()))
    result=dict(passed=True,training_runs=6,ppr_exact_reproduction_controls=reproduced,
        evaluation_checkpoints=9,additional_scored_sequence_evaluations=432,
        original_budgets_and_data_orders_matched=True,additional_blocks_preregistered_and_disjoint=True,
        comparisons=comparisons,
        scope='Local checks of coverage, hashes, fixed budgets, trace/score reproduction, input equality and arithmetic. Remote runtime also checks actual pretrained/token/adapter bytes and exact trained control tensors.')
    (root/'independent-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--original-root',type=Path,required=True);a=p.parse_args()
    print(json.dumps(verify(a.root,a.original_root),indent=2))
