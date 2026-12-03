"""Reconstruct implementation parity outcomes without a task-accuracy cutoff."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('nonfinite audit result')
    if isinstance(value,dict):
        for x in value.values():finite(x)
    elif isinstance(value,list):
        for x in value:finite(x)


def comparisons(row):
    return [row['prefill']]+row['generation_comparisons']+[r for case in row['candidate_token_comparisons'] for r in case]


def aggregate(rows,bridge,plan):
    finite(rows);finite(bridge)
    metrics=[m for row in rows for m in comparisons(row)]
    refreshed=[m[k] for row in rows for m in row['long_cache_refresh']
               for k in ('native_fresh_vs_cached','hf_fresh_vs_cached','fresh_hf_vs_native')]
    ordinary=[m for case in bridge['checks'] for m in case['comparisons']]
    result=dict(cases=len(rows),backgrounds=len({r['background'] for r in rows}),
        compared_logit_vectors=len(metrics),generation_steps=sum(len(r['generation_comparisons']) for r in rows),
        ordinary_bridge_allclose=all(m['allclose'] for m in ordinary),
        ordinary_bridge_argmax_agreement=all(m['argmax_match'] for m in ordinary),
        hf_native_allclose=all(m['allclose'] for m in metrics),
        hf_native_generation_argmax_agreement=all(m['argmax_match'] for r in rows for m in r['generation_comparisons']),
        native_archived_token_replay=all(m['native_replays_archived'] for r in rows for m in r['generation_comparisons']),
        max_native_archived_candidate_logp_error=max(r['native_archive_max_candidate_logp_error'] for r in rows),
        max_hf_native_abs_logit_error=max(m['max_abs'] for m in metrics),
        total_vocab_entries_outside_tolerance=sum(m['outside_tolerance'] for m in metrics),
        max_kl=max(m['kl_reference_to_actual'] for m in metrics),
        max_candidate_sequence_logp_delta=max(r['max_candidate_logp_delta'] for r in rows),
        max_gold_sequence_nll_delta=max(abs(r['gold_nll_delta']) for r in rows),
        forced_choice_agreement=all(r['native_choice']==r['hf_choice'] for r in rows),
        long_full_prefix_refresh_comparisons=len(refreshed),
        long_cache_refresh_allclose=all(m['allclose'] for m in refreshed),
        long_cache_refresh_argmax_agreement=all(m['argmax_match'] for m in refreshed))
    replay=result['native_archived_token_replay'] and result['max_native_archived_candidate_logp_error']<=plan['atol']
    numeric=result['hf_native_allclose'] and result['ordinary_bridge_allclose'] and result['long_cache_refresh_allclose']
    decisions=result['hf_native_generation_argmax_agreement'] and result['forced_choice_agreement'] and result['long_cache_refresh_argmax_agreement']
    if not replay:verdict='Native archived replay differs: resolve baseline identity/numerics before attributing the gap.'
    elif numeric and decisions:verdict='No implementation discrepancy detected on these archived full-attention cases; observed answer behavior reproduces independently.'
    elif decisions:verdict='Generated/choice decisions reproduce, but numeric differences need inspection; no output-changing defect demonstrated yet.'
    else:verdict='Output-changing discrepancy detected; implementation attribution remains unresolved. Inspect earliest layer/cache differences.'
    result.update(verdict=verdict,numerical_parity_and_replay_passed=replay and numeric and decisions,
        scientific_confirmation=False,scope='Diagnostic of these48 full-attention near/far cases only; no sparse-router/PPR or general model-competence claim')
    return result


def report(root):
    plan=json.loads((root/'protocol.json').read_text());done=json.loads((root/'results/complete.json').read_text())
    if not done['complete']:raise ValueError('incomplete audit')
    for key,path in [('comparisons_sha256',root/'results/comparisons.jsonl'),('protocol_sha256',root/'protocol.json'),
        ('source_sha256',root/'source-sha256.json'),('ordinary_bridge_sha256',root/'ordinary-hf-bridge.json'),
        ('environment_sha256',root/'environment.json'),('weight_identity_sha256',root/'weight-identity.json')]:
        if sha(path)!=done[key]:raise ValueError('audit evidence changed: '+key)
    rows=[json.loads(line) for line in (root/'results/comparisons.jsonl').read_text().splitlines()]
    parent=Path(plan['parent_root'])
    archived=[json.loads(line) for line in (parent/'qualification/scores.jsonl').read_text().splitlines()]
    expected={(r['background'],r['label'],r['policy']) for r in archived if r['policy'] in plan['policies']}
    if len(rows)!=48 or len(expected)!=48 or {(r['background'],r['label'],r['policy']) for r in rows}!=expected:
        raise ValueError('missing/duplicate audit cases')
    bridge=json.loads((root/'ordinary-hf-bridge.json').read_text())
    if not bridge['complete'] or len(bridge['checks'])!=3:raise ValueError('missing ordinary HF bridge')
    families=sorted({r['family'] for r in rows});chosen=set()
    for family in families:
        first=min((r for r in archived if r['family']==family and r['policy']=='full_attention'),
                  key=lambda r:(r['background'],r['label']))
        chosen.add((first['background'],first['label'],'full_attention'))
    if {(r['background'],r['label'],'full_attention') for r in bridge['checks']}!=chosen:
        raise ValueError('ordinary bridge case selection changed')
    if any(len(r['comparisons'])!=4 for r in bridge['checks']):raise ValueError('incomplete bridge steps')
    original={(r['background'],r['label'],r['policy']):r for r in archived}
    for row in rows:
        key=(row['background'],row['label'],row['policy']);old=original[key]
        if row['archived_generated_ids']!=old['generated_ids']:raise ValueError('wrong archived generation history')
        if len(row['generation_comparisons'])!=len(old['generated_ids']) or len(row['candidate_token_comparisons'])!=8:
            raise ValueError('missing comparison steps')
        wanted=({1,len(old['generated_ids'])-1}&set(range(len(old['generated_ids'])))) if key in chosen else set()
        if {r['step'] for r in row['long_cache_refresh']}!=wanted:raise ValueError('missing long cache recomputations')
    result=aggregate(rows,bridge,plan)
    result.update(elapsed_seconds=done['elapsed_seconds'],comparisons_sha256=done['comparisons_sha256'],
                  report_source_sha256=sha(Path(__file__)))
    output=root/'REPORT.json'
    if output.exists():raise FileExistsError(output)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Independent8K implementation audit','',result['verdict'],'',
        f"Compared48 archived cases across12 backgrounds, one fixed checkpoint. Generation steps:{result['generation_steps']}. No75% task threshold applied.",
        '',f"Maximum HF/native logit error:{result['max_hf_native_abs_logit_error']:.8g}; maximum candidate sequence log-probability difference:{result['max_candidate_sequence_logp_delta']:.8g}.",
        f"Native archived-token replay:{result['native_archived_token_replay']}; generation argmax agreement:{result['hf_native_generation_argmax_agreement']}; ordinary HF bridge allclose:{result['ordinary_bridge_allclose']}; long cache refresh allclose:{result['long_cache_refresh_allclose']}.",
        '', '| Task | Condition | Archived generated accuracy | HF/native choice agreement | Max gold NLL delta |',
        '|---|---|---:|---:|---:|']
    for family in dict.fromkeys(r['family'] for r in rows):
        for policy in plan['policies']:
            subset=[r for r in rows if r['family']==family and r['policy']==policy]
            lines.append(f"| {family} | {policy} | {100*statistics.mean(r['archived_generated_correct'] for r in subset):.1f}% | {100*statistics.mean(r['native_choice']==r['hf_choice'] for r in subset):.1f}% | {max(abs(r['gold_nll_delta']) for r in subset):.8g} |")
    lines+=['','Agreement supports reproducibility of the tested full-attention/frozen-sink behavior. It does not prove all code correct, validate sparse/oracle routing, establish a PPR effect, or validate an accuracy threshold. If the reference differs, full discrepancy records and first differing layer boundaries are in results/comparisons.jsonl. Historical failed screens and unopened confirmation remain unchanged.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('INDEPENDENT_REPORT',result['verdict'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();report(args.root)
