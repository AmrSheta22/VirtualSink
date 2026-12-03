"""Independent reconstruction of the bounded retrieval probe's primary metrics."""
import csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
from bibalex_remote import connect
REMOTE='/cluster/users/alex116u1/data/pythia-short-fact-retrieval-20261112-v2'
LOCAL=Path(__file__).resolve().parents[1]/'artifacts/pythia-short-fact-retrieval-20261112-v2'

def main():
    c=connect()
    try:
        with c.open_sftp() as s:
            for name in s.listdir(REMOTE):
                if name.endswith(('.json','.out','.err','.md','.sh','.py')):s.get(REMOTE+'/'+name,str(LOCAL/name))
        _,o,e=c.exec_command("sacct -n -P -j 273954 --format=JobID,State,ExitCode,Elapsed,ElapsedRaw,NodeList");account=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err;(LOCAL/'accounting.txt').write_text(account)
    finally:c.close()
    manifest=json.loads((LOCAL/'manifest.json').read_text());plan=json.loads((LOCAL/'plan.json').read_text());reported=json.loads((LOCAL/'statistics.json').read_text());assert hashlib.sha256((LOCAL/'plan.json').read_bytes()).hexdigest()==manifest['plan_sha256'];assert hashlib.sha256((LOCAL/'short_fact_retrieval.py').read_bytes()).hexdigest()==manifest['script_sha256']
    assert '273954|COMPLETED|0:0' in account
    prompts={r['id']:r for r in plan['rows']};assert len(prompts)==40
    for context in [0,1]:
        for answer in plan['codes']:
            a=prompts[f'context{context}-{answer}-far1152'];b=prompts[f'context{context}-{answer}-far1152_large'];assert a['tokens']==b['tokens'] and not a['fact_directly_in_attention'] and b['fact_directly_in_attention']
    output={};flat=[];max_parity=0.
    for policy in manifest['policies']:
        raw=json.loads((LOCAL/f'results-{policy}.json').read_text());assert len(raw['rows'])==40 and raw['backbone_unchanged'] and raw['prefix_unchanged_during_scoring'];assert {x['id'] for x in raw['rows']}==set(prompts)
        for gate in raw['parity']:assert gate['candidate_logprob_max_error']<.003 and gate['forced_choice_same'];max_parity=max(max_parity,gate['candidate_logprob_max_error'])
        assert len(raw['parity'])==3
        for row in raw['rows']:
            target=prompts[row['id']]
            for key in target:
                if key!='tokens':assert row[key]==target[key]
            scores=np.array(row['candidate_logits']);assert scores.shape==(4,) and np.isfinite(scores).all();choice=int(scores.argmax());prob=np.exp(scores-scores.max());prob/=prob.sum()
            assert row['correct']==(choice==row['answer_index']) and row['predicted_choice']==plan['codes'][choice]
            assert abs(float(prob[row['answer_index']])-row['candidate_prob_correct'])<2e-6 and math.isfinite(row['target_logprob'])
            assert row['fact_start']>=4
        output[policy]={}
        for condition in plan['conditions']:
            rows=[r for r in raw['rows'] if r['condition']==condition];assert len(rows)==8
            assert sorted(r['answer_index'] for r in rows)==[0,0,1,1,2,2,3,3]
            count=sum(r['correct'] for r in rows);p=float(np.mean([r['candidate_prob_correct'] for r in rows]));open_count=sum(r['greedy_correct'] for r in rows)
            assert count==reported['summary'][policy][condition]['correct'] and open_count==reported['summary'][policy][condition]['greedy_correct'];assert abs(p-reported['summary'][policy][condition]['mean_candidate_probability'])<1e-12
            output[policy][condition]={'correct':count,'n':8,'accuracy_percent':100*count/8,'unconstrained_next_token_correct':open_count,'candidate_probability':p,'mean_target_logprob':float(np.mean([r['target_logprob'] for r in rows]))};flat.append({'policy':policy,'condition':condition,**output[policy][condition]})
        assert output[policy]['absent1152']['correct']==2 and abs(output[policy]['absent1152']['candidate_probability']-.25)<1e-6
    proof={'160_rows_reconstructed':True,'12_streaming_spot_checks_passed':True,'maximum_candidate_logprob_error':max_parity,'all_no_fact_controls_exactly25percent':True,'far_small_large_have_identical_tokens':True,'facts_outside_protected_prefix':True,'summary':output,'accounting':account,'scope':'8counterbalanced assignments over2backgrounds; toy four-choice probe; no significance or general QA claim'}
    (LOCAL/'independent-verification.json').write_text(json.dumps(proof,indent=2))
    with (LOCAL/'results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    names={'natural':'StreamingLLM','frozen':'Frozen KV','books-1024-1729':'Books-trained KV','mixture-1024-1729':'Mixture-trained KV'}
    labels={'near32':'32-token filler; cache1024','within512':'512-token filler; cache1024','far1152':'1152-token filler; cache1024 (fact KV evicted)','far1152_large':'1152-token filler; cache2048 (fact KV retained)','absent1152':'No fact; cache1024'}
    lines=['# Short distant-fact retrieval screen','', 'Pythia410M FP32,8counterbalanced single-letter code facts over2synthetic neutral-prose backgrounds. Four-choice next-token ranking; chance2/8=25%. No new training. This is a small sanity screen, not a general factual-QA or significance result.','', '| Condition | '+' | '.join(names.values())+' |','|---|---:|---:|---:|---:|']
    for condition in plan['conditions']:lines.append('| '+labels[condition]+' | '+' | '.join(f"{output[p][condition]['correct']}/8" for p in manifest['policies'])+' |')
    lines+=['','## Unconstrained exact next-token matches','','| Condition | '+' | '.join(names.values())+' |','|---|---:|---:|---:|---:|']
    for condition in plan['conditions']:lines.append('| '+labels[condition]+' | '+' | '.join(f"{output[p][condition]['unconstrained_next_token_correct']}/8" for p in manifest['policies'])+' |')
    lines+=['','## Identity and checks','', 'Model: '+json.dumps(manifest['model'])+'. Existing final1024step4.2Mtoken jointKV books/mix seed1729 checkpoints, selected as first prescribed seed/budget rather than retrieval winner; both original cached and mixed gates passed. Original parallel TRAIN-prefix initializer; frozen backbone,4fullrawKVslots, prefixRoPE0..3/cache-relative positions, unchanged PrefixKVDecoder jointattention. Natural primesactual first4neutral prompt tokens. All facts appear later, outside protected prefix. Main cache1024saved/1025transient; large2048/2049. Original full-blockCE training; inference-only now. Exact checkpoints/initial/source/plan hashes in manifest.json.','', 'Fast parallel scoring was spot-checked against actual production streaming at near32/far1152/far1152_large for every policy:12checks, allcandidate logprob errors below.003 and identical forced-choice choices. Maximumobservedcandidate-logprobdifference '+str(max_parity)+'. All160raw candidate vectors/labels recomputed independently. No-fact balanced controls exactly25%. Backbone and staticprefix invariance checks passed.','', 'Gaps count filler tokens between fact statement and query; the actual target is farther away by the query length. Capacity intervention uses identical input/target tokens but also changes capacity-derived query/RoPE policy, so it is not a pure isolated eviction causal estimate. Eviction means the explicit fact KV is gone; indirect information may still exist in recent hidden representations. Static learned prefix is never updated with current-stream facts. Eight assignments have only two distinct backgrounds and one training seed; no statistical superiority claim.','', 'V1preparation failed before inference because an unused alternate.bin was incorrectly required in the source catalogue; v2explicitlyuses the pinned safetensorsfile, with unchanged prompts/settings. Allold evidence preserved. No PPRjobs/checkpoints touched. No recurring scheduler.','', 'Actual Slurm allocation:','```',account.strip(),'```']
    (LOCAL/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(proof,indent=2))

if __name__=='__main__':main()
