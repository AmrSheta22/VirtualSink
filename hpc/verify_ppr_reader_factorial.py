"""Independently replay inputs, endpoints and report from returned raw rows."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile


def verify(root):
    from tokenizers import Tokenizer
    from ppr_reader_factorial import CONDITIONS,render,digest
    from ppr_answer_readout import normalize_answer,strict_normalize,answer_line
    from run_ppr_swa_reader import expected_cases
    from run_ppr_reader_factorial import report
    plan=json.loads((root/'protocol.json').read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for name,value in json.loads((root/'source-sha256.json').read_text()).items():
        if sha(root/'release'/name)!=value:raise ValueError('source changed '+name)
    parent=root/'evidence/readout'
    for name,value in plan['parent_hashes'].items():
        if sha(parent/name)!=value:raise ValueError('parent input changed '+name)
    if sha(root/'historical-oracle.jsonl')!=plan['historical_oracle_sha256']:raise ValueError('historical reference changed')
    old={(r['background'],r['cell'],r['label']):r for r in map(json.loads,(root/'historical-oracle.jsonl').read_text().splitlines())}
    tokenizer=Tokenizer.from_file(str(parent/'tokenizer.json'));data=json.loads((parent/'development.json').read_text())
    encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
    rows=[json.loads(s) for s in (root/'results/scores.jsonl').read_text().splitlines()]
    indexed={(r['condition'],r['background'],r['cell'],r['label']):r for r in rows}
    if len(rows)!=192 or len(indexed)!=192:raise ValueError('incomplete rows')
    for u,c,label in expected_cases(data):
        for a in CONDITIONS:
            r=indexed[(a,u['id'],c['id'],label)];rendered=render(u,c,label,encode,a)
            if r['arm']!='oracle' or r['policy']!=a:raise ValueError('architecture/policy mismatch')
            if r['intervention']!=rendered['intervention'] or r['input_sha256']!=digest(rendered['input_ids']):raise ValueError('raw input mismatch')
            eos={tokenizer.token_to_id(s) for s in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
            ended=r['generated_ids'][-1] in eos
            raw=tokenizer.decode(r['generated_ids'][:-1] if ended else r['generated_ids'],skip_special_tokens=False)
            text,finished,reason=answer_line(raw,ended=ended)
            if r['raw_generated_text']!=raw or r['generated_text']!=text:raise ValueError('generation replay mismatch')
            if r['truncated']!= (not finished) or not 1<=len(r['generated_ids'])<=16:raise ValueError('generation termination mismatch')
            if r['target_text']!=rendered['answer_text']:raise ValueError('target mismatch')
            if r['generated_correct']!=(normalize_answer(text)==normalize_answer(rendered['answer_text'])):raise ValueError('whole answer score mismatch')
            if r['strict_generated_correct']!=(strict_normalize(text)==strict_normalize(rendered['answer_text'])):raise ValueError('strict score mismatch')
            lp=r['candidate_logps']
            if len(lp)!=8 or not all(math.isfinite(v) for v in lp) or r['forced_choice_correct']!=(max(range(8),key=lp.__getitem__)==label):raise ValueError('choice mismatch')
            if abs(r['answer_nll']+lp[label])>1e-9 or abs(r['answer_token_nll']-r['answer_nll']/len(rendered['answer_tokens']))>1e-9:raise ValueError('NLL mismatch')
            v=r['visibility'];tokens=rendered['intervention']['local_tokens']
            if not v['passed'] or not v['all_query_heads'] or not v['local_indices_only'] or v['local_tokens']!=tokens or v['static_full_16_steps']!=rendered['intervention']['static_generation_visibility']:
                raise ValueError('visibility metadata mismatch')
            if len(v['actual_generation'])!=len(r['generated_ids']):raise ValueError('generation proof incomplete')
            trace_positions={}
            groups=sorted(e['block'] for e in rendered['evidence'])
            for trace in r['trace']:
                for pos in trace['positions']:trace_positions.setdefault((trace['phase'],pos),set()).add(trace['layer'])
                if trace['layer']<16 and trace['selections']:raise ValueError('retrieval in wrong layer')
                if trace['layer']>=16 and len(trace['selections'])!=len(trace['positions']):raise ValueError('missing oracle selection')
                for s in trace['selections']:
                    if any(sorted(g)!=groups for g in s['selected']):raise ValueError('wrong oracle blocks')
            for step,actual in enumerate(v['actual_generation']):
                pos=c['length']-1+step;phase='question' if step==0 else 'generation'
                if actual!=dict(step=step,query_position=pos,checked_layers=list(range(24)),token_visible=[True]*len(tokens)):
                    raise ValueError('visibility proof incomplete')
                if trace_positions.get((phase,pos))!=set(range(24)):raise ValueError('attention trace does not corroborate proof')
            if a=='A':
                original=old[(u['id'],c['id'],label)]
                for k in ('input_sha256','shared_swa_context_sha256','generated_ids','generated_correct','strict_generated_correct','forced_choice_correct'):
                    if r[k]!=original[k]:raise ValueError('historical A replay mismatch')
                if max(abs(x-y) for x,y in zip(lp,original['candidate_logps']))>1e-4:raise ValueError('historical A NLL mismatch')
    with tempfile.TemporaryDirectory() as temporary:
        report(Path(temporary),data,rows)
        if json.loads((Path(temporary)/'REPORT.json').read_text())!=json.loads((root/'REPORT.json').read_text()):raise ValueError('report cannot be independently reproduced')
    complete=json.loads((root/'results/complete.json').read_text())
    for key,path in [('scores_sha256',root/'results/scores.jsonl'),('report_sha256',root/'REPORT.json'),('protocol_sha256',root/'protocol.json'),('source_sha256',root/'source-sha256.json')]:
        if complete[key]!=sha(path):raise ValueError('completion checksum mismatch')
    result=dict(passed=True,rows=192,backgrounds=12,all_inputs_endpoints_visibility_and_reports_reproduced=True,
                historical_A_replay=True,scores_sha256=complete['scores_sha256'])
    (root.parent.parent/'CLIENT-VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);verify(p.parse_args().root)
