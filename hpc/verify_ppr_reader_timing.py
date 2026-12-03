"""Independent timing-result replay, including reused pairing and read counts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile


def verify(root):
    from tokenizers import Tokenizer
    from ppr_reader_factorial import render,digest
    from ppr_reader_timing import CONDITIONS,MIDDLE
    from ppr_answer_readout import normalize_answer,strict_normalize,answer_line
    from run_ppr_swa_reader import expected_cases
    from run_ppr_reader_timing import report,historical
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    plan=json.loads((root/'protocol.json').read_text())
    if plan['remote_layers']!=list(MIDDLE) or plan['conditions']!=list(CONDITIONS):raise ValueError('wrong registered schedule/conditions')
    for name,value in json.loads((root/'source-sha256.json').read_text()).items():
        if sha(root/'release'/name)!=value:raise ValueError('source changed: '+name)
    old=historical(root,plan);previous={(r['condition'],r['background'],r['cell'],r['label']):r for r in old}
    provenance=json.loads((root/'upper-provenance.json').read_text())
    if provenance['original_scores_sha256']!=provenance['client_verification']['scores_sha256'] or not provenance['client_verification']['passed']:
        raise ValueError('invalid upper provenance')
    identity=json.loads((root/'model-identity.json').read_text())
    if identity['shared_state_sha256']!=plan['hf_shared_state_sha256'] or identity['prefix_sha256']!=plan['prefix_sha256'] or identity!=provenance['model_identity']:
        raise ValueError('checkpoint/sinks differ from upper baseline')
    parent=root/'evidence/readout'
    for name,value in plan['parent_hashes'].items():
        if sha(parent/name)!=value:raise ValueError('parent data changed: '+name)
    tokenizer=Tokenizer.from_file(str(parent/'tokenizer.json'));data=json.loads((parent/'development.json').read_text())
    encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
    rows=[json.loads(s) for s in (root/'results/scores.jsonl').read_text().splitlines()]
    indexed={(r['condition'],r['background'],r['cell'],r['label']):r for r in rows}
    if len(rows)!=96 or len(indexed)!=96:raise ValueError('incomplete or duplicate new rows')
    for u,c,label in expected_cases(data):
        for a in CONDITIONS:
            key=(a,u['id'],c['id'],label);r=indexed[key];upper=previous[key];rendered=render(u,c,label,encode,a)
            if r['policy']!='middle_'+a or r['arm']!='oracle' or r['schedule']!='middle' or r['remote_layers']!=list(MIDDLE):raise ValueError('wrong arm/schedule')
            if r['input_sha256']!=digest(rendered['input_ids']) or r['input_sha256']!=upper['input_sha256'] or r['intervention']!=rendered['intervention'] or r['intervention']!=upper['intervention']:
                raise ValueError('input differs from baseline')
            if r['shared_swa_context_sha256']!=upper['shared_swa_context_sha256'] or not r['context_replay']['passed']:
                raise ValueError('prefill differs from baseline')
            ids=r['generated_ids'];eos={tokenizer.token_to_id(s) for s in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
            if not 1<=len(ids)<=16:raise ValueError('wrong generation limit')
            ended=ids[-1] in eos;raw=tokenizer.decode(ids[:-1] if ended else ids,skip_special_tokens=False)
            text,finished,reason=answer_line(raw,ended=ended)
            if r['raw_generated_text']!=raw or r['generated_text']!=text or r['truncated']!=(not finished):raise ValueError('raw generation mismatch')
            if r['target_text']!=rendered['answer_text'] or r['generated_correct']!=(normalize_answer(text)==normalize_answer(rendered['answer_text'])) or r['strict_generated_correct']!=(strict_normalize(text)==strict_normalize(rendered['answer_text'])):
                raise ValueError('whole-answer endpoint mismatch')
            lp=r['candidate_logps']
            if len(lp)!=8 or not all(math.isfinite(v) for v in lp) or r['forced_choice_correct']!=(max(range(8),key=lp.__getitem__)==label):raise ValueError('forced choice mismatch')
            if abs(r['answer_nll']+lp[label])>1e-9 or abs(r['answer_token_nll']-r['answer_nll']/len(rendered['answer_tokens']))>1e-9:raise ValueError('NLL mismatch')
            candidate_tokens=sum(len(t)-1 for t in u['answer_tokens'])
            if r['timing']['candidate_tokens']!=candidate_tokens:raise ValueError('candidate forward count mismatch')
            proof=r['read_budget'];totals=0
            if not proof['passed'] or proof['active_layers']!=list(MIDDLE) or proof['global_blocks']!=2 or proof['remote_block_reads_per_postcontext_query']!=16 or proof['remote_key_vectors_per_postcontext_query']!=512:
                raise ValueError('wrong budget constants')
            expected_counts=dict(context=c['query_start'],question=len(c['query_tokens']),candidate=candidate_tokens,generation=len(ids)-1)
            if set(proof['phases'])!=set(expected_counts):raise ValueError('missing accounting phase')
            for phase,count in expected_counts.items():
                summary=proof['phases'][phase]
                if summary['layer_query_counts']!={str(i):count for i in range(24)}:raise ValueError('wrong per-layer query counts')
                expected_remote={str(i):count if phase!='context' and i in MIDDLE else 0 for i in range(24)}
                expected_reads=2*sum(expected_remote.values())
                if summary['remote_layer_query_counts']!=expected_remote or summary['remote_block_reads']!=expected_reads or summary['remote_key_vectors']!=32*expected_reads:
                    raise ValueError('wrong per-phase remote count')
                totals+=expected_reads
            if totals!=proof['total_remote_block_reads']:raise ValueError('wrong total remote count')
            groups=sorted(e['block'] for e in rendered['evidence']);trace_positions={}
            for trace in r['trace']:
                for pos in trace['positions']:trace_positions.setdefault((trace['phase'],pos),set()).add(trace['layer'])
                if trace['layer'] not in MIDDLE and trace['selections']:raise ValueError('upper/lower remote leakage')
                if trace['layer'] in MIDDLE and len(trace['selections'])!=len(trace['positions']):raise ValueError('missing intended remote reads')
                for selection in trace['selections']:
                    if any(sorted(g)!=groups for g in selection['selected']):raise ValueError('oracle blocks changed')
            v=r['visibility'];tokens=rendered['intervention']['local_tokens']
            if not v['passed'] or v['local_tokens']!=tokens or v['static_full_16_steps']!=rendered['intervention']['static_generation_visibility'] or len(v['actual_generation'])!=len(ids):raise ValueError('visibility proof mismatch')
            for step,actual in enumerate(v['actual_generation']):
                pos=c['length']-1+step;phase='question' if step==0 else 'generation'
                if actual!=dict(step=step,query_position=pos,checked_layers=list(range(24)),token_visible=[True]*len(tokens)) or trace_positions.get((phase,pos))!=set(range(24)):
                    raise ValueError('per-token/layer generation proof incomplete')
    with tempfile.TemporaryDirectory() as temp:
        report(Path(temp),data,rows,old)
        if json.loads((Path(temp)/'REPORT.json').read_text())!=json.loads((root/'REPORT.json').read_text()):raise ValueError('report not reproducible')
    complete=json.loads((root/'results/complete.json').read_text())
    for key,path in [('scores_sha256',root/'results/scores.jsonl'),('report_sha256',root/'REPORT.json'),('protocol_sha256',root/'protocol.json'),('source_sha256',root/'source-sha256.json')]:
        if complete[key]!=sha(path):raise ValueError('completion checksum mismatch')
    cpu=json.loads((root/'cpu-reference.json').read_text());gpu=json.loads((root/'port-gate.json').read_text())
    if not gpu['passed'] or not all(v['bit_identical'] for v in cpu['archived_default_upper_parity'].values()):raise ValueError('startup parity not passed')
    result=dict(passed=True,new_rows=96,reused_rows=96,backgrounds=12,input_and_prefill_identity=True,schedule_and_budget_verified=True,
        all_endpoints_visibility_and_reports_reproduced=True,scores_sha256=complete['scores_sha256'])
    (root.parent.parent/'CLIENT-VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);verify(p.parse_args().root)
