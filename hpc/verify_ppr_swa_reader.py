"""Client reconstruction of completed fixed-sink SWA outcomes and read budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tarfile

import numpy as np

from ppr_answer_readout import answer_line,normalize_answer,strict_normalize
from ppr_clean_analysis import paired_background_effect
from ppr_clean_benchmark import materialize


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    repository=Path(__file__).resolve().parents[1]
    parent=repository/'artifacts/ppr-clean-readout-20261106-r1'
    plan=json.loads((root/'protocol.json').read_text())
    done=json.loads((root/'results/complete.json').read_text())
    report=json.loads((root/'REPORT.json').read_text())
    assert done['complete'] and report['complete']
    for key,name in [('scores_sha256','results/scores.jsonl'),('report_sha256','REPORT.json'),
                     ('protocol_sha256','protocol.json'),('source_sha256','source-sha256.json')]:
        assert sha(root/name)==done[key],name
    manifest=json.loads((root/'source-sha256.json').read_text())
    with tarfile.open(root/'release.tar.gz') as archive:
        for name,digest in manifest.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest,name
    for name in ('hpc/ppr_answer_readout.py','hpc/ppr_clean_analysis.py','hpc/ppr_clean_benchmark.py'):
        assert sha(repository/name)==manifest[name],name
    for name in ('development.json','tokenizer.json'):
        assert sha(parent/name)==plan['parent_hashes'][name],name
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(parent/'tokenizer.json'));encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
    eos={tokenizer.token_to_id(s) for s in ('<|endoftext|>','<|im_end|>')};eos.discard(None)
    data=json.loads((parent/'development.json').read_text());units={u['id']:u for u in data['units']}
    rows=[json.loads(line) for line in (root/'results/scores.jsonl').read_text().splitlines()]
    expected={(arm,u['id'],cell,label) for arm in ('local','oracle','direct') for u in data['units']
              for cell in plan['cell_ids'] for label in u['labels']}
    assert len(rows)==144 and {(r['arm'],r['background'],r['cell'],r['label']) for r in rows}==expected
    contexts={};count=0
    for row in rows:
        u=units[row['background']];c=next(c for c in u['cells'] if c['id']==row['cell'])
        rendered=materialize(u,c,row['label'],encode)
        digest=hashlib.sha256(json.dumps(rendered['input_ids'],separators=(',',':')).encode()).hexdigest()
        assert row['input_sha256']==digest and row['target_text']==rendered['answer_text']
        key=(u['id'],c['id'],row['label']);contexts.setdefault(key,set()).add(row['shared_swa_context_sha256'])
        ids=row['generated_ids'];raw=tokenizer.decode(ids[:-1] if ids[-1] in eos else ids,skip_special_tokens=False)
        text,ended,_=answer_line(raw,ended=ids[-1] in eos)
        assert raw==row['raw_generated_text'] and text==row['generated_text'] and row['truncated']==(not ended)
        assert row['generated_correct']==(normalize_answer(text)==normalize_answer(rendered['answer_text']))
        assert row['strict_generated_correct']==(strict_normalize(text)==strict_normalize(rendered['answer_text']))
        assert row['forced_choice_correct']==(np.argmax(row['candidate_logps'])==row['label'])
        assert np.isclose(row['answer_nll'],-row['candidate_logps'][row['label']],rtol=0,atol=1e-9)
        assert np.isclose(row['answer_token_nll'],row['answer_nll']/len(rendered['answer_tokens']),rtol=0,atol=1e-9)
        blocks={e['block'] for e in rendered['evidence']};selections=[];phase_positions={}
        for trace in row['trace']:
            positions=trace['positions'];phase_positions.setdefault((trace['layer'],trace['phase']),[]).extend(positions)
            for name in ('sink_mass','evidence_mass'):
                array=np.asarray(trace[name]);assert array.shape==(14,len(positions))
                assert np.isfinite(array).all() and (array>=0).all() and (array<=1.000001).all()
            for s in trace['selections']:
                assert row['arm']!='local' and trace['layer'] in plan['remote_layers']
                chosen=s['selected'];assert len(chosen)==2 and chosen[0]==chosen[1]
                assert len(set(chosen[0]))==2  # exactly two unique global blocks
                eligible=(s['position']-128+1)//32
                assert s['eligible_blocks']==eligible and all(0<=b<eligible for b in chosen[0])
                if row['arm']=='oracle':assert set(chosen[0])==blocks
                coverage=[len(set(x)&blocks)/2 for x in chosen]
                assert coverage==s['evidence_coverage']
                assert [blocks<=set(x) for x in chosen]==s['joint_evidence']
                if trace['phase']=='question':selections.append(s)
            count+=len(positions)
        for layer in range(24):
            assert phase_positions[(layer,'question')]==list(range(c['query_start'],c['length']))
            assert phase_positions.get((layer,'generation'),[])==list(range(c['length'],c['length']+len(ids)-1))
        assert len(selections)==(0 if row['arm']=='local' else 8*(c['length']-c['query_start']))
        coverage=statistics.mean(x for s in selections for x in s['evidence_coverage']) if selections else 0
        joint=statistics.mean(x for s in selections for x in s['joint_evidence']) if selections else 0
        assert coverage==row['question_evidence_coverage'] and joint==row['question_joint_evidence']
        expected_calls=0 if row['arm']!='direct' else 8*(c['length']-c['query_start']+sum(len(t)-1 for t in u['answer_tokens'])+len(ids)-1)
        assert row['routing_calls_including_candidates']==expected_calls
    assert all(len(v)==1 for v in contexts.values())
    primary=paired_background_effect(rows,'oracle','local')
    assert primary==report['primary']
    for arm in ('local','oracle','direct'):
        for family in data['families']:
            subset=[r for r in rows if r['arm']==arm and r['family']==family]
            for metric in report['summaries'][arm][family]:
                assert statistics.mean(float(r[metric]) for r in subset)==report['summaries'][arm][family][metric]
    result=dict(complete=True,rows=144,backgrounds=12,training_replicates=1,inputs_and_raw_answers_verified=True,
        shared_swa_context_identity_verified=True,global_two_block_budget_and_layer_query_schedule_verified=True,
        primary_background_contrast_reproduced=True,all_reported_task_endpoints_reproduced=True,
        traced_layer_queries=count,scope='Saved-evidence verification; no new model inference or scientific confirmation')
    (root/'CLIENT-VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);verify(p.parse_args().root)
