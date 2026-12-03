"""Independent local verification of downloaded rank-probe evidence."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile

REPO=Path(__file__).resolve().parents[1]
ROOT=REPO/'artifacts/landmark-rank-probe-20261106-r1'
PARENT=REPO/'artifacts/late-complement-20261106-r1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    done=json.loads((ROOT/'complete.json').read_text());plan=json.loads((ROOT/'plan.json').read_text())
    report=json.loads((ROOT/'REPORT.json').read_text());gate=json.loads((PARENT/'gate.json').read_text())
    for key,name in [('plan_sha256','plan.json'),('source_sha256','source-sha256.json'),
        ('scores_sha256','results/scores.jsonl'),('ranks_sha256','results/ranks.jsonl')]:assert done[key]==sha(ROOT/name)
    for key in ['parameter_sha256','prefix_sha256']:assert done[key]==gate['checks']['semantic_all'][key]
    with tarfile.open(ROOT/'release.tar.gz') as a:
        for name,digest in json.loads((ROOT/'source-sha256.json').read_text()).items():
            assert hashlib.sha256(a.extractfile(name).read()).hexdigest()==digest
    with tarfile.open(PARENT/'release.tar.gz') as a:
        for name,digest in plan['parent_hashes'].items():
            raw=a.extractfile(name.removeprefix('release/')).read() if name.startswith('release/') else (PARENT/name).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==digest
    data=json.loads((PARENT/'dataset.json').read_text());groups={g['id']:g for g in data['groups']}
    wanted={(g,truth) for g in groups for truth in range(8)}
    scores=[json.loads(x) for x in (ROOT/'results/scores.jsonl').read_text().splitlines()]
    profiles=[json.loads(x) for x in (ROOT/'results/ranks.jsonl').read_text().splitlines()]
    old={(x['group'],x['truth']):x for x in map(json.loads,(PARENT/'results/semantic_all/scores.jsonl').read_text().splitlines())}
    assert len(scores)==len(profiles)==96
    assert {(x['group'],x['truth']) for x in scores}=={(x['group'],x['truth']) for x in profiles}==wanted
    for row in scores:
        original=old[(row['group'],row['truth'])]
        assert row['candidate_logits']==original['candidate_logits'] and row['answer_nll']==original['answer_nll']
        assert len(row['routes'])==24
        assert all(a['selected_by_kv_group']==b['selected_by_kv_group'] for a,b in zip(row['routes'],original['routes']))
    observed={m:dict(all=[],late=[]) for m in plan['methods']}
    for row in profiles:
        group=groups[row['group']];facts={s['kind']:s for s in group['evidence']}
        required={s['block'] for s in facts.values()}
        assert len(row['layers'])==24
        for l,layer in enumerate(row['layers']):
            assert layer['layer']==l and set(layer['methods'])==set(plan['methods'])
            for method,heads in layer['methods'].items():
                assert len(heads)==2
                for head in heads:
                    ids=head['top_blocks'];values=head['top_scores']
                    assert len(ids)==len(set(ids))==len(values)==16 and all(0<=j<252 for j in ids)
                    assert all(math.isfinite(v) for v in values) and values==sorted(values,reverse=True)
                    assert head['top1_is_fact']==(ids[0] in required)
                    for k in plan['cutoffs']:
                        assert head['fact_recall_at'][str(k)]==len(required&set(ids[:k]))/2
                        assert head['both_at'][str(k)]==(required<=set(ids[:k]))
                    for kind,fact in head['facts'].items():
                        assert fact['block']==facts[kind]['block']
                        assert 1<=fact['rank_min']<=fact['rank_max']<=252
                        if fact['block'] in ids:
                            position=ids.index(fact['block']);assert fact['rank_min']<=position+1<=fact['rank_max']
                            assert fact['score']==values[position]
                        else:assert fact['rank_max']>16
                        if 'winning_token_position' in fact:
                            pos=fact['winning_token_position'];assert pos//32==fact['block']
                            assert fact['winner_within_fact']==(facts[kind]['start']<=pos<facts[kind]['end'])
                            assert fact['winner_is_counterfactual_label']==(pos==group['label_position'])
                    observed[method]['all'].append(head)
                    if l>=16:observed[method]['late'].append(head)
    for method,phases in observed.items():
        for phase,heads in phases.items():
            summary=report['results'][method]['all_layers' if phase=='all' else 'late_layers']
            assert summary['query_group_observations']==len(heads)
            assert summary['top1_is_fact']==statistics.mean(x['top1_is_fact'] for x in heads)
            for k in plan['cutoffs']:
                assert summary['both_at'][str(k)]==statistics.mean(x['both_at'][str(k)] for x in heads)
                assert summary['fact_recall_at'][str(k)]==statistics.mean(x['fact_recall_at'][str(k)] for x in heads)
            for kind in ['relation','value']:
                for field in ['min','max']:
                    assert summary['facts'][kind]['median_rank_'+field]==statistics.median(x['facts'][kind]['rank_'+field] for x in heads)
    assert done['complete'] and report['complete'] and done['max_candidate_logit_error']==0
    verified=dict(passed=True,verified_forwards=96,backgrounds=12,methods=4,
        exact_semantic_replays=96,report_sha256=sha(ROOT/'REPORT.json'),
        checks=['Source archive and parent evidence hashes','Common frozen weights/prefix','All96 exact logits/loss/routes',
                'Full label/layer/group/method coverage','Independent candidate coverage and median-rank reconstruction',
                'Causal top16 and fact-position bounds','Token-winner fact/label-span classification'])
    (ROOT/'INDEPENDENT-VERIFICATION.json').write_text(json.dumps(verified,indent=2)+'\n')
    print(json.dumps(verified,indent=2))


if __name__=='__main__':main()
