"""Final fail-closed audit independent of the training execution path."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from run_prefix_kv import sha,write
from weighted_mixture_plan import cases,choose,SEEDS,METHODS,RATES,final_policies
from residual_kv_generator import ResidualKVGenerator
from run_weighted_mixture_optimization import checked,meta


def review(root):
    for case in cases():
        p=root/'training'/case['label']
        if (p/'DIVERGED.json').exists():continue
        s=json.loads((p/'summary.json').read_text())
        assert s['case']==case and s['steps']==4096 and s['backbone_unchanged']
        assert s['final_sha256']==sha(p/'final.pt')
        assert json.loads((p/'oracle.json').read_text())['cached_oracle_passed']
    write(root/'training-reviewed.json',{'all20_outcomes_accounted':True})


def audit(root):
    review(root);m=meta(root);selection=json.loads((root/'selection.json').read_text())
    for path,h in m['assets'].items():assert sha(path)==h,path
    assert len(m['books']['test'])==18
    assert len({b['canonical_sha256'] for b in m['books']['test']})==18
    for case in cases():
        p=root/'training'/case['label']
        if (p/'DIVERGED.json').exists():continue
        summary=json.loads((p/'summary.json').read_text());ck=torch.load(p/'resume.pt',map_location='cpu');final=torch.load(p/'final.pt',map_location='cpu')
        assert ck['step']==4096 and summary['input_tokens']==16777216
        assert len(final)==48 and sum(v.numel() for v in final.values())==49152
        assert all(torch.equal(v,ck['effective_kv'][n]) and torch.isfinite(v).all() for n,v in final.items())
        if case['method']=='mlp':
            g=ResidualKVGenerator(torch.load(root/'initial.pt',map_location='cpu'),case['seed']);g.load_state_dict(ck['generator'])
            assert sum(v.numel() for v in g.parameters())==599040
            for i,pair in enumerate(g.pairs()):
                for kind,plural in [('key','keys'),('value','values')]:
                    torch.testing.assert_close(pair[kind],final[f'gpt_neox.layers.{i}.attention.virtual_{plural}'],atol=1e-5,rtol=1e-5)
        assert summary['trainable_parameters']==(599040 if case['method']=='mlp' else 49152)
        for name in ['metrics.jsonl','updates.jsonl']:
            rows=[json.loads(line) for line in (p/name).read_text().splitlines()]
            assert [r['step'] for r in rows]==list(range(1,4097))
        assert np.array_equal(np.load(p/'block-order.npy'),np.random.RandomState(case['seed']).permutation(np.arange(1,8193)))
    reconstructed={}
    for method in METHODS:
        scores={}
        for tag,_,_ in RATES:
            if any((root/'training'/f'{method}-{tag}-{seed}'/'DIVERGED.json').exists() for seed in SEEDS):continue
            scores[tag]=float(np.mean([np.mean([np.mean([checked(root,'dev',f'{method}-{tag}-{seed}',j).mean() for j,b in enumerate(m['books']['dev']) if b['domain']==d]) for d in ['books','general','science']]) for seed in SEEDS]))
        assert scores==selection['scores'][method];reconstructed[method]=choose(scores)
    assert reconstructed==selection['chosen'] and final_policies(reconstructed)==selection['policies']
    for policy in selection['policies']:
        for j in range(18):checked(root,'test',policy,j)
    stats=json.loads((root/'statistics.json').read_text());assert stats['selection']==selection
    write(root/'FINAL-VERIFIED.json',{'passed':True,'training_outcomes':20,'fresh_documents':18,'test_cells':18*len(selection['policies']),'selection_sha256':sha(root/'selection.json'),'statistics_sha256':sha(root/'statistics.json'),'materialized_only_inference_parameters':49152,'training_parameters':{'direct':49152,'mlp':599040},'source_sha256':sha(root/'source-sha256.json')})
    print('FINAL_INDEPENDENT_AUDIT_PASSED',flush=True)


if __name__=='__main__':
    root=Path(sys.argv[2]);review(root) if sys.argv[1]=='review' else audit(root)
