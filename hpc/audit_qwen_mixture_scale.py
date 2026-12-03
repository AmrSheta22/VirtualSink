"""Fail-closed final audit of source, data, paired runs, selection and losses."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from run_prefix_kv import sha,write
from run_kv_factorial import verify_sources
from qwen_mixture_scale_plan import cases,SEEDS,SIZES,RATES,policies,choose,INPUT_TOKENS,factor
from run_qwen_mixture_scale import arm,checked,metadata,review


def audit(root):
    verify_sources(root);review(root);m=metadata(root);sel=json.loads((root/'selection.json').read_text())
    for p,h in m['assets'].items():assert sha(p)==h,p
    for c in cases():
        p=arm(root,c['size'])/'qwen/training'/c['label']
        if (p/'DIVERGED.json').exists():continue
        summary=json.loads((p/'summary.json').read_text());ck=torch.load(p/'resume.pt',map_location='cpu');final=torch.load(p/'final.pt',map_location='cpu');initial=torch.load(arm(root,c['size'])/'qwen/initial.pt',map_location='cpu')
        assert summary['input_tokens']==INPUT_TOKENS and ck['step']==4096 and summary['backbone_unchanged']
        assert all(torch.equal(v,ck['memory'][n]) and torch.isfinite(v).all() for n,v in final.items())
        assert all(any(not torch.equal(v,initial[i][0 if k=='keys' else 1]) for i in range(len(initial)) for n,v in final.items() if n==f'model.layers.{i}.self_attn.virtual_{k}') for k in ['keys','values'])
        rows=[json.loads(line) for line in (p/'metrics.jsonl').read_text().splitlines()];assert [r['step'] for r in rows]==list(range(1,4097))
        assert rows[0]['used_lr']=={'keys':c['key_rate'],'values':c['value_rate']} and rows[-1]['next_lr']=={'keys':0.,'values':0.}
        for r in rows:
            assert abs(r['used_lr']['keys']-c['key_rate']*factor(r['step']-1))<1e-14 and abs(r['used_lr']['values']-c['value_rate']*factor(r['step']-1))<1e-14
        assert np.array_equal(np.load(p/'block-order.npy'),np.random.RandomState(c['seed']).permutation(np.arange(1,8193)))
    for size in SIZES:
        scores={}
        for tag,_,_ in RATES:
            pp=[f'qwen{size}-{tag}-{seed}' for seed in SEEDS]
            if any((arm(root,size)/'qwen/training'/p/'DIVERGED.json').exists() for p in pp):continue
            scores[tag]=float(np.mean([np.mean([np.mean([checked(root,size,'dev',p,j)[1024:].mean() for j,b in enumerate(m['books']['dev']) if b['domain']==domain]) for domain in ['books','general','science']]) for p in pp]))
        assert scores==sel['scores'][size] and choose(scores)==sel['chosen'][size]
        for p in policies(size):
            if p not in ['natural','frozen'] and (arm(root,size)/'qwen/training'/p/'DIVERGED.json').exists():continue
            for j in range(len(m['books']['test'])):checked(root,size,'test',p,j)
    stats=json.loads((root/'statistics.json').read_text());assert stats['selection']==sel
    # Pair allocation proof must show each seed pair on one host, separate GPUs.
    proofs=[json.loads(p.read_text()) for p in (root/'allocation/observations').glob('*.json')]
    for i in range(4):
        pair=cases()[2*i:2*i+2];found=[next(x for x in proofs if x['label']==c['label']) for c in pair]
        assert found[0]['host']==found[1]['host'] and found[0]['gpu_uuid']!=found[1]['gpu_uuid']
    write(root/'FINAL-VERIFIED.json',{'passed':True,'planned_runs':8,'qualified_runs':sum(not (arm(root,c['size'])/'qwen/training'/c['label']/'DIVERGED.json').exists() for c in cases()),'paired_seed_host_and_gpu_isolation_verified':True,'statistics_sha256':sha(root/'statistics.json'),'selection_sha256':sha(root/'selection.json'),'source_sha256':sha(root/'source-sha256.json')})
    print('FINAL_INDEPENDENT_AUDIT_PASSED',flush=True)


if __name__=='__main__':audit(Path(sys.argv[1]))
