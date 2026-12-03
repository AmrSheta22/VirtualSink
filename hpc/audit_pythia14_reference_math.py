"""Independent CPU reconstruction of corrected 1.4B outputs and paired scaling."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def main(root):
    m=json.loads((root/'prepared.json').read_text());stats=json.loads((root/'statistics.json').read_text())
    manifest=json.loads((root/'source-sha256.json').read_text())
    for name,digest in manifest.items():assert sha(root/'release'/name)==digest,name
    for name,digest in m['assets'].items():assert sha(name)==digest,name
    counts={};values={};training={}
    for phase,n in [('dev',120),('test',360)]:
        count=0
        for f in sorted((root/'results'/phase).glob('*/*/complete.json')):
            p=f.parent;c=json.loads(f.read_text());i=json.loads((p/'identity.json').read_text());v=np.load(p/'losses.npy')
            assert i['phase']==phase and i['book'] in m['books'][phase]
            assert i['prepared_sha256']==sha(root/'prepared.json') and i['source_sha256']==sha(root/'source-sha256.json')
            assert i['evaluation_backend']=='official-combined-attn' and i['backend_sha256']==manifest['hpc/reference_math_prefix.py']
            assert v.shape==(i['book']['predictions'],) and np.isfinite(v).all()
            assert sha(p/'losses.npy')==c['loss_sha256'] and abs(float(v.mean())-c['ce'])<1e-10 and abs(float(v[1024:].mean())-c['post_ce'])<1e-10
            if phase=='test':assert i['development_review_sha256']==sha(root/'development-review.json')
            if i['policy'] not in ['natural','frozen']:
                assert i['checkpoint_sha256']==sha(root/'training'/i['policy']/'final.pt') and i['qualification']['cached_oracle_passed']
            values[phase,i['policy'],i['book']['key']]=v;count+=1
        assert count==n,(phase,count);counts[phase]=count
    for case in json.loads((root/'design.json').read_text())['cases']:
        p=root/'training'/case['label'];s=json.loads((p/'summary.json').read_text());o=json.loads((p/'oracle.json').read_text())
        assert s['steps']==case['steps'] and s['backbone_unchanged'] and s['no_new_optimizer_updates']
        assert s['final_sha256']==sha(p/'final.pt')==sha(s['parent_checkpoint']) and o['cached_oracle_passed']
        checkpoint=torch.load(p/'final.pt',map_location='cpu');resume=torch.load(p/'resume.pt',map_location='cpu')
        assert resume['step']==case['steps'] and all(torch.equal(v,resume['memory'][name]) for name,v in checkpoint.items())
        training[case['label']]={'checkpoint_sha256':s['final_sha256'],'oracle':o,'historical':json.loads((p/'historical-qualification.json').read_text())}
    transitions={}
    for domain,policies in stats['regions'].items():
        docs=[b for b in m['books']['test'] if b['domain']==domain];transitions[domain]={}
        for policy,regions in policies.items():
            for region,(a,z) in {'all':(0,None),'pre':(0,1020),'post':(1024,None),'beyond10':(10240,None)}.items():
                if region not in regions:continue
                actual=[float(values['test',policy,b['key']][a:z].mean()) for b in docs]
                np.testing.assert_allclose(actual,regions[region],atol=1e-12,rtol=0)
            transitions[domain][policy]=[float(values['test',policy,b['key']][1020:1024].mean()) for b in docs]
    # Reconstruct within-model factorial contrasts independently of the reporter.
    pairs={'diversity_small':('mixture',1024,'books',1024),'diversity_large':('mixture',4096,'books',4096),
           'volume_books':('books',4096,'books',1024),'volume_mixture':('mixture',4096,'mixture',1024)}
    for name,(left,ls,right,rs) in pairs.items():
        transfer=[]
        for domain in ['books','general','science']:
            pp=stats['regions'][domain]
            matrix=np.array([np.asarray(pp[f'{left}-{ls}-{seed}']['all'])-np.asarray(pp[f'{right}-{rs}-{seed}']['all']) for seed in [1729,1730]])
            assert abs(float(matrix.mean())-stats['contrasts'][name][domain]['delta_ce'])<1e-12
            if domain!='books':transfer.append(matrix.mean())
        assert abs(float(np.mean(transfer))-stats['contrasts'][name]['balanced_transfer']['delta_ce'])<1e-12
    # Same target documents/seed pairs across model sizes, not cross-tokenizer ranking.
    small=Path('/cluster/users/alex116u1/data/pythia-kv-diversity-volume-20261109-r2-storage')
    sm=json.loads((small/'prepared.json').read_text());small_ce={}
    assert sm['books']['test']==m['books']['test']
    for f in (small/'results/test').glob('*/*/complete.json'):
        p=f.parent;i=json.loads((p/'identity.json').read_text());c=json.loads(f.read_text());v=np.load(p/'losses.npy')
        assert np.isfinite(v).all() and sha(p/'losses.npy')==c['loss_sha256'] and v.shape==(i['book']['predictions'],)
        assert i['book'] in sm['books']['test'] and abs(v.mean()-c['ce'])<1e-10
        small_ce[i['policy'],i['book']['key']]=float(v.mean())
    assert len(small_ce)==360
    rng=np.random.RandomState(16112026)
    def boot(matrices):
        samples=[]
        for _ in range(20000):
            seeds=rng.randint(0,2,2);samples.append(float(np.mean([v[np.ix_(seeds,rng.randint(0,v.shape[1],v.shape[1]))].mean() for v in matrices])))
        delta=float(np.mean([v.mean() for v in matrices]))
        return {'delta_ce':delta,'ppl_percent':100*math.expm1(delta),'ci95_percent':(100*np.expm1(np.percentile(samples,[2.5,97.5]))).tolist(),
                'ci97_5_percent':(100*np.expm1(np.percentile(samples,[1.25,98.75]))).tolist(),'paired_seed_document_matrices':[v.tolist() for v in matrices]}
    interactions={}
    for steps in [1024,4096]:
        matrices={}
        for domain in ['books','general','science']:
            docs=[b for b in m['books']['test'] if b['domain']==domain]
            matrices[domain]=np.array([[
                (values['test',f'mixture-{steps}-{seed}',b['key']].mean()-values['test',f'books-{steps}-{seed}',b['key']].mean())
                -(small_ce[f'mixture-{steps}-{seed}',b['key']]-small_ce[f'books-{steps}-{seed}',b['key']]) for b in docs] for seed in [1729,1730]])
        interactions[str(steps)]={domain:boot([matrix]) for domain,matrix in matrices.items()}
        interactions[str(steps)]['balanced_transfer']=boot([matrices['general'],matrices['science']])
    result={'counts':counts,'all_eight_checkpoints_unchanged':True,'training':training,
        'independent_raw_means_and_primary_contrasts_passed':True,'transition_1020_1024':transitions,
        'statistics_sha256':sha(root/'statistics.json'),'source_sha256':sha(root/'source-sha256.json'),
        'model_size_interactions':interactions,'comparison_limit':'1.4B uses corrected official attention arithmetic; original410M decoder had passed official oracle. Two paired seeds, reused documents; exploratory scaling evidence.'}
    (root/'FINAL-VERIFIED.json').write_text(json.dumps(result,indent=2))
    print('FINAL_INDEPENDENT_AUDIT_PASSED',json.dumps(counts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
