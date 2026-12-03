"""Independent local reconstruction from exported losses; no campaign imports."""
import argparse,hashlib,io,json,math,tarfile
import datetime
from pathlib import Path
import numpy as np


def audit(folder,kind):
    folder=Path(folder);blob=(folder/'final-evidence.tar.gz').read_bytes()
    export=json.loads((folder/'final-export.json').read_text())
    assert hashlib.sha256(blob).hexdigest()==export['sha256']
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tar:
        files={m.name:tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
        mtimes={m.name:m.mtime for m in tar.getmembers() if m.isfile()}
    def j(name):return json.loads(files[name])
    def sha(name):return hashlib.sha256(files[name]).hexdigest()
    report=j('statistics.json');verification=j('export-verification.json');source=sha('source-sha256.json')
    meta=j('data-manifest.json' if kind=='qwen' else 'prepared.json')
    selection=j('selection.json') if kind=='qwen' else None
    outcomes=j('checkpoint-outcomes.json') if kind=='pythia' else None
    raw={};counts={};identities={}
    for name in files:
        if not name.endswith('/complete.json') or not name.startswith('results/'):continue
        base=name.rsplit('/',1)[0];_,phase,policy,book=base.split('/')
        c=j(name);identity=j(base+'/identity.json');v=np.load(io.BytesIO(files[base+'/losses.npy']))
        assert v.ndim==1 and np.isfinite(v).all() and sha(base+'/losses.npy')==c['loss_sha256']
        assert len(v)==c['predictions'] and abs(float(v.mean())-c['ce'])<1e-10
        assert abs(float(v[1024:].mean())-c['post_ce'])<1e-10
        assert identity['policy']==policy and identity['source_sha256']==source
        assert identity['cache_saved']==1024 and identity['cache_transient']==1025 and identity['cache_reset']
        if kind=='qwen':
            docs=meta['qwen_dev'] if phase=='dev' else meta['pg19']+meta['scientific']
            b=next(d for d in docs if d['key']==book);token_name='tokens/'+book+'.npy'
            assert sha(token_name)==b['tokens']['qwen']['sha256']
            assert identity['data_manifest_sha256']==sha('data-manifest.json')
            assert identity['initial_sha256']==verification['initial_sha256']
            if phase=='test':assert identity['selection_sha256']==sha('selection.json')
        else:
            b=next(d for d in meta['books'][phase] if d['key']==book);token_name='tokens/'+phase+'/'+book+'.npy'
            assert sha(token_name)==b['token_sha256']==meta['assets'][b['path']]
            assert identity['prepared_sha256']==sha('prepared.json')
            if phase=='test':assert identity['development_review_sha256']==sha('development-review.json')
            if policy!='natural':assert identity['initializer']['sha256']==verification['initial_sha256']
        assert identity['book']==b
        tokens=np.load(io.BytesIO(files[token_name]));assert len(tokens)>=len(v)+1
        if policy not in ['natural','frozen','prose0','prose1']:
            expected=verification['checkpoints'][policy];s=j('training/'+policy+'/summary.json');q=j('training/'+policy+'/oracle.json')
            assert identity['checkpoint_sha256']==expected==s['final_sha256']
            assert identity['qualification']==q and q['independent_cached_oracle_passed' if kind=='qwen' else 'cached_oracle_passed'] is True
        raw[phase,policy,book]=v;identities[phase,policy,book]=identity;counts[phase]=counts.get(phase,0)+1
    assert counts==({'dev':48,'test':384} if kind=='qwen' else {'dev':108,'test':324}),counts
    # Verify every report's regional CE directly against the saved token losses.
    region_slices={'all':slice(None),'pre':slice(0,1020),'post':slice(1024,None),'beyond10':slice(10240,None)}
    domain_docs={'pg19':meta['pg19'],'scientific':meta['scientific']} if kind=='qwen' else {d:[b for b in meta['books']['test'] if b['domain']==d] for d in ['books','general','science']}
    domains=report['domains'] if kind=='qwen' else report['regions']
    for d,domain in domains.items():
        results=domain['results'] if kind=='qwen' else domain
        for policy,regions in results.items():
            for region,reported in regions.items():
                actual=[float(raw['test',policy,b['key']][region_slices[region]].mean()) for b in domain_docs[d]]
                np.testing.assert_allclose(actual,reported,atol=1e-12,rtol=0)
    def compare(policies,control,docs,region):
        ce=np.array([[raw['test',p,b['key']][region_slices[region]].mean() for b in docs] for p in policies])
        baseline=np.array([raw['test',control,b['key']][region_slices[region]].mean() for b in docs]);delta=ce-baseline
        rng=np.random.RandomState(16112026);nseed,ndoc=delta.shape
        si=rng.randint(nseed,size=(20000,nseed,1));di=rng.randint(ndoc,size=(20000,1,ndoc));draws=delta[si,di].mean((1,2))
        return {'ce':float(ce.mean()),'ppl':float(np.exp(ce.mean())),'baseline_ce':float(baseline.mean()),'baseline_ppl':float(np.exp(baseline.mean())),
                'ppl_percent':float(100*np.expm1(delta.mean())), 'ci95_percent':(100*np.expm1(np.percentile(draws,[2.5,97.5]))).tolist(),
                'ci97_5_percent':(100*np.expm1(np.percentile(draws,[1.25,98.75]))).tolist(),
                'per_seed_ppl_percent':(100*np.expm1(delta.mean(1))).tolist(),'document_wins':int((delta.mean(0)<0).sum()),'documents':ndoc}
    results={}
    if kind=='qwen':
        assert len(verification['checkpoints'])==12
        for policy in verification['checkpoints']:
            q=j('training/'+policy+'/oracle.json');assert q['independent_cached_oracle_passed'] and q['mixed_original_thresholds_passed']
        selected_epoch=datetime.datetime.fromisoformat(selection['selected_utc']).timestamp()
        assert all(mtimes[n]>=selected_epoch for n in files if n.startswith('results/test/') and n.endswith('/complete.json'))
        for arm,rate in selection['chosen_value_rates'].items():
            scores={}
            for tag in ['1e-4','1e-3']:
                labels=[f'{arm}-v{tag}-{s}' for s in [1729,1730,1731]]
                ce=float(np.mean([v[1024:].mean() for (phase,p,b),v in raw.items() if phase=='dev' and p in labels]))
                key=str(.0001 if tag=='1e-4' else .001);assert abs(ce-selection['development_scores'][arm][key])<1e-12;scores[float(key)]=ce
            best=min(scores.values());assert min(r for r,v in scores.items() if v<=best+1e-6)==rate
            labels=[f'{arm}-v'+('1e-3' if rate==.001 else '1e-4')+f'-{s}' for s in [1729,1730,1731]]
            for d,docs in domain_docs.items():
                results.setdefault(d,{})[arm]={}
                for region in ['all','pre','post']:
                    z=compare(labels,'natural',docs,region);results[d][arm][region]=z
                    if region=='post':assert abs(z['ppl_percent']-report['domains'][d]['contrasts'][arm+'_vs_natural']['ppl_percent'])<1e-10
    else:
        assert report['original_study_all_gates_passed'] is False and report['full_factorial_estimable'] is False
        assert sum(v['qualified'] for v in outcomes.values())==7
        failure=outcomes['mixture-1024-1729'];assert failure['status']=='FAILED_CACHED_ORACLE'
        assert failure['checkpoint_sha256']==verification['checkpoints']['mixture-1024-1729']
        assert not any(p=='mixture-1024-1729' for phase,p,b in raw)
        for condition,steps in [('books',1024),('books',4096),('mixture',4096)]:
            labels=[f'{condition}-{steps}-{s}' for s in [1729,1730]];label=f'{condition}-{steps}'
            for d,docs in domain_docs.items():
                results.setdefault(d,{})[label]={}
                for region in ['all','pre','post']:
                    z=compare(labels,'natural',docs,region);results[d][label][region]=z
                    if region in ['all','post']:assert abs(z['ppl_percent']-report['controls'][label][d][region+'_vs_natural']['ppl_percent'])<1e-10
    result={'kind':kind,'verified_cells':counts,'source_files_verified_at_export':verification['scientific_sources_verified'],
            'archive_sha256':export['sha256'],'all_raw_losses_finite_and_hash_verified':True,'all_report_region_means_reconstructed':True,
            'raw_ce_then_exp_contrasts':results,'uncertainty':'Independent20000crossed whole-document/paired-seed resamples; few seeds, exploratory contrasts; no token-independent inference.'}
    (folder/'independent-final-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps({'kind':kind,'verified':counts,'results':results},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);p.add_argument('--kind',choices=['qwen','pythia'],required=True);a=p.parse_args();audit(a.folder,a.kind)
