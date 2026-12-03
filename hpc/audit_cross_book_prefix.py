"""Independent raw-loss audit of the frozen cross-book prefix experiment."""
import hashlib,io,json,tarfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'artifacts/qwen-cross-book-prefix-20261116-v1'


def main():
    blob=(ROOT/'evidence.tar.gz').read_bytes();assert hashlib.sha256(blob).hexdigest()==json.loads((ROOT/'evidence-export.json').read_text())['sha256']
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:files={x.name:t.extractfile(x).read() for x in t.getmembers() if x.isfile()}
    j=lambda n:json.loads(files[n]);h=lambda n:hashlib.sha256(files[n]).hexdigest();p=j('plan.json');report=j('statistics.json');gate=j('validation.json');values={}
    assert files['plan.json']==(ROOT/'plan.json').read_bytes();assert h('qwen_cross_book_prefix.py')==p['runner_sha256']
    assert gate['same_content_gate_passed'] and gate['same_content_retained_prefix_max_ce']<.003
    assert gate['same_tokens_other_book_kv_bitwise_equal'] and len(gate['independent_delta_gates'])==3
    assert gate['strict_atol']==.003 and gate['strict_rtol']==.0001 and gate['all_finite']
    original=ROOT.parent/'kv-transfer-20261109-mohesr-confirmation-r2/final-evidence.tar.gz'
    with tarfile.open(original) as t:
        source=t.extractfile('source-sha256.json').read();manifest=t.extractfile('data-manifest.json').read()
        assert hashlib.sha256(source).hexdigest()==p['scientific_source_sha256']
        assert hashlib.sha256(manifest).hexdigest()==p['data_manifest_sha256']
        meta=json.loads(manifest)
        for doc in p['targets']:
            book=doc['key'];name='references/'+book+'/losses.npy';v=np.load(io.BytesIO(files[name]));ident=j('references/'+book+'/identity.json')
            assert ident['book']==doc and h(name)==ident['local_loss_sha256']
            old=t.extractfile('results/test/natural/'+book+'/losses.npy').read();assert hashlib.sha256(old).hexdigest()==ident['source_loss_sha256']
            np.testing.assert_array_equal(v,np.load(io.BytesIO(old))[:3072]);values['natural',book]=v
            tokens=t.extractfile('tokens/'+book+'.npy').read();assert hashlib.sha256(tokens).hexdigest()==doc['tokens']['qwen']['sha256']
        for doc,want in zip(p['donors'],p['donor_prefix_ids']):
            tokens=t.extractfile('tokens/'+doc['key']+'.npy').read();assert hashlib.sha256(tokens).hexdigest()==doc['tokens']['qwen']['sha256'];assert np.load(io.BytesIO(tokens))[:4].tolist()==want
    own_errors=[]
    for case in p['cases']:
        book=p['targets'][case['target']]['key'];policy=case['policy'];base='results/'+policy+'/'+book;v=np.load(io.BytesIO(files[base+'/losses.npy']));c=j(base+'/complete.json');i=j(base+'/identity.json')
        assert i['case']==case and i['book']==p['targets'][case['target']] and i['plan_sha256']==h('plan.json')
        assert i['model']==p['model'] and i['source_sha256']==p['scientific_source_sha256'] and i['no_training']
        assert i['cache_saved']==1024 and i['cache_transient']==1025 and c['prefix_unchanged']
        assert v.shape==(3072,) and np.isfinite(v).all() and h(base+'/losses.npy')==c['loss_sha256']
        assert abs(v.mean()-c['ce'])<1e-12 and abs(v[1024:].mean()-c['post_ce'])<1e-12
        if policy!='fifo':
            np.testing.assert_array_equal(v[:4],values['natural',book][:4])
            expected=p['targets'][case['target']] if policy=='own' else p['donors'][case['donor']]
            assert i['prefix_source']==expected
        if policy=='own':
            err=float(np.max(np.abs(v-values['natural',book])));assert err<.003 and abs(err-c['same_content_vs_natural_max_ce'])<1e-12;own_errors.append(err)
        if policy=='fifo':assert np.max(np.abs(v[:1024]-values['natural',book][:1024]))<1e-10
        values[policy,book]=v
    regions={'all':slice(None),'startup':slice(0,1020),'transition':slice(1020,1024),'post':slice(1024,None),'tail1024':slice(-1024,None)}
    for (policy,book),v in values.items():
        for region,s in regions.items():
            z=report['per_case'][policy+'/'+book][region];assert abs(v[s].mean()-z['ce'])<1e-12 and abs(np.exp(v[s].mean())-z['ppl'])<1e-10
    contrasts={}
    for control in ['natural','fifo']:
        for region,s in regions.items():
            matrix=np.array([[values['donor'+str(k),doc['key']][s].mean()-values[control,doc['key']][s].mean() for doc in p['targets']] for k in range(3)])
            z=report['contrasts'][control+'/'+region];np.testing.assert_allclose(matrix,z['matrix_ce'],atol=1e-12,rtol=0)
            assert abs(100*np.expm1(matrix.mean())-z['ppl_percent'])<1e-10
            contrasts[control+'/'+region]=z
    aggregate={}
    for policy in ['natural','own','donor0','donor1','donor2','fifo','donor_average']:
        aggregate[policy]={}
        for region,s in regions.items():
            labels=['donor0','donor1','donor2'] if policy=='donor_average' else [policy]
            ce=float(np.mean([values[label,doc['key']][s].mean() for label in labels for doc in p['targets']]))
            aggregate[policy][region]={'ce':ce,'ppl':float(np.exp(ce))}
    result={'verified_new_loss_arrays':20,'verified_reused_natural_arrays':4,'all_finite_and_hashes_and_identities_passed':True,'source_and_target_identity_verified':True,'max_own_content_error_full_cases':max(own_errors),'aggregate':aggregate,'contrasts':contrasts,'no_token_independent_significance_claim':True}
    (ROOT/'independent-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(aggregate,indent=2))


if __name__=='__main__':main()
