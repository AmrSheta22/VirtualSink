"""Independent local verification of every science-book loss and contrast."""
import hashlib,io,json,tarfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'artifacts/qwen-science-prefix-20261118-v1'


def main():
    blob=(ROOT/'evidence.tar.gz').read_bytes();export=json.loads((ROOT/'evidence-export.json').read_text());assert hashlib.sha256(blob).hexdigest()==export['sha256']
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:files={f.name:t.extractfile(f).read() for f in t.getmembers() if f.isfile()}
    j=lambda n:json.loads(files[n]);h=lambda n:hashlib.sha256(files[n]).hexdigest();p=j('plan.json');gate=j('validation.json');report=j('statistics.json');book=p['targets'][0];key=book['key']
    assert files['plan.json']==(ROOT/'plan.json').read_bytes()
    assert h('qwen_science_prefix_probe.py')==p['science_runner_sha256'] and h('qwen_cross_book_prefix.py')==p['runner_sha256']
    assert h('data/science-book.txt')==p['book_provenance']['body_sha256'] and h('data/science-book.npy')==book['tokens']['qwen']['sha256']
    ids=np.load(io.BytesIO(files['data/science-book.npy']));assert ids.shape==(8193,) and ids[:4].tolist()==p['target_prefix_ids'][0]
    assert gate['same_content_gate_passed'] and gate['same_content_retained_prefix_max_ce']<.003 and gate['plan_sha256']==h('plan.json')
    assert gate['atol']==.003 and gate['rtol']==.0001 and len(gate['donor_gates'])==3
    v=np.load(io.BytesIO(files[f'references/{key}/losses.npy']));c=j(f'references/{key}/complete.json');i=j(f'references/{key}/identity.json')
    assert v.shape==(8192,) and np.isfinite(v).all() and h(f'references/{key}/losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-12
    assert i['book']==book and i['policy']=='natural' and i['plan_sha256']==h('plan.json') and i['model']==p['model'];vals={'natural':v}
    max_own_error=0
    for case in p['cases']:
        policy=case['policy'];base=f'results/{policy}/{key}';c=j(base+'/complete.json');i=j(base+'/identity.json');v=np.load(io.BytesIO(files[base+'/losses.npy']))
        assert v.shape==(8192,) and np.isfinite(v).all() and h(base+'/losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-12 and abs(v[1024:].mean()-c['post_ce'])<1e-12
        assert i['book']==book and i['case']==case and i['plan_sha256']==h('plan.json') and i['source_sha256']==p['scientific_source_sha256'] and i['model']==p['model']
        assert i['target_token_sha256']==book['tokens']['qwen']['sha256'] and i['cache_saved']==1024 and i['cache_transient']==1025 and i['no_training'] and c['prefix_unchanged']
        if policy=='fifo':assert np.max(np.abs(v[:1024]-vals['natural'][:1024]))<1e-10
        else:
            np.testing.assert_array_equal(v[:4],vals['natural'][:4]);source=book if policy=='own' else p['donors'][case['donor']];assert i['prefix_source']==source
            assert i['prefix_token_ids']==(p['target_prefix_ids'][0] if policy=='own' else p['donor_prefix_ids'][case['donor']])
        if policy=='own':max_own_error=float(np.max(np.abs(v-vals['natural'])));assert max_own_error<.003 and abs(max_own_error-c['same_content_vs_natural_max_ce'])<1e-12
        vals[policy]=v
    regions={'all':slice(None),'startup':slice(0,1020),'transition':slice(1020,1024),'post':slice(1024,None),'tail1024':slice(-1024,None)}
    for region,s in regions.items():
        ce={policy:float(v[s].mean()) for policy,v in vals.items()};z=report['regions'][region]
        for policy,value in ce.items():assert abs(value-z['ce'][policy])<1e-12 and abs(np.exp(value)-z['ppl'][policy])<1e-10
        mean=float(np.mean([ce[f'donor{k}'] for k in range(3)]))
        assert abs(np.exp(mean)-z['donor_average_ppl'])<1e-10
        for control in ['natural','fifo']:assert abs(100*np.expm1(mean-ce[control])-z[f'donor_vs_{control}_ppl_percent'])<1e-10
    result={'new_swap_or_fifo_arrays_verified':5,'natural_baseline_verified':True,'predictions_each':8192,'all_finite_and_loss_sha_and_target_identity_passed':True,'all_report_regions_and_contrasts_independently_reconstructed':True,'own_vs_natural_max_target_ce_error':max_own_error,'book_source_note':p['book_provenance']['split_note'],'archive_sha256':export['sha256'],'regions':report['regions']}
    (ROOT/'independent-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps({'verified_arrays':6,'max_own_error':max_own_error,'post':report['regions']['post'],'all':report['regions']['all']},indent=2))


if __name__=='__main__':main()
