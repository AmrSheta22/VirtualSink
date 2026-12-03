"""Matched-token comparison with the historical standard parallel-captured initializer."""
import hashlib,io,json,tarfile
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]/'artifacts/pythia-weighted-prefix-20261118-v1'


def read(name):
    with tarfile.open(ROOT/name) as t:return {f.name:t.extractfile(f).read() for f in t.getmembers() if f.isfile()}


def main():
    export=json.loads((ROOT/'normal-init-export.json').read_text());assert hashlib.sha256((ROOT/'normal-init-evidence.tar.gz').read_bytes()).hexdigest()==export['sha256']
    old=read('normal-init-evidence.tar.gz');new=read('evidence.tar.gz');om=json.loads(old['prepared.json']);nm=json.loads(new['prepared.json']);assert om['model']==nm['model']
    oc=json.loads(old['source-sha256.json']);nc=json.loads(new['source-sha256.json'])
    same={name:oc[name]==nc[name] for name in ['src/virtualsink/uptraining/prefix_kv.py','src/virtualsink/uptraining/neox_streaming.py','hpc/run_kv_scale.py']}
    assert all(same.values())
    oi=torch.load(io.BytesIO(old['initial.pt']),map_location='cpu',weights_only=True);ni=torch.load(io.BytesIO(new['slots4/initial.pt']),map_location='cpu',weights_only=True)
    maximum=max((a[k]-b[k]).abs().max().item() for a,b in zip(oi,ni) for k in ['key','value'])
    delta=sum((a[k].double()-b[k].double()).square().sum().item() for a,b in zip(oi,ni) for k in ['key','value'])**.5
    denom=sum(a[k].double().square().sum().item() for a in oi for k in ['key','value'])**.5
    result={'same_model':True,'identical_attention_decoder_and_optimizer_source':same,'original_initializer':'parallel-captured first four PG19TRAINtokens, IDs15971 repeatedfourtimes; NOT Gaussian/random','new_four_initializer':'sequential capture of samefourtokenIDs','initial_max_absolute_delta':maximum,'initial_relative_l2_delta':delta/denom,'domains':{},'darwin':'No matched historical standard-initialization endpoint available; do not substitute another document.'}
    arrays={}
    for b in nm['books']['test']:
        if b['domain']=='science-book':continue
        key=b['key'];newtokens=np.load(io.BytesIO(new['data/'+Path(b['path']).name]));oldtokens=np.load(io.BytesIO(old['tokens/'+key+'.npy']));np.testing.assert_array_equal(newtokens,oldtokens[:len(newtokens)])
        for policy in ['natural','frozen','books-1024-1729','books-1024-1730']:
            base=f'results/{policy}/{key}';v=np.load(io.BytesIO(old[base+'/losses.npy']));c=json.loads(old[base+'/complete.json']);i=json.loads(old[base+'/identity.json'])
            assert hashlib.sha256(old[base+'/losses.npy']).hexdigest()==c['loss_sha256'] and np.isfinite(v).all() and abs(v.mean()-c['ce'])<1e-10
            assert i['source_sha256']==hashlib.sha256(old['source-sha256.json']).hexdigest() and i['prepared_sha256']==hashlib.sha256(old['prepared.json']).hexdigest()
            if policy.startswith('books'):
                seed=int(policy.rsplit('-',1)[1]);summary=json.loads(old[f'training/{seed}/summary.json']);q=json.loads(old[f'training/{seed}/oracle.json']);assert i['checkpoint_sha256']==summary['final_sha256'] and i['qualification']==q and q['cached_oracle_passed']
                np.testing.assert_array_equal(np.load(io.BytesIO(old[f'training/{seed}/block-order.npy'])),np.load(io.BytesIO(new[f'slots4/training/books-1024-{seed}/block-order.npy'])))
            arrays[policy,key]=v[:b['predictions']]
    for domain in ['books','science']:
        docs=[b for b in nm['books']['test'] if b['domain']==domain];result['domains'][domain]={}
        for region,s in [('all',slice(None)),('post',slice(1024,None))]:
            ce={}
            ce['normal_frozen']=float(np.mean([arrays['frozen',b['key']][s].mean() for b in docs]))
            ce['normal_trained']=float(np.mean([arrays[f'books-1024-{seed}',b['key']][s].mean() for seed in [1729,1730] for b in docs]))
            ce['natural']=float(np.mean([arrays['natural',b['key']][s].mean() for b in docs]))
            for name,policies in [('new_four_frozen',['frozen4']),('weighted_one_frozen',['frozen1']),('new_four_trained',['s4-1729','s4-1730']),('weighted_one_trained',['s1-1729','s1-1730'])]:
                ce[name]=float(np.mean([np.load(io.BytesIO(new[f'results/{p}/{b["key"]}/losses.npy']))[s].mean() for p in policies for b in docs]))
            result['domains'][domain][region]={'ppl':{k:float(np.exp(v)) for k,v in ce.items()},'new_four_vs_normal_trained_percent':float(100*np.expm1(ce['new_four_trained']-ce['normal_trained'])),'weighted_one_vs_normal_trained_percent':float(100*np.expm1(ce['weighted_one_trained']-ce['normal_trained']))}
    (ROOT/'normal-initialization-comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
