"""Independent checkpoint, trajectory and raw-loss reconstruction for initializer study."""
import hashlib,io,json,tarfile
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]/'artifacts/pythia-weighted-prefix-20261118-v1'


def main():
    blob=(ROOT/'evidence.tar.gz').read_bytes();export=json.loads((ROOT/'evidence-export.json').read_text());assert hashlib.sha256(blob).hexdigest()==export['sha256']
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:files={x.name:t.extractfile(x).read() for x in t.getmembers() if x.isfile()}
    j=lambda n:json.loads(files[n]);sha=lambda n:hashlib.sha256(files[n]).hexdigest();load=lambda n:torch.load(io.BytesIO(files[n]),map_location='cpu',weights_only=False)
    meta=j('prepared.json');report=j('statistics.json');w=j('weighting.json');source=sha('source-sha256.json');weights=torch.tensor(w['weights'],dtype=torch.float64);totals=torch.tensor(w['totals'],dtype=torch.float64)
    assert weights.shape==(24,16,4) and torch.isfinite(weights).all() and (weights>=0).all();torch.testing.assert_close(weights,totals/totals.sum(-1,keepdim=True),atol=0,rtol=0)
    four=load('slots4/initial.pt');one=load('slots1/initial.pt')
    for layer in range(24):
        for component in ['key','value']:torch.testing.assert_close(one[layer][component],(four[layer][component].double()*weights[layer,:,:,None]).sum(1,keepdim=True).float(),atol=0,rtol=0)
    outcomes={};orders={}
    for count in [4,1]:
        initial=sha(f'slots{count}/initial.pt');assert j(f'slots{count}/prepared.json')['initial_sha256']==initial
        gate=j(f'slots{count}/validation.json');assert gate['cached_oracle_passed'] and gate['source_sha256']==source
        for seed in [1729,1730]:
            label=f's{count}-{seed}';base=f'slots{count}/training/books-1024-{seed}';summary=j(base+'/summary.json');oracle=j(base+'/oracle.json');identity=j(base+'/identity.json');final=load(base+'/final.pt');resume=load(base+'/resume.pt')
            assert summary['identity']==identity==resume['identity'] and summary['steps']==1024 and summary['input_tokens']==4194304 and summary['backbone_unchanged'] and summary['inactive_unchanged']
            assert identity['source_sha256']==source and identity['initial_sha256']==initial and identity['prepared_sha256']==sha(f'slots{count}/prepared.json')
            assert oracle['cached_oracle_passed'] and summary['final_sha256']==sha(base+'/final.pt')
            assert final.keys()==resume['memory'].keys() and all(torch.equal(v,resume['memory'][n]) and torch.isfinite(v).all() for n,v in final.items())
            assert sum(v.numel() for v in final.values())==49152*count
            assert resume['step']==1024 and resume['scheduler']['last_epoch']==1024
            assert sum(len(g['params']) for g in resume['optimizer']['param_groups'])==48
            for state in resume['optimizer']['state'].values():
                for name,v in state.items():
                    if isinstance(v,torch.Tensor):assert torch.isfinite(v).all()
                assert int(state['step'])==1024
            order=np.load(io.BytesIO(files[base+'/block-order.npy']));assert sha(base+'/block-order.npy')==identity['block_order_sha256'];assert np.array_equal(order,np.random.RandomState(seed).permutation(np.arange(1,2049)));orders[count,seed]=order
            metrics=[json.loads(x) for x in files[base+'/metrics.jsonl'].decode().splitlines()];updates=[json.loads(x) for x in files[base+'/updates.jsonl'].decode().splitlines()]
            assert [x['step'] for x in metrics]==[x['step'] for x in updates]==list(range(1,1025))
            assert all(np.isfinite(x['lm_ce']) and np.isfinite(x['gradient_global_preclip']) for x in metrics)
            outcomes[label]={'checkpoint_sha256':summary['final_sha256'],'cached_oracle_passed':True,'cached_max_logit_error':oracle['cached_max_logit_error'],'mixed_original_thresholds_passed':oracle['mixed_original_thresholds_passed'],'mixed_max_target_ce':oracle['mixed_max_target_ce'],'training_hours':summary['training_seconds']/3600,'clipped_steps':sum(x['clipped'] for x in metrics),'mean_ce_last256':float(np.mean([x['lm_ce'] for x in metrics[-256:]]))}
    for seed in [1729,1730]:np.testing.assert_array_equal(orders[4,seed],orders[1,seed])
    vals={}
    for policy,docs in report['results'].items():
        for b in meta['books']['test']:
            key=b['key'];base=f'results/{policy}/{key}';i=j(base+'/identity.json');c=j(base+'/complete.json');v=np.load(io.BytesIO(files[base+'/losses.npy']))
            assert i['book']==b and i['policy']==policy and i['model']==meta['model'] and i['source_sha256']==source and i['prepared_sha256']==sha('prepared.json') and i['cache_reset']
            assert i['cache_saved']==1024 and i['cache_transient']==1025
            assert v.shape==(b['predictions'],) and np.isfinite(v).all() and sha(base+'/losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-12 and abs(v[1024:].mean()-c['post_ce'])<1e-12
            token='data/'+Path(b['path']).name;assert sha(token)==b['token_sha256'];assert len(np.load(io.BytesIO(files[token])))==len(v)+1
            if policy!='natural':assert i['initial_sha256']==sha(f'slots{i["slots"]}/initial.pt')
            if policy.startswith('s'):
                assert i['checkpoint_sha256']==outcomes[policy]['checkpoint_sha256'];count,seed=map(int,policy[1:].split('-'));assert i['qualification']==j(f'slots{count}/training/books-1024-{seed}/oracle.json')
            for region,s in [('all',slice(None)),('startup',slice(0,1020)),('post',slice(1024,None))]:assert abs(v[s].mean()-docs[key][region])<1e-12
            vals[policy,key]=v
    assert len(vals)==63 and len(outcomes)==4 and all(x['qualified'] for x in report['outcomes'].values())
    domains={d:[b for b in meta['books']['test'] if b['domain']==d] for d in ['books','science','science-book']};results={}
    for domain,docs in domains.items():
        results[domain]={}
        for region,s in [('all',slice(None)),('startup',slice(0,1020)),('post',slice(1024,None))]:
            ce={policy:float(np.mean([vals[policy,b['key']][s].mean() for b in docs])) for policy in report['results']}
            ce['trained4']=float(np.mean([ce[f's4-{seed}'] for seed in [1729,1730]]));ce['trained1']=float(np.mean([ce[f's1-{seed}'] for seed in [1729,1730]]))
            contrasts={}
            for label,left,right in [('one_vs_four','s1','s4'),('one_vs_natural','s1','natural'),('four_vs_natural','s4','natural'),('one_vs_frozen','s1','frozen1'),('four_vs_frozen','s4','frozen4')]:
                matrix=np.array([[vals[f'{left}-{seed}',b['key']][s].mean()-vals[f'{right}-{seed}' if right=='s4' else right,b['key']][s].mean() for b in docs] for seed in [1729,1730]])
                rng=np.random.RandomState(18112026);ss=rng.randint(2,size=(20000,2,1));dd=rng.randint(len(docs),size=(20000,1,len(docs)));draws=matrix[ss,dd].mean((1,2))
                contrasts[label]={'ppl_percent':float(100*np.expm1(matrix.mean())),'per_seed_ppl_percent':(100*np.expm1(matrix.mean(1))).tolist(),'document_wins':int((matrix.mean(0)<0).sum()),'documents':len(docs),'ci95_percent':(100*np.expm1(np.percentile(draws,[2.5,97.5]))).tolist() if len(docs)>1 else None}
            results[domain][region]={'ce':ce,'ppl':{k:float(np.exp(v)) for k,v in ce.items()},'contrasts':contrasts}
    result={'verified_raw_arrays':63,'verified_training_final_vs_resume':4,'all_training_steps_unique_and_finite':True,'same_seed_data_order_matched':True,'weighted_initialization_exactly_reconstructed':True,'source_files_verified_at_export':export['source_files_verified'],'outcomes':outcomes,'results':results,'limitations':'Two paired seeds, reused fourbook/fourpaper documents, one sciencebook. Paired document/seed resampling, no tokens as independent replicates; no significance claim. FirstfouranchorIDs identical; slot/parameter/recent capacity and RoPEcount change together.'}
    (ROOT/'independent-final-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps({'outcomes':outcomes,'results':results},indent=2))


if __name__=='__main__':main()
