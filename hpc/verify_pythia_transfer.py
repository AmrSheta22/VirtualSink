"""Independent raw-evidence reconstruction; imports no measured harness code."""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(root):
    manifest=json.loads((root/'data-manifest.json').read_text());source=json.loads((root/'source-sha256.json').read_text())
    for n,h in source.items():assert sha(root/'release'/n)==h,n
    docs=manifest['pg19'][:8]+manifest['scientific'];seeds=[1729,1730,1731]
    policies=['natural','frozen']+[f'{a}-v1e-3-{s}' for a in ['values','joint'] for s in seeds]+['prose0','prose1']
    arrays={};records=[];regions={'all':(0,2040),'pre':(0,1020),'transition':(1020,1024),'post':(1024,2040)}
    for cap in [1024,2048]:
        for p in policies:
            vs=[]
            for b in docs:
                folder=root/'pythia/results'/f'c{cap}'/p/b['key'];v=np.load(folder/'losses.npy');i=json.loads((folder/'identity.json').read_text());c=json.loads((folder/'complete.json').read_text())
                assert v.shape==(2040,) and np.isfinite(v).all()
                assert sha(folder/'losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-10 and abs(v[1024:].mean()-c['post_ce'])<1e-10
                assert i['source_sha256']==sha(root/'source-sha256.json') and i['data_manifest_sha256']==sha(root/'data-manifest.json')
                assert i['book']==b and i['policy']==p and i['capacity_saved']==cap and i['capacity_transient']==cap+1 and i['prefix_slots']==4 and i['cache_reset']
                assert i['gate_sha256']==sha(root/'pythia/validation.json')
                if p in manifest['pythia_checkpoints']:assert i['checkpoint']==manifest['pythia_checkpoints'][p]
                if p.startswith('prose'):assert i['initializer']['sha256']==sha(root/'pythia'/f'{p}.pt')
                vs.append(v);records.append({'policy':p,'capacity':cap,'book':b['key'],'loss_sha256':c['loss_sha256']})
            arrays[p,cap]=np.array(vs)
    rng=np.random.RandomState(8112026)
    def interval(d):
        # Whole paired seeds/documents, not individual token resampling.
        ss=rng.randint(0,3,(20000,3));dd=rng.randint(0,d.shape[1],(20000,d.shape[1]));samples=d[ss[:,:,None],dd[:,None,:]].mean((1,2))
        return {'delta_ce':float(d.mean()),'ppl_change_percent':float(100*np.expm1(d.mean())),'ci95_ce':np.percentile(samples,[2.5,97.5]).tolist(),'ci97_5_ce':np.percentile(samples,[1.25,98.75]).tolist(),'ci95_percent':(100*np.expm1(np.percentile(samples,[2.5,97.5]))).tolist(),'per_seed_ce':d.mean(1).tolist(),'per_document_ce':d.mean(0).tolist(),'document_wins':int((d.mean(0)<0).sum()),'seed_document_wins':int((d<0).sum())}
    result={};measured=json.loads((root/'pythia/statistics.json').read_text())
    for domain,ix in [('pg19',np.arange(8)),('scientific',np.arange(8,12))]:
        out={'policies':{},'arms':{}}
        for p in policies:
            out['policies'][p]={str(cap):{region:{'ce':float(arrays[p,cap][ix,a:b].mean()),'ppl':float(np.exp(arrays[p,cap][ix,a:b].mean()))} for region,(a,b) in regions.items()} for cap in [1024,2048]}
            for cap in [1024,2048]:
                for region in ['all','pre','post']:assert abs(out['policies'][p][str(cap)][region]['ppl']-measured['domains'][domain]['policies'][p][str(cap)][region])<1e-9
        for arm in ['values','joint']:
            out['arms'][arm]={}
            for cap in [1024,2048]:
                x=np.array([arrays[f'{arm}-v1e-3-{s}',cap][ix] for s in seeds]);out['arms'][arm][str(cap)]={}
                for region,(a,b) in regions.items():
                    ce=x[:,:,a:b].mean(2);natural=arrays['natural',cap][ix,a:b].mean(1);frozen=arrays['frozen',cap][ix,a:b].mean(1)
                    out['arms'][arm][str(cap)][region]={'ce':float(ce.mean()),'ppl':float(np.exp(ce.mean())),'vs_natural':interval(ce-natural),'vs_frozen':interval(ce-frozen)}
            small=np.array([arrays[f'{arm}-v1e-3-{s}',1024][ix,1024:].mean(1) for s in seeds]);large=np.array([arrays[f'{arm}-v1e-3-{s}',2048][ix,1024:].mean(1) for s in seeds]);fsmall=arrays['frozen',1024][ix,1024:].mean(1);flarge=arrays['frozen',2048][ix,1024:].mean(1)
            did=small-large-(fsmall-flarge);calibration=large-flarge
            assert abs(did.mean()-measured['domains'][domain]['contrasts'][arm+'_cache_penalty_difference_in_differences']['mean_ce'])<1e-12
            out['arms'][arm]['cache_penalty_difference']=interval(did);out['arms'][arm]['large_cache_calibration']=interval(calibration)
        result[domain]=out
    timings=[]
    for p in (root/'pythia/timing').glob('*/complete.json'):
        x=json.loads(p.read_text());assert x['source_sha256']==sha(root/'source-sha256.json');assert len(x['requests'])==4
        assert [r['book'] for r in x['requests']]==[b['key'] for b in docs[:2]+docs[8:10]]
        assert 'A100' in x['hardware']['device_name'] and x['hardware']['torch'].startswith('1.12.1')
        for row in x['requests']:
            assert row['predictions']==2040 and math.isfinite(row['seconds']) and row['seconds']>0 and row['cuda_stream_seconds']>0 and row['target_ce_max_error']<.003
            for moment in ['before','after']:
                st=row[moment];assert st['allocated_bytes.all.current']+st['inactive_split_bytes.all.current']<=st['reserved_bytes.all.current']
                assert st['allocated_bytes.all.peak']<=st['reserved_bytes.all.peak'] and st['inactive_split_bytes.all.peak']<=st['reserved_bytes.all.peak']
            assert row['after']['num_ooms']==0
        timings.append(x)
    assert len(timings)==18 and len({(t['policy'],t['capacity'],t['rep']) for t in timings})==18
    cost={}
    for cap in [1024,2048]:
        cost[str(cap)]={}
        for policy in ['natural','values-v1e-3-1729','joint-v1e-3-1729']:
            cases=sorted([x for x in timings if x['capacity']==cap and x['policy']==policy],key=lambda x:x['rep']);assert len(cases)==3
            seconds=[sum(r['seconds'] for r in x['requests']) for x in cases]
            def memory(key):return [max(r['after'][key] for r in x['requests'])/1048576 for x in cases]
            cost[str(cap)][policy]={'seconds_reps':seconds,'seconds_median':float(np.median(seconds)),'predictions_per_second_median':8160/float(np.median(seconds)),'cuda_seconds_reps':[sum(r['cuda_stream_seconds'] for r in x['requests']) for x in cases],'allocated_mib':memory('allocated_bytes.all.current'),'peak_allocated_mib':memory('allocated_bytes.all.peak'),'reserved_mib':memory('reserved_bytes.all.current'),'peak_reserved_mib':memory('reserved_bytes.all.peak'),'inactive_split_mib':memory('inactive_split_bytes.all.current'),'peak_inactive_split_mib':memory('inactive_split_bytes.all.peak')}
        base=cost[str(cap)]['natural']
        for p,x in cost[str(cap)].items():
            x['latency_change_percent']=100*(x['seconds_median']/base['seconds_median']-1)
            x['resident_allocated_change_percent']=100*(float(np.median(x['allocated_mib']))/float(np.median(base['allocated_mib']))-1)
    output={'independent':True,'quality_arrays':240,'loss_values':240*2040,'source_files':len(source),'domains':result,'cost':cost,'qualification_flags':{p:v['qualification'] for p,v in manifest['pythia_checkpoints'].items()},'loss_registry':records,'scope':'Pythia410M FP32, existing selected final1024 VLR1e-3 values/joint, original parallel training initialization, cache1024/2048, fixedprefixRoPE0..3/cache-relative positions, frozen original PrefixKVDecoder, 8newPG19+4scientific contexts, same2040targets/reset. Three seeds/four science docs are limited. No Qwen or new training inference.'}
    (root.parent/'independent-pythia-analysis.json').write_text(json.dumps(output,indent=2));return output
if __name__=='__main__':
    out=main(Path(sys.argv[1]));print(json.dumps({'arrays':out['quality_arrays'],'summary':{d:{a:{'small_all_ppl':v['1024']['all']['ppl'],'small_all_vs_natural_percent':v['1024']['all']['vs_natural']['ppl_change_percent'],'small_all_ci':v['1024']['all']['vs_natural']['ci95_percent'],'cache_difference':v['cache_penalty_difference']} for a,v in x['arms'].items()} for d,x in out['domains'].items()},'cost':out['cost']},indent=2))
