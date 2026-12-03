"""Bounded existing-checkpoint cache intervention and common-backend cost test."""
import argparse,gc,json,math,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from run_prefix_kv import load,write,sha
from run_kv_factorial import verify_sources
from kv_scale_recovery import finite_errors
from virtualsink.uptraining.prefix_kv import install,PrefixKVDecoder,capture
from virtualsink.uptraining.neox_streaming import NeoXDecoder
POLICIES=['natural','frozen']+[f'{a}-v1e-3-{s}' for a in ['values','joint'] for s in [1729,1730,1731]]+['prose0','prose1']


_MANIFEST={}
def manifest(root):
    key=str(root)
    if key not in _MANIFEST:
        m=json.loads((root/'data-manifest.json').read_text())
        for p,h in m['assets'].items():assert sha(p)==h,p
        _MANIFEST[key]=m
    return _MANIFEST[key]
def books(root):
    m=manifest(root);return m['pg19'][:8]+m['scientific']

class NaturalCommon:
    """Actual first-four-token priming, then the exact same PrefixKVDecoder math."""
    def __init__(self,model,capacity):self.model=model;self.capacity=capacity;self.primer=NeoXDecoder(model,capacity,4,True);self.count=0;self.decoder=None
    def step(self,token):
        if self.count<4:
            value=self.primer.step(token);self.count+=1
            if self.count==4:
                with torch.no_grad():
                    for layer,(k,v) in zip(self.model.gpt_neox.layers,self.primer.cache):layer.attention.virtual_keys.copy_(k[0]);layer.attention.virtual_values.copy_(v[0])
                self.primer=None;self.decoder=PrefixKVDecoder(self.model,self.capacity)
            return value
        return self.decoder.step(token)

def model(root,policy,capacity):
    m=manifest(root);initial=torch.load(m['pythia_initial'],map_location='cpu');pairs=[(p['key'].cuda(),p['value'].cuda()) for p in initial]
    network=load();install(network,pairs,capacity)
    checkpoint=None
    if policy in m['pythia_checkpoints']:
        item=m['pythia_checkpoints'][policy];assert sha(item['path'])==item['sha256'];network.load_state_dict(torch.load(item['path'],map_location='cpu'),strict=False);checkpoint=item
    elif policy.startswith('prose'):
        pairs=torch.load(root/'pythia'/f'{policy}.pt',map_location='cpu')
        with torch.no_grad():
            for layer,(k,v) in zip(network.gpt_neox.layers,pairs):layer.attention.virtual_keys.copy_(k);layer.attention.virtual_values.copy_(v)
    return network,checkpoint

def gate(root):
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    from streaming_llm.kv_cache import StartRecentKVCache
    out=root/'pythia';out.mkdir(exist_ok=True);m=manifest(root)
    for i,prefix in enumerate(m['training_prefixes']['pythia']):
        network=load();primer=NeoXDecoder(network,1024,4,True)
        for token in torch.tensor(prefix,device='cuda'):primer.step(token)
        pairs=[(k[0].detach().clone(),v[0].detach().clone()) for k,v in primer.cache];del primer;torch.save(pairs,out/f'prose{i}.pt');del network,pairs;gc.collect();torch.cuda.empty_cache()
    ids=torch.tensor(np.load(books(root)[0]['tokens']['pythia']['path']),device='cuda');results={}
    for capacity in [1024,2048]:
        network,_=model(root,'frozen',capacity);teacher=load();enable_gpt_neox_pos_shift_attention(teacher)
        past=tuple((l.attention.virtual_keys[None].detach().clone(),l.attention.virtual_values[None].detach().clone()) for l in network.gpt_neox.layers);cache=StartRecentKVCache(4,capacity-4);decoder=PrefixKVDecoder(network,capacity);maximum=0.
        for i,t in enumerate(ids[:2*capacity+17]):
            with torch.no_grad():reference=teacher(t.reshape(1,1),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True);past=cache(reference.past_key_values)
            actual=decoder.step(t);finite_errors(actual,reference.logits[0,0]);torch.testing.assert_close(actual,reference.logits[0,0],atol=.003,rtol=.0001);maximum=max(maximum,(actual-reference.logits[0,0]).abs().max().item())
            if (i+1)%512==0:print('PYTHIA_CACHED_GATE',capacity,i+1,maximum,flush=True)
        del teacher,past,decoder;gc.collect();torch.cuda.empty_cache()
        original=NeoXDecoder(network,capacity,4,True);common=NaturalCommon(network,capacity);maxce=0.
        for i,t in enumerate(ids[:2*capacity+17]):
            a=original.step(t);b=common.step(t);target=ids[i+1:i+2];error=finite_errors(a,b,target)[2];assert error<.003;maxce=max(maxce,error)
        results[str(capacity)]={'cached_hf_max_logit':maximum,'common_vs_natural_max_target_ce':maxce,'predictions':2*capacity+17}
        del network,common,original;gc.collect();torch.cuda.empty_cache()
    write(out/'validation.json',{'capacities':results,'gates_passed':True,'source_sha256':sha(root/'source-sha256.json')})

def identity(root,book,policy,capacity,checkpoint):
    return {'model':'Pythia410MFP32','book':book,'policy':policy,'capacity_saved':capacity,'capacity_transient':capacity+1,'prefix_slots':4,'positions':'prefix0..3,cache-relative recent/query','decoder':'NaturalCommon/PrefixKVDecoder shared post-priming math','checkpoint':checkpoint,'initializer':({'kind':'first4currentarticle','token_ids':np.load(book['tokens']['pythia']['path'])[:4].astype(int).tolist()} if policy=='natural' else {'kind':'sequential_training_prose','sha256':sha(root/'pythia'/f'{policy}.pt')} if policy.startswith('prose') else {'kind':'original_parallel_training_prefix','sha256':sha(manifest(root)['pythia_initial'])}),'source_sha256':sha(root/'source-sha256.json'),'data_manifest_sha256':sha(root/'data-manifest.json'),'cache_reset':True,'objective':'existing final1024 full-block CE; no new training','gate_sha256':sha(root/'pythia/validation.json')}

def cell(root,index,policy,capacity):
    assert (root/'pythia/validation.json').exists();book=books(root)[index];folder=root/'pythia/results'/f'c{capacity}'/policy/book['key']
    if (folder/'complete.json').exists():checked(root,index,policy,capacity);return
    folder.mkdir(parents=True,exist_ok=False);network,checkpoint=model(root,policy,capacity);decoder=NaturalCommon(network,capacity) if policy=='natural' else PrefixKVDecoder(network,capacity)
    ids=torch.tensor(np.load(book['tokens']['pythia']['path'])[:2041],device='cuda');write(folder/'identity.json',identity(root,book,policy,capacity,checkpoint));losses=[];start=time.monotonic()
    for i,t in enumerate(ids[:-1]):
        value=decoder.step(t);assert torch.isfinite(value).all();loss=torch.nn.functional.cross_entropy(value[None],ids[i+1:i+2]).item();assert math.isfinite(loss);losses.append(loss)
        if (i+1)%256==0:write(folder/'progress.json',{'predictions':i+1,'budget':2040,'elapsed_seconds':time.monotonic()-start})
    np.save(folder/'losses.npy',np.array(losses,dtype='<f8'));write(folder/'complete.json',{'predictions':2040,'ce':float(np.mean(losses)),'post_ce':float(np.mean(losses[1024:])),'loss_sha256':sha(folder/'losses.npy'),'elapsed_seconds':time.monotonic()-start})

def checked(root,index,policy,capacity):
    b=books(root)[index];p=root/'pythia/results'/f'c{capacity}'/policy/b['key'];i=json.loads((p/'identity.json').read_text());c=json.loads((p/'complete.json').read_text());v=np.load(p/'losses.npy')
    assert v.shape==(2040,) and np.isfinite(v).all() and sha(p/'losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-10
    assert i['book']==b and i['source_sha256']==sha(root/'source-sha256.json') and i['data_manifest_sha256']==sha(root/'data-manifest.json') and i['policy']==policy and i['capacity_saved']==capacity
    if policy in manifest(root)['pythia_checkpoints']:assert i['checkpoint']==manifest(root)['pythia_checkpoints'][policy]
    return v

def worker(root,index):
    for capacity in [1024,2048]:
        for policy in POLICIES:subprocess.run([sys.executable,__file__,'cell','--root',str(root),'--index',str(index),'--policy',policy,'--capacity',str(capacity)],check=True)

def timing(root,index):
    policies=['natural','values-v1e-3-1729','joint-v1e-3-1729'];cases=[(p,c,r) for r in range(3) for c in [1024,2048] for p in policies];np.random.RandomState(8112026).shuffle(cases);policy,capacity,rep=cases[index]
    folder=root/'pythia/timing'/f'{policy}-{capacity}-{rep}';folder.mkdir(parents=True,exist_ok=False);network,checkpoint=model(root,policy,capacity);hardware={'device_name':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda,'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')};requests=books(root)[:2]+books(root)[8:10];rows=[]
    for book in requests:
        ids=torch.tensor(np.load(book['tokens']['pythia']['path'])[:2041],device='cuda');torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();before=torch.cuda.memory_stats();event0=torch.cuda.Event(enable_timing=True);event1=torch.cuda.Event(enable_timing=True)
        start=time.perf_counter();event0.record();decoder=NaturalCommon(network,capacity) if policy=='natural' else PrefixKVDecoder(network,capacity);losses=[]
        for i,t in enumerate(ids[:-1]):losses.append(torch.nn.functional.cross_entropy(decoder.step(t)[None],ids[i+1:i+2]).item())
        event1.record();torch.cuda.synchronize();seconds=time.perf_counter()-start;after=torch.cuda.memory_stats()
        reference=checked(root,books(root).index(book),policy,capacity);assert np.isfinite(losses).all() and np.max(np.abs(np.array(losses)-reference))<.003
        rows.append({'book':book['key'],'seconds':seconds,'cuda_stream_seconds':event0.elapsed_time(event1)/1000,'predictions':2040,'before':before,'after':after,'target_ce_max_error':float(np.max(np.abs(np.array(losses)-reference)))})
        del decoder
    write(folder/'complete.json',{'policy':policy,'capacity':capacity,'rep':rep,'hardware':hardware,'requests':rows,'source_sha256':sha(root/'source-sha256.json'),'scope':'same shared dynamic prefix backend; model load excluded/reset and actual natural priming included; serialized single-request4fixedcontexts; no per-step I/O/stats/telemetry; CUDAevents includehostidle'})

def report(root):
    result={};matrices={};rng=np.random.RandomState(8112026)
    def bootstrap(d):
        samples=[float(d[np.ix_(rng.randint(0,3,3),rng.randint(0,d.shape[1],d.shape[1]))].mean()) for _ in range(20000)]
        return {'mean_ce':float(d.mean()),'interval95_ce':np.percentile(samples,[2.5,97.5]).tolist(),'interval97_5_ce':np.percentile(samples,[1.25,98.75]).tolist(),'per_seed':d.mean(1).tolist(),'per_document':d.mean(0).tolist()}
    for domain,indices in [('pg19',list(range(8))),('scientific',list(range(8,12)))]:
        matrices[domain]={};values={p:{c:np.array([checked(root,i,p,c) for i in indices]) for c in [1024,2048]} for p in POLICIES};result[domain]={'policies':{},'contrasts':{}}
        for p in POLICIES:result[domain]['policies'][p]={str(c):{r:float(np.exp(v[:,a:b].mean())) for r,a,b in [('pre',0,1020),('post',1024,2040),('all',0,2040)]} for c,v in values[p].items()}
        frozen=values['frozen'][1024][:,1024:].mean(1)-values['frozen'][2048][:,1024:].mean(1)
        for arm in ['values','joint']:
            matrix=np.array([values[f'{arm}-v1e-3-{s}'][1024][:,1024:].mean(1)-values[f'{arm}-v1e-3-{s}'][2048][:,1024:].mean(1)-frozen for s in [1729,1730,1731]])
            matrices[domain][arm]=matrix;result[domain]['contrasts'][arm+'_cache_penalty_difference_in_differences']=bootstrap(matrix)
            calibration=np.array([values[f'{arm}-v1e-3-{s}'][2048][:,1024:].mean(1)-values['frozen'][2048][:,1024:].mean(1) for s in [1729,1730,1731]])
            result[domain]['contrasts'][arm+'_large_cache_calibration']=bootstrap(calibration)
    balanced={}
    for arm in ['values','joint']:
        samples=[]
        for _ in range(20000):
            ss=rng.randint(0,3,3);samples.append(.5*sum(matrices[d][arm][np.ix_(ss,rng.randint(0,matrices[d][arm].shape[1],matrices[d][arm].shape[1]))].mean() for d in ['pg19','scientific']))
        balanced[arm]={'mean_ce':float(.5*sum(matrices[d][arm].mean() for d in matrices)),'interval95_ce':np.percentile(samples,[2.5,97.5]).tolist(),'interval97_5_ce':np.percentile(samples,[1.25,98.75]).tolist(),'weighting':'Equal domains; paired seeds shared across domains, documents resampled within domain'}
    timing=[json.loads(p.read_text()) for p in (root/'pythia/timing').glob('*/complete.json')];assert len(timing)==18
    write(root/'pythia/statistics.json',{'domains':result,'balanced_domain_cache_penalty_contrasts':balanced,'timing':timing,'quality_cells':240,'source_sha256':sha(root/'source-sha256.json'),'qualification_flags':manifest(root)['pythia_checkpoints'],'scope':'Same targets/cache intervention. No new training. Contextscientific is LMloss notQAaccuracy. Four second-domain documents,3pairedseeds,K80only; timing4fixedcontexts,no productionservingclaim.'})
    (root/'pythia/REPORT.md').write_text('# Pythia cache/domain/cost experiment complete\n\nAll240qualitycells and18freshprocesscostcases complete. See statistics.json for per-domain same-target contrasts, flags and costs. Independent verification required before final scientific interpretation.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['gate','worker','cell','timing','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--policy');p.add_argument('--capacity',type=int);a=p.parse_args();assert os.environ.get('SLURM_JOB_ID');verify_sources(a.root);torch.set_num_threads(4)
    if a.mode=='gate':gate(a.root)
    elif a.mode=='worker':worker(a.root,a.index)
    elif a.mode=='cell':cell(a.root,a.index,a.policy,a.capacity)
    elif a.mode=='timing':timing(a.root,a.index)
    else:report(a.root)
