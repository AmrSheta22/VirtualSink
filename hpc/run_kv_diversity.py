"""One-GPU factorial orchestration around the repaired, unchanged optimizer recipe."""
import argparse,datetime,gc,json,math,os,sys,time
from pathlib import Path
import numpy as np
import torch
import run_kv_scale as legacy
from run_prefix_kv import ASSETS,sha,write,load,memory_state
from run_kv_factorial import verify_sources,setup
from run_pythia_cache_intervention import NaturalCommon
from virtualsink.uptraining.prefix_kv import PrefixKVDecoder
from virtualsink.uptraining.neox_streaming import NeoXDecoder
from kv_scale_recovery import reconcile_metrics,finite_errors
from kv_diversity_plan import cases,policies,factor,contrast_pairs,PHASE_BUDGET_HOURS
_META={}

class BudgetExhausted(Exception):pass

def metadata(root):
    if str(root) not in _META:
        m=json.loads((root/'prepared.json').read_text())
        for p,h in m['assets'].items():assert sha(p)==h,p
        assert sha(root/'initial.pt')==m['initial_sha256'] and sha(root/'design.json')==m['design_sha256'];_META[str(root)]=m
    return _META[str(root)]

def configure(root,index):
    case=cases()[index];m=metadata(root)
    legacy.STEPS=case['steps'];legacy.TRAIN_BLOCKS=case['blocks'];legacy.KEY_RATE=1e-4
    legacy.training_cases=cases;legacy.schedule_factor=lambda step:factor(step,case['steps'])
    legacy.metadata=lambda r:{**metadata(r),'train_path':m['cases'][index]['train_path']}
    return case

def reproduction(root,index):
    case=cases()[index];p=root/'training'/case['label']
    if case['condition']=='books' and case['steps']==1024:
        ref=metadata(root)['short_book_reproduction_references'][str(case['seed'])];assert sha(ref['path'])==ref['sha256'];a=torch.load(p/'final.pt',map_location='cpu');b=torch.load(ref['path'],map_location='cpu');assert a.keys()==b.keys()
        delta=math.sqrt(sum((a[n].double()-b[n].double()).square().sum().item() for n in a));denom=math.sqrt(sum(b[n].double().square().sum().item() for n in b))
        write(p/'reproduction.json',{'reference_sha256':ref['sha256'],'tensor_bitwise_equal':all(torch.equal(a[n],b[n]) for n in a),'max_absolute_change':max((a[n]-b[n]).abs().max().item() for n in a),'relative_l2':delta/max(denom,1e-30),'interpretation':'Report differences; never retry/reselect checkpoints to force numerical reproduction.'})

def qualify(root,index):
    configure(root,index);legacy.qualify(root,index);reproduction(root,index)

def train(root,index):
    case=configure(root,index);p=root/'training'/case['label'];p.mkdir(parents=True,exist_ok=True)
    if (p/'DIVERGED.json').exists():return
    if (p/'summary.json').exists():assert sha(p/'final.pt')==json.loads((p/'summary.json').read_text())['final_sha256'];return
    if (p/'qualification-input.json').exists() and (p/'final.pt').exists():qualify(root,index);return
    first=int(torch.load(p/'resume.pt',map_location='cpu')['step']) if (p/'resume.pt').exists() else 0
    reconcile_metrics(p/'updates.jsonl',first)
    original=torch.optim.AdamW
    class MeasuredAdamW(original):
        """Observe actual updates; the inherited AdamW computation is unchanged."""
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.update_number=first
        def step(self,*args,**kwargs):
            before={g['name']:[x.detach().clone() for x in g['params']] for g in self.param_groups}
            result=super().step(*args,**kwargs);self.update_number+=1;row={'step':self.update_number,'groups':{}}
            for group in self.param_groups:
                name=group['name'];old=before[name];delta=math.sqrt(sum((x.detach().double()-b.double()).square().sum().item() for x,b in zip(group['params'],old)));norm=math.sqrt(sum(b.double().square().sum().item() for b in old))
                row['groups'][name]={'optimizer_update_l2':delta,'relative_optimizer_update':delta/max(norm,1e-30),'parameter_norm_before':norm}
            with (p/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            return result
    torch.optim.AdamW=MeasuredAdamW
    # Reuse the repaired optimizer loop, finite-aware oracle and recovery logs.
    try:
        legacy.train(root,index)
        reproduction(root,index)
    except FloatingPointError as error:
        rows=[json.loads(x) for x in (p/'metrics.jsonl').read_text().splitlines()] if (p/'metrics.jsonl').exists() else []
        write(p/'DIVERGED.json',{'case':case,'last_completed_step':rows[-1]['step'] if rows else 0,'error':repr(error),'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json'),'classification':'Nonfinite scientific optimization outcome; no rescue/reseed/retry or rate change.'})
    finally:torch.optim.AdamW=original

def gate(root):
    configure(root,0);probe,selected=setup(root,'joint');before=memory_state(probe);base=legacy.backbone_hash(probe);data=np.memmap(metadata(root)['cases'][0]['train_path'],dtype='<i8',mode='r');block=int(np.random.RandomState(1729).permutation(np.arange(1,2049))[0]);ids=torch.tensor(data[block*2048:block*2048+1153].copy(),device='cuda')[None]
    probe.gradient_checkpointing_enable();probe.enable_input_require_grads();probe.train();opt=torch.optim.AdamW([{'params':[p for n,p in probe.named_parameters() if p.requires_grad and n.endswith('.virtual_keys')],'lr':1e-4},{'params':[p for n,p in probe.named_parameters() if p.requires_grad and n.endswith('.virtual_values')],'lr':1e-3}],weight_decay=0.,foreach=False);loss=legacy.language_loss(probe,ids);assert torch.isfinite(loss);loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in selected);torch.nn.utils.clip_grad_norm_(selected,1.,error_if_nonfinite=True);opt.step();after=memory_state(probe)
    update={k:math.sqrt(sum((v.double()-before[n].double()).square().sum().item() for n,v in after.items() if n.endswith('.virtual_'+k))) for k in ['keys','values']};assert all(v>0 for v in update.values()) and legacy.backbone_hash(probe)==base
    del probe,opt,selected,ids,loss,data;gc.collect();torch.cuda.empty_cache()
    result=legacy.oracle(root);m,_=setup(root);ids=np.load(ASSETS/'data/pythia28-test.npz')['book000'][:1154];ids=torch.tensor(ids,device='cuda');a=NeoXDecoder(m,1024,4,True);b=NaturalCommon(m,1024);maximum=0.
    for i,t in enumerate(ids[:-1]):
        error=finite_errors(a.step(t),b.step(t),ids[i+1:i+2])[2];assert error<.003;maximum=max(maximum,error)
    del m,a,b;gc.collect();torch.cuda.empty_cache();write(root/'validation.json',{**result,'natural_common_max_ce':maximum,'training_only_discarded_probe_update_l2':update,'probe_backbone_unchanged':True,'source_sha256':sha(root/'source-sha256.json')})

def budget(root,phase):
    import subprocess
    folder=root/'allocation-time'/phase;folder.mkdir(parents=True,exist_ok=True)
    job=os.environ['SLURM_JOB_ID'];p=folder/(job+'.json')
    if not p.exists():
        info=subprocess.check_output(['scontrol','show','job','-o',job],text=True);started=next(x.split('=',1)[1] for x in info.split() if x.startswith('StartTime='));start=datetime.datetime.fromisoformat(started).timestamp()
        for prior in folder.glob('*.json'):
            row=json.loads(prior.read_text());raw=subprocess.check_output(['sacct','-n','-P','-j',row['job_id'],'--format=JobIDRaw,ElapsedRaw'],text=True)
            durations=[float(x.split('|')[1]) for x in raw.splitlines() if x.split('|')[0]==row['job_id']]
            if durations:row['elapsed_seconds']=max(row['elapsed_seconds'],max(durations));write(prior,row)
    else:start=json.loads(p.read_text())['started_epoch']
    # One allocation at a time. Existing file also supports fresh subprocesses.
    if p.exists():start=json.loads(p.read_text())['started_epoch']
    elapsed=max(0.,time.time()-start);write(p,{'job_id':job,'started_epoch':start,'elapsed_seconds':elapsed})
    total=sum(json.loads(f.read_text())['elapsed_seconds'] for f in folder.glob('*.json'))
    if total>=PHASE_BUDGET_HOURS[phase]*3600:
        write(root/(phase+'-BUDGET_EXHAUSTED.json'),{'allocated_seconds':total,'limit_hours':PHASE_BUDGET_HOURS[phase],'scope':'Bounded phase incomplete; no endpoint/case selection or automatic expansion.'});raise BudgetExhausted(phase)

def documents(root,phase):return metadata(root)['books'][phase]

@torch.no_grad()
def cell(root,phase,policy,index):
    b=documents(root,phase)[index];folder=root/'results'/phase/policy/b['key']
    if (folder/'complete.json').exists():checked(root,phase,policy,index);return
    if policy not in ['natural','frozen'] and (root/'training'/policy/'DIVERGED.json').exists():return
    if phase=='test':assert (root/'development-review.json').exists()
    budget(root,phase);folder.mkdir(parents=True,exist_ok=False);m,_=setup(root);checkpoint=None;qualification=None
    if policy not in ['natural','frozen']:
        p=root/'training'/policy;summary=json.loads((p/'summary.json').read_text());qualification=json.loads((p/'oracle.json').read_text());assert qualification['cached_oracle_passed'];checkpoint=sha(p/'final.pt');assert checkpoint==summary['final_sha256'];m.load_state_dict(torch.load(p/'final.pt',map_location='cpu'),strict=False)
    decoder=NaturalCommon(m,1024) if policy=='natural' else PrefixKVDecoder(m,1024);n=b['predictions'];ids=torch.tensor(np.load(b['path']),device='cuda')
    write(folder/'identity.json',{'model':metadata(root)['model'],'policy':policy,'book':b,'phase':phase,'checkpoint_sha256':checkpoint,'qualification':qualification,'initializer':{'kind':'first4currentarticle' if policy=='natural' else 'original_parallel_training_prefix','sha256':None if policy=='natural' else sha(root/'initial.pt'),'token_ids':ids[:4].cpu().tolist() if policy=='natural' else None},'cache_saved':1024,'cache_transient':1025,'positions':'prefixRoPE0..3/cache-relative recent/query','decoder':'frozen PrefixKVDecoder / natural actual-first4 common backend','source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json'),'development_review_sha256':sha(root/'development-review.json') if phase=='test' else None,'cache_reset':True})
    losses=np.empty(n,dtype='<f8');start=time.monotonic()
    for i,t in enumerate(ids[:-1]):
        logits=decoder.step(t);assert torch.isfinite(logits).all();losses[i]=torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]).item();assert math.isfinite(losses[i])
        if (i+1)%512==0:budget(root,phase);write(folder/'progress.json',{'predictions':i+1,'budget':n,'elapsed_seconds':time.monotonic()-start});print('SCORED',phase,policy,b['key'],i+1,flush=True)
    np.save(folder/'losses.npy',losses);write(folder/'complete.json',{'predictions':n,'ce':float(losses.mean()),'post_ce':float(losses[1024:].mean()),'loss_sha256':sha(folder/'losses.npy'),'elapsed_seconds':time.monotonic()-start});budget(root,phase)

def checked(root,phase,policy,index):
    b=documents(root,phase)[index];p=root/'results'/phase/policy/b['key'];i=json.loads((p/'identity.json').read_text());c=json.loads((p/'complete.json').read_text());v=np.load(p/'losses.npy')
    assert len(v)==b['predictions'] and np.isfinite(v).all() and sha(p/'losses.npy')==c['loss_sha256'];assert abs(v.mean()-c['ce'])<1e-10 and abs(v[1024:].mean()-c['post_ce'])<1e-10
    assert i['book']==b and i['policy']==policy and i['source_sha256']==sha(root/'source-sha256.json') and i['prepared_sha256']==sha(root/'prepared.json')
    if phase=='test':assert i['development_review_sha256']==sha(root/'development-review.json')
    if policy not in ['natural','frozen']:assert i['checkpoint_sha256']==sha(root/'training'/policy/'final.pt') and i['qualification']==json.loads((root/'training'/policy/'oracle.json').read_text())
    return v

def worker(root,phase,index):
    import subprocess
    if (root/(phase+'-BUDGET_EXHAUSTED.json')).exists():return
    budget(root,phase)
    for policy in policies():
        if (root/(phase+'-BUDGET_EXHAUSTED.json')).exists():return
        subprocess.run([sys.executable,__file__,'cell','--root',str(root),'--phase',phase,'--index',str(index),'--policy',policy],check=True)

def review(root):
    assert not list((root/'results/test').glob('*/*/complete.json'))
    if (root/'development-review.json').exists():return
    outcomes={}
    for c in cases():
        p=root/'training'/c['label']
        if (p/'DIVERGED.json').exists():outcomes[c['label']]={'diverged':json.loads((p/'DIVERGED.json').read_text())};continue
        outcomes[c['label']]={'summary':json.loads((p/'summary.json').read_text()),'oracle':json.loads((p/'oracle.json').read_text())};assert outcomes[c['label']]['oracle']['cached_oracle_passed']
    for p in policies():
        if p in outcomes and 'diverged' in outcomes[p]:continue
        for index in range(len(documents(root,'dev'))):checked(root,'dev',p,index)
    write(root/'development-review.json',{'review_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'outcomes':outcomes,'policies':policies(),'selection':'NONE; all eight prespecified final endpoints retained. No hyperparameter or endpoint changes after dev.','source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json')})

def report(root):
    result={'regions':{},'outcomes':{},'contrasts':{},'controls':{},'scope':'Two paired seeds; fixed-hyperparameter 2x2 data domain/volume; schedule horizon differs with volume; no causal data-only attribution or token-independent replication.'};values={};missing=[]
    for c in cases():
        p=root/'training'/c['label'];result['outcomes'][c['label']]={n:json.loads((p/n).read_text()) for n in ['summary.json','oracle.json','DIVERGED.json','reproduction.json'] if (p/n).exists()}
    for p in policies():
        if 'DIVERGED.json' in result['outcomes'].get(p,{}):continue
        for index,b in enumerate(documents(root,'test')):
            try:values[p,b['key']]=checked(root,'test',p,index)
            except (FileNotFoundError,AssertionError) as e:missing.append({'policy':p,'book':b['key'],'error':repr(e)})
    if missing:write(root/'INCOMPLETE.json',{'missing':missing,'budgets':{p:(root/(p+'-BUDGET_EXHAUSTED.json')).exists() for p in ['dev','test']}});return
    regions={'all':(0,None),'pre':(0,1020),'post':(1024,None),'beyond10':(10240,None)}
    for domain in ['books','general','science']:
        docs=[b for b in documents(root,'test') if b['domain']==domain];result['regions'][domain]={p:{r:[float(values[p,b['key']][a:z].mean()) for b in docs] for r,(a,z) in regions.items() if r!='beyond10' or domain=='books'} for p in policies() if (p,docs[0]['key']) in values}
    rng=np.random.RandomState(9112026)
    def bootstrap(matrices):
        samples=[]
        for _ in range(20000):
            seeds=rng.randint(0,2,2);samples.append(float(np.mean([v[np.ix_(seeds,rng.randint(0,v.shape[1],v.shape[1]))].mean() for v in matrices])))
        mean=float(np.mean([v.mean() for v in matrices]));return {'delta_ce':mean,'ppl_percent':100*math.expm1(mean),'ci95_percent':(100*np.expm1(np.percentile(samples,[2.5,97.5]))).tolist(),'ci97_5_percent':(100*np.expm1(np.percentile(samples,[1.25,98.75]))).tolist(),'per_domain_seed_ce':[v.mean(1).tolist() for v in matrices],'per_domain_document_ce':[v.mean(0).tolist() for v in matrices]}
    for name,(left,ls,right,rs) in contrast_pairs().items():
        bydomain={}
        for d in ['books','general','science']:
            try:matrix=np.array([np.array(result['regions'][d][f'{left}-{ls}-{s}']['all'])-np.array(result['regions'][d][f'{right}-{rs}-{s}']['all']) for s in [1729,1730]])
            except KeyError:bydomain[d]={'non_estimable':'Missing/diverged paired seed'};continue
            bydomain[d]=bootstrap([matrix]);bydomain[d]['matrix']=matrix.tolist()
        result['contrasts'][name]=bydomain
        if all('matrix' in bydomain[d] for d in ['general','science']):result['contrasts'][name]['balanced_transfer']=bootstrap([np.array(bydomain[d]['matrix']) for d in ['general','science']])
    if all('matrix' in result['contrasts'][k].get(d,{}) for k in ['diversity_large','diversity_small'] for d in ['general','science']):result['interaction_balanced_transfer']=bootstrap([np.array(result['contrasts']['diversity_large'][d]['matrix'])-np.array(result['contrasts']['diversity_small'][d]['matrix']) for d in ['general','science']])
    for condition in ['books','mixture']:
        for steps in [1024,4096]:
            key=f'{condition}-{steps}';result['controls'][key]={}
            for domain,pp in result['regions'].items():
                result['controls'][key][domain]={}
                for region in pp['natural']:
                    for control in ['natural','frozen']:
                        try:matrix=np.array([np.array(pp[f'{condition}-{steps}-{s}'][region])-np.array(pp[control][region]) for s in [1729,1730]])
                        except KeyError:continue
                        result['controls'][key][domain][region+'_vs_'+control]=bootstrap([matrix])
    result['full_factorial_estimable']=all('summary.json' in x for x in result['outcomes'].values())
    write(root/'statistics.json',result);(root/'REPORT.md').write_text('# Joint KV data-volume x diversity experiment complete\n\nAll available prespecified endpoints checked. See statistics.json for every outcome and paired contrasts. Independent verification required before final interpretation.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['gate','train','qualify','worker','cell','review','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--phase',choices=['dev','test']);p.add_argument('--policy');a=p.parse_args();assert os.environ.get('SLURM_JOB_ID');verify_sources(a.root);torch.set_num_threads(4)
    try:
        if a.mode=='gate':gate(a.root)
        elif a.mode=='train':train(a.root,a.index)
        elif a.mode=='qualify':qualify(a.root,a.index)
        elif a.mode=='worker':worker(a.root,a.phase,a.index)
        elif a.mode=='cell':cell(a.root,a.phase,a.policy,a.index)
        elif a.mode=='review':review(a.root)
        else:report(a.root)
    except BudgetExhausted as e:print('PRESPECIFIED_BUDGET_EXHAUSTED',str(e),flush=True)
