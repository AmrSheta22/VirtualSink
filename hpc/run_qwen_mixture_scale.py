"""Frozen-backbone joint KV size/rate comparison with no warmup."""
import argparse,datetime,gc,json,math,os,subprocess,sys,time,uuid
from pathlib import Path
import numpy as np
import torch
import run_qwen_full_kv_transfer as old
from run_prefix_kv import sha,write
from run_kv_factorial import verify_sources
from kv_scale_recovery import reconcile_metrics
from qwen_mixture_scale_plan import cases,SEEDS,SIZES,RATES,STEPS,INPUT_TOKENS,factor,policies,choose


def metadata(root):
    m=json.loads((root/'prepared.json').read_text());assert m['source_sha256']==sha(root/'source-sha256.json') and m['design_sha256']==sha(root/'design.json');return m

def arm(root,size):return root/('size'+size)

def budget(root,phase,finish=False):
    import qwen_mixture_allocation as allocation
    allocation.check_adapter()
    if not allocation.budget_record(root,phase,finish):raise RuntimeError('GPU_HOUR_CAP_EXHAUSTED '+phase)

def gpu_proof(root,label):
    import qwen_mixture_allocation as allocation
    allocation.check_adapter();allocation.gpu_proof(root,label)


def gate(root,size):
    gpu_proof(root,'gate-'+size);r=arm(root,size);m=metadata(root);old.gate(r)
    model=old.setup(r,'joint');digest=old.backbone(model);groups={k:[v for n,v in model.named_parameters() if v.requires_grad and n.endswith('.virtual_'+k)] for k in ['keys','values']};params=[v for x in groups.values() for v in x]
    model.gradient_checkpointing_enable();optimizer=torch.optim.AdamW([{'params':groups[k],'lr':1e-3 if k=='keys' else 1e-2} for k in groups],weight_decay=0.,foreach=False)
    data=np.memmap(m['streams']['1729']['path'],dtype='<i8',mode='r');model.train();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    for step in range(3):
        before=old.memory(model);optimizer.zero_grad(set_to_none=True)
        for block in [1,2]:
            loss=old.loss(model,torch.tensor(data[block*2048:(block+1)*2048].copy(),device='cuda')[None]);assert torch.isfinite(loss);(loss/2).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));optimizer.step();after=old.memory(model)
        assert all(any(not torch.equal(v,before[n]) for n,v in after.items() if n.endswith('.virtual_'+k)) for k in groups)
        print('FULL_LENGTH_GATE',size,step+1,float(loss),norm,time.monotonic()-started,flush=True)
    assert old.backbone(model)==digest
    write(r/'qwen/full-length-gate.json',{'passed':True,'steps':3,'input_length':2048,'accumulation':2,'no_warmup_first_update_at_peak':True,'discarded_probe_rates':{'keys':1e-3,'values':1e-2},'seconds_per_update':(time.monotonic()-started)/3,'trainable_parameters':sum(v.numel() for v in params),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'backbone_unchanged':True,'source_sha256':sha(root/'source-sha256.json')})


def qualify(root,index):
    case=cases()[index];r=arm(root,case['size']);p=r/'qwen/training'/case['label'];summary=json.loads((p/'qualification-input.json').read_text());assert sha(p/'final.pt')==summary['final_sha256']
    folder=p/'qualification-attempts';folder.mkdir(exist_ok=True);path=folder/(uuid.uuid4().hex+'.json')
    try:result=old.oracle(r,p/'final.pt')
    except Exception as error:write(path,{'status':'failed','error':repr(error)});raise
    assert result['independent_cached_oracle_passed'];write(path,{'status':'passed','oracle':result});write(p/'oracle.json',result);write(p/'summary.json',summary)


def train(root,index):
    case=cases()[index];gpu_proof(root,case['label']);r=arm(root,case['size']);p=r/'qwen/training'/case['label'];p.mkdir(parents=True,exist_ok=True);m=metadata(root)
    assert json.loads((r/'qwen/full-length-gate.json').read_text())['passed']
    if (p/'summary.json').exists():assert sha(p/'final.pt')==json.loads((p/'summary.json').read_text())['final_sha256'];return
    if (p/'DIVERGED.json').exists():return
    if (p/'qualification-input.json').exists():qualify(root,index);return
    torch.manual_seed(case['seed']);model=old.setup(r,'joint');digest=old.backbone(model);groups={k:[v for n,v in model.named_parameters() if v.requires_grad and n.endswith('.virtual_'+k)] for k in ['keys','values']};params=[v for vv in groups.values() for v in vv]
    optimizer=torch.optim.AdamW([{'params':groups[k],'name':k,'lr':case['key_rate'] if k=='keys' else case['value_rate']} for k in groups],weight_decay=0.,foreach=False);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    assert [g['lr'] for g in optimizer.param_groups]==[case['key_rate'],case['value_rate']]
    order=np.random.RandomState(case['seed']).permutation(np.arange(1,8193));np.save(p/'block-order.npy',order)
    ident={'case':case,'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json'),'initial_sha256':sha(r/'qwen/initial.pt'),'order_sha256':sha(p/'block-order.npy'),'stream_sha256':sha(m['streams'][str(case['seed'])]['path']),'no_warmup':True}
    if (p/'identity.json').exists():assert json.loads((p/'identity.json').read_text())==ident
    else:write(p/'identity.json',ident)
    first=0;elapsed=0.
    if (p/'resume.pt').exists():
        ck=torch.load(p/'resume.pt',map_location='cpu');assert ck['identity']==ident;model.load_state_dict(ck['memory'],strict=False);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);first=ck['step'];elapsed=ck['elapsed'];torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);del ck
    else:write(p/'initial.json',{'monitoring_training_anchor_ce':old.monitoring(model,r),'backbone_sha256':digest,'training_parameters':sum(v.numel() for v in params)})
    reconcile_metrics(p/'metrics.jsonl',first);data=np.memmap(m['streams'][str(case['seed'])]['path'],dtype='<i8',mode='r');model.gradient_checkpointing_enable();torch.cuda.reset_peak_memory_stats();started=time.monotonic();loss=ids=None
    try:
        for step in range(first,STEPS):
            if step%16==0:budget(root,'train')
            model.train();optimizer.zero_grad(set_to_none=True);total=0.;used={g['name']:g['lr'] for g in optimizer.param_groups};before=old.memory(model)
            for micro in range(2):
                b=int(order[2*step+micro]);ids=torch.tensor(data[b*2048:(b+1)*2048].copy(),device='cuda')[None];loss=old.loss(model,ids)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite language loss')
                (loss/2).backward();total+=loss.item()/2
            pre={k:old.norm(v,True) for k,v in groups.items()}
            if not all(math.isfinite(x) for x in pre.values()):raise FloatingPointError('Nonfinite gradient')
            try:norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            except RuntimeError as error:
                if 'non-finite' in str(error):raise FloatingPointError(str(error)) from error
                raise
            post={k:old.norm(v,True) for k,v in groups.items()};optimizer.step();scheduler.step();after=old.memory(model)
            update={k:math.sqrt(sum((v.double()-before[n].double()).square().sum().item() for n,v in after.items() if n.endswith('.virtual_'+k))) for k in groups}
            row={'step':step+1,'lm_ce':total,'used_lr':used,'next_lr':{g['name']:g['lr'] for g in optimizer.param_groups},'gradient_global_preclip':norm,'gradient_group_preclip':pre,'gradient_group_postclip':post,'clipped':norm>1.,'optimizer_update_l2':update,'elapsed_seconds':elapsed+time.monotonic()-started}
            if (step+1)%64==0:row['monitoring_training_anchor_ce']=old.monitoring(model,r)
            with (p/'metrics.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(row),flush=True)
            if (step+1)%64==0:
                ck={'identity':ident,'step':step+1,'elapsed':elapsed+time.monotonic()-started,'memory':after,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()};torch.save(ck,p/'resume.tmp');(p/'resume.tmp').replace(p/'resume.pt');del ck
        assert old.backbone(model)==digest;final=old.memory(model);assert all(torch.isfinite(v).all() for v in final.values());torch.save(final,p/'final.tmp');(p/'final.tmp').replace(p/'final.pt')
        write(p/'qualification-input.json',{'identity':ident,'steps':STEPS,'input_tokens':INPUT_TOKENS,'training_parameters':sum(v.numel() for v in params),'backbone_unchanged':True,'training_seconds':elapsed+time.monotonic()-started,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'final_sha256':sha(p/'final.pt')})
    except FloatingPointError as error:write(p/'DIVERGED.json',{'case':case,'error':repr(error),'last_completed_step':step,'scientific_outcome':'No reduced rate, reseed or selective retry.'});return
    finally:del model,optimizer,groups,params,loss,ids;gc.collect();torch.cuda.empty_cache()
    qualify(root,index)


def checked(root,size,phase,policy,index):
    b=metadata(root)['books'][phase][index];p=arm(root,size)/'qwen/results'/phase/policy/b['key'];i=json.loads((p/'identity.json').read_text());c=json.loads((p/'complete.json').read_text());v=np.load(p/'losses.npy')
    assert i['book']==b and i['policy']==policy and i['size']==size and i['source_sha256']==sha(root/'source-sha256.json') and i['prepared_sha256']==sha(root/'prepared.json')
    assert v.shape==(b['predictions'],) and np.isfinite(v).all() and sha(p/'losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-10
    if phase=='test':assert i['selection_sha256']==sha(root/'selection.json')
    if policy not in ['natural','frozen']:assert i['checkpoint_sha256']==sha(arm(root,size)/'qwen/training'/policy/'final.pt')
    return v


@torch.no_grad()
def cell(root,size,phase,policy,index):
    b=metadata(root)['books'][phase][index];r=arm(root,size);p=r/'qwen/results'/phase/policy/b['key'];budget(root,phase)
    if (p/'complete.json').exists():checked(root,size,phase,policy,index);return
    if p.exists():p.rename(p.with_name(p.name+'.incomplete-'+uuid.uuid4().hex))
    p.mkdir(parents=True);checkpoint_sha=None
    if policy=='natural':model=old.base(r);decoder=old.Natural(model)
    else:
        model=old.setup(r,'frozen')
        if policy!='frozen':
            folder=r/'qwen/training'/policy;summary=json.loads((folder/'summary.json').read_text());assert json.loads((folder/'oracle.json').read_text())['independent_cached_oracle_passed'];checkpoint_sha=sha(folder/'final.pt');assert checkpoint_sha==summary['final_sha256'];model.load_state_dict(torch.load(folder/'final.pt',map_location='cpu'),strict=False)
        decoder=old.Decoder(model)
    write(p/'identity.json',{'book':b,'size':size,'phase':phase,'policy':policy,'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json'),'checkpoint_sha256':checkpoint_sha,'selection_sha256':sha(root/'selection.json') if phase=='test' else None,'cache_saved':1024,'cache_transient':1025,'prefix_slots':4,'positions':'RoPE0..3 protected / rebased recent','cache_reset':True})
    ids=torch.tensor(np.load(b['tokens']['qwen']['path']),device='cuda');losses=np.empty(b['predictions'],dtype='<f8');start=time.monotonic()
    for j in range(b['predictions']):
        logits=decoder.step(ids[j]);assert torch.isfinite(logits).all();losses[j]=torch.nn.functional.cross_entropy(logits[None],ids[j+1:j+2]).item();assert math.isfinite(losses[j])
        if (j+1)%512==0:budget(root,phase);write(p/'progress.json',{'predictions':j+1,'elapsed_seconds':time.monotonic()-start});print('SCORED',size,phase,policy,b['key'],j+1,flush=True)
    np.save(p/'losses.npy',losses);write(p/'complete.json',{'ce':float(losses.mean()),'loss_sha256':sha(p/'losses.npy'),'seconds':time.monotonic()-start})


def review(root):
    for case in cases():
        p=arm(root,case['size'])/'qwen/training'/case['label']
        if (p/'DIVERGED.json').exists():continue
        s=json.loads((p/'summary.json').read_text());assert s['steps']==4096 and s['final_sha256']==sha(p/'final.pt');assert json.loads((p/'oracle.json').read_text())['independent_cached_oracle_passed']
    write(root/'training-reviewed.json',{'all_eight_outcomes_accounted':True})


def select(root):
    assert not list(root.glob('size*/qwen/results/test/*/*/complete.json'));m=metadata(root);scores={};chosen={}
    for size in SIZES:
        scores[size]={}
        for tag,_,_ in RATES:
            labels=[f'qwen{size}-{tag}-{s}' for s in SEEDS]
            if any((arm(root,size)/'qwen/training'/label/'DIVERGED.json').exists() for label in labels):continue
            scores[size][tag]=float(np.mean([np.mean([np.mean([checked(root,size,'dev',label,j)[1024:].mean() for j,b in enumerate(m['books']['dev']) if b['domain']==domain]) for domain in ['books','general','science']]) for label in labels]))
        assert scores[size],'No eligible two-seed rate for '+size;chosen[size]=choose(scores[size])
    write(root/'selection.json',{'chosen':chosen,'scores':scores,'objective':'Equal-domain mean document post-eviction CE, both seeds; ties1e-6 preferx3; only development used. Both eligible rates are also retained for fixed confirmation contrasts.','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json')})


def worker(root,phase,slot):
    pair=int(os.environ['SLURM_ARRAY_TASK_ID']);size=SIZES[pair];gpu_proof(root,f'{phase}-{size}-{slot}');m=metadata(root)
    for j in range(slot,len(m['books'][phase]),2):
        for policy in policies(size):
            if phase=='dev' and policy in ['natural','frozen']:continue
            if policy not in ['natural','frozen'] and (arm(root,size)/'qwen/training'/policy/'DIVERGED.json').exists():continue
            subprocess.run([sys.executable,__file__,'cell','--root',str(root),'--size',size,'--phase',phase,'--policy',policy,'--index',str(j)],check=True)


def report(root):
    m=metadata(root);sel=json.loads((root/'selection.json').read_text());rng=np.random.RandomState(24112026);allresults={}
    for size in SIZES:
        domain_results={};ps=[p for p in policies(size) if p in ['natural','frozen'] or not (arm(root,size)/'qwen/training'/p/'DIVERGED.json').exists()]
        for domain in ['books','general','science']:
            docs=[j for j,b in enumerate(m['books']['test']) if b['domain']==domain]
            domain_results[domain]={p:{region:[float(checked(root,size,'test',p,j)[a:z].mean()) for j in docs] for region,(a,z) in {'all':(0,None),'startup':(0,1020),'post':(1024,None)}.items()} for p in ps}
        def bootstrap(matrices):
            samples=[]
            for _ in range(20000):
                seed=rng.randint(0,2,2);samples.append(np.mean([x[np.ix_(seed,rng.randint(0,x.shape[1],x.shape[1]))].mean() for x in matrices]))
            mean=float(np.mean([x.mean() for x in matrices]));return {'ce_delta':mean,'ppl_percent':100*math.expm1(mean),'ci95_percent':(100*np.expm1(np.percentile(samples,[2.5,97.5]))).tolist(),'ci97_5_percent':(100*np.expm1(np.percentile(samples,[1.25,98.75]))).tolist(),'per_seed_ce':np.mean([x.mean(1) for x in matrices],axis=0).tolist(),'seed_document_matrices':[x.tolist() for x in matrices]}
        contrasts={}
        for region in ['all','post']:
            pairs=[('selected_vs_'+ref,sel['chosen'][size],ref) for ref in ['natural','frozen']]
            if all(t in sel['scores'][size] for t,_,_ in RATES):pairs.append(('x10_vs_x3','x10','x3'))
            for name,left,right in pairs:
                matrices={d:np.array([np.asarray(v[f'qwen{size}-{left}-{seed}'][region])-np.asarray(v[right if right in ['natural','frozen'] else f'qwen{size}-{right}-{seed}'][region]) for seed in SEEDS]) for d,v in domain_results.items()}
                contrasts[name+'_'+region]={d:bootstrap([x]) for d,x in matrices.items()};contrasts[name+'_'+region]['balanced']=bootstrap(list(matrices.values()))
        summaries={}
        for c in cases():
            if c['size']!=size:continue
            p=arm(root,size)/'qwen/training'/c['label'];summaries[c['label']]=json.loads((p/('DIVERGED.json' if (p/'DIVERGED.json').exists() else 'summary.json')).read_text())
        allresults[size]={'regions':domain_results,'contrasts':contrasts,'training':summaries}
    write(root/'statistics.json',{'models':allresults,'selection':sel,'scope':'Within-model matched comparisons only; two seeds, fixed prior reference documents, both rates retained; no claim that the new no-warmup mixture improves on historical books-only/warmup recipe without a matched arm.'})
    print('FINAL_STATISTICS_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','gate','train','qualify','review','cell','worker','select','report','budget-start','budget-finish']);p.add_argument('--root',type=Path,required=True);p.add_argument('--size',choices=SIZES);p.add_argument('--index',type=int);p.add_argument('--phase',choices=['train','dev','test']);p.add_argument('--slot',type=int);p.add_argument('--policy');a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID');verify_sources(a.root);torch.set_num_threads(4)
    if a.mode=='prepare':
        from prepare_qwen_mixture_scale import prepare
        prepare(a.root)
    elif a.mode=='gate':gate(a.root,a.size)
    elif a.mode=='train':train(a.root,a.index)
    elif a.mode=='qualify':qualify(a.root,a.index)
    elif a.mode=='review':review(a.root)
    elif a.mode=='select':select(a.root)
    elif a.mode=='report':report(a.root)
    elif a.mode=='cell':cell(a.root,a.size,a.phase,a.policy,a.index)
    elif a.mode=='worker':worker(a.root,a.phase,a.slot)
    else:budget(a.root,a.phase,a.mode=='budget-finish')

if __name__=='__main__':main()
