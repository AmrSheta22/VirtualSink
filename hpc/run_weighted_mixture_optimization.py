"""Direct versus residual-generator optimization with sealed LR selection."""
import argparse,datetime,gc,hashlib,json,math,os,subprocess,sys,time,uuid
from pathlib import Path
import numpy as np
import torch
import run_kv_slots as slots
from run_prefix_kv import sha,write,language_loss,validation
from kv_scale_recovery import reconcile_metrics
from kv_storage_guard import require_space
from weighted_mixture_plan import cases,SEEDS,METHODS,RATES,STEPS,schedule,choose,final_policies
from residual_kv_generator import ResidualKVGenerator,materialize
from reference_math_prefix import ReferenceMathPrefixDecoder


def meta(root):
    m=json.loads((root/'prepared.json').read_text());assert sha(root/'initial.pt')==m['initializer_sha256']
    assert sha(root/'source-sha256.json')==m['source_sha256'] and sha(root/'design.json')==m['design_sha256']
    return m


def backbone_hash(model):
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        if not n.startswith('prefix_generator.') and not n.endswith(('.virtual_keys','.virtual_values')):
            h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def setup(root,method='direct',seed=1729):
    model,_=slots.setup(root,'joint' if method in ['direct','mlp'] else 'frozen')
    generator=None
    if method=='mlp':
        generator=ResidualKVGenerator(torch.load(root/'initial.pt',map_location='cpu'),seed).cuda()
        model.add_module('prefix_generator',generator);generator.bind(model)
        groups={'keys':list(generator.keys.parameters()),'values':list(generator.values.parameters())}
    else:groups={k:[p for n,p in model.named_parameters() if p.requires_grad and n.endswith('.virtual_'+k)] for k in ['keys','values']}
    return model,generator,groups


def effective(model,generator):
    with torch.no_grad():
        if generator is not None:generator.bind(model)
        return materialize(model)


def monitored_validation(model,generator,val):
    if generator is not None:
        with torch.no_grad():generator.bind(model)
    return validation(model,val)


def oracle(root,checkpoint=None):
    slots.PrefixKVDecoder=ReferenceMathPrefixDecoder
    return slots.oracle(root,checkpoint)


def qualify(root,index):
    case=cases()[index];p=root/'training'/case['label'];s=json.loads((p/'qualification-input.json').read_text())
    assert s['case']==case and sha(p/'final.pt')==s['final_sha256']
    attempts=p/'qualification-attempts';attempts.mkdir(exist_ok=True);out=attempts/(uuid.uuid4().hex+'.json')
    try:q=oracle(root,p/'final.pt')
    except Exception as e:
        write(out,{'status':'failed','error':repr(e),'checkpoint_sha256':s['final_sha256']});raise
    assert q['cached_oracle_passed'];write(out,{'status':'passed','oracle':q,'checkpoint_sha256':s['final_sha256']})
    write(p/'oracle.json',q);write(p/'summary.json',s)


def train(root,index):
    import weighted_mixture_packed as packed
    packed.check_adapter();packed.gpu_proof(root,'train-'+str(index))
    m=meta(root);case=cases()[index];p=root/'training'/case['label'];p.mkdir(parents=True,exist_ok=True)
    assert (root/'validation.json').exists()
    if (p/'summary.json').exists():assert sha(p/'final.pt')==json.loads((p/'summary.json').read_text())['final_sha256'];return
    if (p/'DIVERGED.json').exists():return
    if (p/'qualification-input.json').exists():qualify(root,index);return
    torch.manual_seed(case['seed']);model,generator,components=setup(root,case['method'],case['seed']);backbone=backbone_hash(model)
    params=[v for pp in components.values() for v in pp]
    optimizer=torch.optim.AdamW([{'params':components[k],'name':k,'lr':case['key_rate'] if k=='keys' else case['value_rate']} for k in ['keys','values']],weight_decay=0.,foreach=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    order=np.random.RandomState(case['seed']).permutation(np.arange(1,8193));np.save(p/'block-order.npy',order)
    identity={'case':case,'initial_sha256':sha(root/'initial.pt'),'prepared_sha256':sha(root/'prepared.json'),'source_sha256':sha(root/'source-sha256.json'),'order_sha256':sha(p/'block-order.npy')}
    if (p/'identity.json').exists():assert json.loads((p/'identity.json').read_text())==identity
    else:write(p/'identity.json',identity)
    data=np.memmap(m['streams'][str(case['seed'])]['train_path'],dtype='<i8',mode='r');val=np.memmap(slots.base.ASSETS/'data/pythia410-validation.bin',dtype='<i8',mode='r')
    first=0;elapsed=0.
    if (p/'resume.pt').exists():
        ck=torch.load(p/'resume.pt',map_location='cpu');assert ck['identity']==identity
        if generator is None:model.load_state_dict(ck['effective_kv'],strict=False)
        else:generator.load_state_dict(ck['generator'])
        optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);first=ck['step'];elapsed=ck['elapsed_seconds'];torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);del ck
    else:write(p/'initial.json',{'validation_tail_ce':monitored_validation(model,generator,val),'backbone_sha256':backbone,'trainable_parameters':sum(v.numel() for v in params),'inference_kv_parameters':49152})
    for name in ['metrics.jsonl','updates.jsonl']:reconcile_metrics(p/name,first)
    loss=ids=None
    model.gradient_checkpointing_enable();model.enable_input_require_grads();start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(first,STEPS):
            if step%16==0:budget(root,'train')
            require_space(root);model.train();optimizer.zero_grad(set_to_none=True);loss_total=0.;rates={g['name']:g['lr'] for g in optimizer.param_groups}
            before=effective(model,generator)
            for micro in range(2):
                if generator is not None:generator.bind(model)
                block=int(order[2*step+micro]);ids=torch.tensor(data[block*2048:(block+1)*2048].copy(),device='cuda')[None]
                loss=language_loss(model,ids)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite language loss')
                (loss/2).backward();loss_total+=loss.item()/2
            norms={k:math.sqrt(sum(v.grad.detach().double().square().sum().item() for v in pp)) for k,pp in components.items()}
            if not all(math.isfinite(x) for x in norms.values()):raise FloatingPointError('Nonfinite gradient')
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            post={k:math.sqrt(sum(v.grad.detach().double().square().sum().item() for v in pp)) for k,pp in components.items()}
            optimizer.step();scheduler.step();after=effective(model,generator)
            update={k:math.sqrt(sum((v.double()-before[n].double()).square().sum().item() for n,v in after.items() if n.endswith('.virtual_'+k))) for k in ['keys','values']}
            row={'step':step+1,'lm_ce':loss_total,'elapsed_seconds':elapsed+time.monotonic()-start,'used_lr':rates,'next_lr':{g['name']:g['lr'] for g in optimizer.param_groups},'gradient_global_preclip':norm,'gradient_group_preclip':norms,'gradient_group_postclip':post,'gradient_group_rms':{k:norms[k]/math.sqrt(sum(v.numel() for v in pp)) for k,pp in components.items()},'clipped':norm>1}
            if (step+1)%64==0:row['validation_tail_ce']=monitored_validation(model,generator,val)
            for name,value in [('metrics.jsonl',row),('updates.jsonl',{'step':step+1,'effective_kv_update_l2':update})]:
                with (p/name).open('a') as f:f.write(json.dumps(value,allow_nan=False)+'\n')
            print(json.dumps(row),flush=True)
            if (step+1)%64==0:
                ck={'identity':identity,'step':step+1,'elapsed_seconds':elapsed+time.monotonic()-start,'effective_kv':after,'generator':None if generator is None else generator.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()}
                torch.save(ck,p/'resume.tmp');(p/'resume.tmp').replace(p/'resume.pt');del ck
        final=effective(model,generator);assert backbone_hash(model)==backbone
        assert sum(v.numel() for v in final.values())==49152 and all(torch.isfinite(v).all() for v in final.values())
        torch.save(final,p/'final.pt')
        summary={'case':case,'identity':identity,'steps':STEPS,'input_tokens':16777216,'backbone_unchanged':True,'training_seconds':elapsed+time.monotonic()-start,'trainable_parameters':sum(v.numel() for v in params),'inference_parameters':49152,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'final_sha256':sha(p/'final.pt'),'generator_discarded_for_inference':True}
        write(p/'qualification-input.json',summary)
    except FloatingPointError as e:write(p/'DIVERGED.json',{'case':case,'error':repr(e),'scientific_outcome':'No reseed/rate rescue'});return
    finally:
        del model,generator,optimizer,params,components,loss,ids;gc.collect();torch.cuda.empty_cache()
    qualify(root,index)


def gate(root):
    m=meta(root);results={}
    for method in METHODS:
        model,generator,groups=setup(root,method,1729);backbone=backbone_hash(model);initial=effective(model,generator)
        if method=='mlp':
            direct,_,_=setup(root,'direct',1729);assert all(torch.equal(v,materialize(direct)[n]) for n,v in initial.items());del direct;gc.collect();torch.cuda.empty_cache()
        params=[v for pp in groups.values() for v in pp];model.gradient_checkpointing_enable();model.enable_input_require_grads();model.train()
        optimizer=torch.optim.AdamW([{'params':groups[k],'lr':1e-4 if k=='keys' else 1e-3} for k in groups],weight_decay=0.,foreach=False)
        data=np.memmap(m['streams']['1729']['train_path'],dtype='<i8',mode='r');started=time.monotonic();torch.cuda.reset_peak_memory_stats()
        for update in range(2):
            optimizer.zero_grad(set_to_none=True)
            for block in [1,2]:
                if generator is not None:generator.bind(model)
                loss=language_loss(model,torch.tensor(data[block*2048:(block+1)*2048].copy(),device='cuda')[None]);assert torch.isfinite(loss);(loss/2).backward()
            assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params)
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
        exported=effective(model,generator);assert backbone_hash(model)==backbone
        assert all(any(not torch.equal(v,initial[n]) for n,v in exported.items() if n.endswith('.virtual_'+k)) for k in ['keys','values'])
        fresh,_,_=setup(root,'frozen');fresh.load_state_dict(exported,strict=False)
        ids=torch.tensor(data[2048:2112].copy(),device='cuda')[None];model.eval()
        with torch.no_grad():
            assert all(torch.equal(v,materialize(fresh)[n]) for n,v in exported.items())
            assert backbone_hash(fresh)==backbone
            live=model(ids,use_cache=False).logits;unwarmed=fresh(ids,use_cache=False).logits
            unwarmed_error=float((live-unwarmed).abs().max());cache_error=0.
            # The full training block reaches RoPE position2048, forcing CUDA
            # regeneration of the inherited2048-entry CPU-built rotary cache.
            # Independently warm the reloaded model to the same position before
            # assessing materialization; do not change training/serving caches.
            for a,b in zip(model.gpt_neox.layers,fresh.gpt_neox.layers):
                ca=a.attention.prefix_rope_cache;cb=b.attention.prefix_rope_cache
                cache_error=max(cache_error,max(float((x[:,:,:64]-y[:,:,:64]).abs().max()) for x,y in zip(ca,cb)))
                cos,sin=b.attention.rotary_emb(b.attention.virtual_keys[None],seq_len=ca[0].shape[2])
                b.attention.prefix_rope_cache=(cos.to(ids.device),sin.to(ids.device))
                assert all(torch.equal(x,y) for x,y in zip(ca,b.attention.prefix_rope_cache))
            restored=fresh(ids,use_cache=False).logits
            torch.testing.assert_close(live,restored,atol=.003,rtol=.0001)
            aligned_error=float((live-restored).abs().max())
        print('EXPORT_CACHE_DIAGNOSTIC',method,json.dumps({'unwarmed_max_logit_error':unwarmed_error,'rotary_cache_max_error_first64':cache_error,'aligned_max_logit_error':aligned_error}),flush=True)
        results[method]={'two_discarded_full_length_updates':True,'backbone_unchanged':True,'export_equivalent':True,'unwarmed_max_logit_error':unwarmed_error,'rotary_cache_max_error_first64':cache_error,'aligned_max_logit_error':aligned_error,'trainable_parameters':sum(v.numel() for v in params),'seconds':time.monotonic()-started,'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        del model,generator,optimizer,params,groups,fresh;gc.collect();torch.cuda.empty_cache()
    q=oracle(root);write(root/'validation.json',{**q,'probes':results,'source_sha256':sha(root/'source-sha256.json')})


def checked(root,phase,policy,index):
    book=meta(root)['books'][phase][index];p=root/'results'/phase/policy/book['key'];i=json.loads((p/'identity.json').read_text());c=json.loads((p/'complete.json').read_text());v=np.load(p/'losses.npy')
    assert i['policy']==policy and i['book']==book and i['prepared_sha256']==sha(root/'prepared.json') and i['source_sha256']==sha(root/'source-sha256.json')
    assert v.shape==(book['predictions'],) and np.isfinite(v).all() and sha(p/'losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-10
    if phase=='test':assert i['selection_sha256']==sha(root/'selection.json')
    if policy not in ['natural','frozen']:assert i['checkpoint_sha256']==sha(root/'training'/policy/'final.pt')
    return v


def budget(root,phase,finish=False):
    import weighted_mixture_packed as packed
    if not packed.budget_record(root,phase,finish=finish):raise RuntimeError('PHASE_BUDGET_EXHAUSTED')


@torch.no_grad()
def cell(root,phase,policy,index):
    m=meta(root);book=m['books'][phase][index];p=root/'results'/phase/policy/book['key']
    if (p/'complete.json').exists():checked(root,phase,policy,index);return
    budget(root,phase)
    if phase=='test':assert policy in json.loads((root/'selection.json').read_text())['policies']
    checkpoint=None;qualification=None
    if policy=='natural':model=slots.base.load();decoder=slots.NeoXDecoder(model,1024,4,True)
    else:
        model,_,_=setup(root,'frozen')
        if policy!='frozen':
            q=root/'training'/policy;summary=json.loads((q/'summary.json').read_text());qualification=json.loads((q/'oracle.json').read_text());assert qualification['cached_oracle_passed']
            checkpoint=sha(q/'final.pt');assert checkpoint==summary['final_sha256'];model.load_state_dict(torch.load(q/'final.pt',map_location='cpu'),strict=False)
        decoder=ReferenceMathPrefixDecoder(model)
    if p.exists():
        p.rename(p.with_name(p.name+'.incomplete-'+uuid.uuid4().hex))
    p.mkdir(parents=True,exist_ok=False);write(p/'identity.json',{'policy':policy,'book':book,'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json'),'checkpoint_sha256':checkpoint,'qualification':qualification,'selection_sha256':sha(root/'selection.json') if phase=='test' else None,'evaluation_backend':'official combined _attn; materialized KV only','cache_saved':1024,'transient':1025,'cache_reset':True,'virtual_slots':4 if policy=='natural' else 1})
    ids=torch.tensor(np.load(book['path']),device='cuda');losses=np.empty(book['predictions'],dtype='<f8');started=time.monotonic()
    for j,t in enumerate(ids[:-1]):
        logits=decoder.step(t);assert torch.isfinite(logits).all();losses[j]=torch.nn.functional.cross_entropy(logits[None],ids[j+1:j+2]).item();assert math.isfinite(losses[j])
        if (j+1)%512==0:budget(root,phase);write(p/'progress.json',{'predictions':j+1,'seconds':time.monotonic()-started});print('SCORED',phase,policy,book['key'],j+1,flush=True)
    np.save(p/'losses.npy',losses);write(p/'complete.json',{'ce':float(losses.mean()),'loss_sha256':sha(p/'losses.npy'),'seconds':time.monotonic()-started})


def select(root):
    assert not list((root/'results/test').glob('*/*/complete.json'));scores={};chosen={};outcomes={}
    for method in METHODS:
        scores[method]={}
        for tag,_,_ in RATES:
            eligible=True;means=[]
            for seed in SEEDS:
                policy=f'{method}-{tag}-{seed}';p=root/'training'/policy
                if (p/'DIVERGED.json').exists():outcomes[policy]={'diverged':json.loads((p/'DIVERGED.json').read_text())};eligible=False;continue
                s=json.loads((p/'summary.json').read_text());q=json.loads((p/'oracle.json').read_text());assert q['cached_oracle_passed'];outcomes[policy]={'summary':s,'qualification':q}
                means.append(np.mean([np.mean([checked(root,'dev',policy,j).mean() for j,b in enumerate(meta(root)['books']['dev']) if b['domain']==domain]) for domain in ['books','general','science']]))
            if eligible:scores[method][tag]=float(np.mean(means))
        assert 'base' in scores[method],'Default reference cannot be silently omitted'
        chosen[method]=choose(scores[method])
    write(root/'selection.json',{'chosen':chosen,'scores':scores,'outcomes':outcomes,'policies':final_policies(chosen),'objective':'equal-weight three-domain whole-document all-region CE averaged over both paired seeds; ties1e-6 prefer base then declared order','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json')})


def report(root):
    m=meta(root);selection=json.loads((root/'selection.json').read_text());scores={};policies=selection['policies']
    for domain in ['books','general','science']:
        docs=[(j,b) for j,b in enumerate(m['books']['test']) if b['domain']==domain]
        scores[domain]={p:{region:[float(checked(root,'test',p,j)[a:z].mean()) for j,b in docs] for region,(a,z) in {'all':(0,None),'startup':(0,1020),'transition':(1020,1024),'post':(1024,None)}.items()} for p in policies}
    rng=np.random.RandomState(19112026)
    def boot(matrices):
        out=[]
        for _ in range(20000):
            ss=rng.randint(0,2,2);out.append(np.mean([x[np.ix_(ss,rng.randint(0,x.shape[1],x.shape[1]))].mean() for x in matrices]))
        mean=float(np.mean([x.mean() for x in matrices]));return {'delta_ce':mean,'ppl_percent':100*math.expm1(mean),'ci95_percent':(100*np.expm1(np.percentile(out,[2.5,97.5]))).tolist(),'ci97_5_percent':(100*np.expm1(np.percentile(out,[1.25,98.75]))).tolist(),'seed_document_matrices':[x.tolist() for x in matrices]}
    contrasts={}
    pairs=[('selected_mlp_vs_direct',('mlp',selection['chosen']['mlp']),('direct',selection['chosen']['direct']))]
    pairs += [(f'{method}_tuning',(method,selection['chosen'][method]),(method,'base')) for method in METHODS]
    pairs += [(f'{method}_vs_{control}',(method,selection['chosen'][method]),control) for method in METHODS for control in ['natural','frozen']]
    for name,left,right in pairs:
        matrices={}
        for domain in scores:
            v=scores[domain]
            matrices[domain]=np.array([np.asarray(v[f'{left[0]}-{left[1]}-{seed}']['all'])-np.asarray(v[right if isinstance(right,str) else f'{right[0]}-{right[1]}-{seed}']['all']) for seed in SEEDS])
        contrasts[name]={d:boot([x]) for d,x in matrices.items()};contrasts[name]['balanced_all']=boot(list(matrices.values()));contrasts[name]['balanced_transfer']=boot([matrices['general'],matrices['science']])
    write(root/'statistics.json',{'regions':scores,'contrasts':contrasts,'selection':selection,'scope':'Two paired seeds, fresh18document confirmation, per-method small LR selection; MLP extra training parameters, same one-slot materialized inference; no global optimum claim'})
    print('FINAL_STATISTICS_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','gate','train','qualify','worker','cell','select','report','budget-start','budget-finish']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--phase',choices=['dev','test','train']);p.add_argument('--slot',type=int);p.add_argument('--policy');a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID');slots.factorial.verify_sources(a.root);torch.set_num_threads(4)
    if a.mode=='prepare':
        from prepare_weighted_mixture import prepare
        prepare(a.root)
    elif a.mode=='gate':gate(a.root)
    elif a.mode=='train':train(a.root,a.index)
    elif a.mode=='qualify':qualify(a.root,a.index)
    elif a.mode=='select':select(a.root)
    elif a.mode=='report':report(a.root)
    elif a.mode in ['budget-start','budget-finish']:budget(a.root,a.phase,a.mode=='budget-finish')
    elif a.mode=='cell':cell(a.root,a.phase,a.policy,a.index)
    else:
        import weighted_mixture_packed as packed
        packed.check_adapter()
        index=2*int(os.environ['SLURM_ARRAY_TASK_ID'])+a.slot;packed.gpu_proof(a.root,f'{a.phase}-{index}')
        pp=[c['label'] for c in cases()] if a.phase=='dev' else json.loads((a.root/'selection.json').read_text())['policies']
        for policy in pp:
            if a.phase=='dev' and (a.root/'training'/policy/'DIVERGED.json').exists():continue
            subprocess.run([sys.executable,__file__,'cell','--root',str(a.root),'--phase',a.phase,'--policy',policy,'--index',str(index)],check=True)


if __name__=='__main__':main()
