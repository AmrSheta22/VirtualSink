"""Qwen2.5-0.5B Base: full-valued GQA prefix-only training and sealed confirmation."""
import argparse,datetime,gc,json,math,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from run_prefix_kv import sha,write
from run_kv_factorial import verify_sources
from kv_scale_recovery import reconcile_metrics,finite_errors
from virtualsink.uptraining.native import load_native
from virtualsink.uptraining.alternating_windows import configure
from virtualsink.uptraining.frozen_window_sinks import capture_prefix
from virtualsink.uptraining.qwen_full_kv import install,Decoder,DeltaReference
SEEDS=[1729,1730,1731];RATES=[.0001,.001]
def tag(r):return { .0001:'v1e-4',.001:'v1e-3'}[r]
def cases():return [{'seed':s,'arm':a,'value_rate':r,'label':f'{a}-{tag(r)}-{s}'} for s in SEEDS for a in ['values','joint'] for r in RATES]
_CACHE={}
def manifest(root):
    if str(root) not in _CACHE:
        m=json.loads((root/'data-manifest.json').read_text())
        for p,h in m['assets'].items():assert sha(p)==h,p
        _CACHE[str(root)]=m
    return _CACHE[str(root)]
def base(root):
    m=load_native(manifest(root)['models']['qwen']['path'],64).cuda().eval();configure(m,'local',1024,1024)
    with torch.no_grad():
        for l in m.model.layers:l.self_attn.sink_w.zero_();l.self_attn.sink_b.zero_()
    return m

def memory(m):return {n:p.detach().cpu().clone() for n,p in m.named_parameters() if n.endswith(('.virtual_keys','.virtual_values'))}
def backbone(m):
    import hashlib
    h=hashlib.sha256()
    for n,p in m.named_parameters():
        if not n.endswith(('.virtual_keys','.virtual_values')):h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def setup(root,arm='frozen',prefix='initial'):
    m=base(root);pairs=[(k.cuda(),v.cuda()) for k,v in torch.load(root/'qwen'/f'{prefix}.pt',map_location='cpu')];install(m,pairs,1024,arm);return m
def norm(params,gradient=False):
    values=[p.grad if gradient else p for p in params]
    return float(torch.stack([v.detach().double().square().sum() for v in values]).sum().sqrt()) if values else 0.
def loss(m,ids):
    hidden=m.model(ids).last_hidden_state[:,:-1];target=ids[:,1:];total=hidden.new_zeros(())
    def ce(h,t):return torch.nn.functional.cross_entropy(m.lm_head(h).reshape(-1,m.config.vocab_size),t.reshape(-1),reduction='sum')
    for i in range(0,hidden.shape[1],64):
        args=(hidden[:,i:i+64],target[:,i:i+64]);total=total+(checkpoint(ce,*args,use_reentrant=True) if torch.is_grad_enabled() else ce(*args))
    return total/target.numel()
@torch.no_grad()
def monitoring(m,root):
    m.eval();data=np.memmap(manifest(root)['qwen_train_path'],dtype='<i8',mode='r')
    # Fixed excluded anchor block is training-only monitoring, not development selection.
    ids=torch.tensor(data[:1024].copy(),device='cuda')[None];return loss(m,ids).item()
def factor(step):return min(step/100,1.) if step<100 else .5*(1+math.cos(math.pi*(step-100)/924))

@torch.no_grad()
def oracle(root,checkpoint_path=None):
    m=setup(root)
    if checkpoint_path:
        state=torch.load(checkpoint_path,map_location='cpu');assert state.keys()==memory(m).keys();m.load_state_dict(state,strict=False)
    pairs=[(l.self_attn.virtual_keys.detach().clone(),l.self_attn.virtual_values.detach().clone()) for l in m.model.layers]
    ids=torch.tensor(np.load(manifest(root)['qwen_dev'][0]['tokens']['qwen']['path'])[:1153],device='cuda');decoder=Decoder(m);ref=DeltaReference(m,pairs);observed=[];maximum=0.
    for i,t in enumerate(ids):
        a=decoder.step(t);b=ref.step(t);e=finite_errors(a,b)[0];torch.testing.assert_close(a,b,atol=.003,rtol=.0001);maximum=max(maximum,e);observed.append(a.cpu())
        if (i+1)%256==0:print('QWEN_INDEPENDENT_DELTA_ORACLE',i+1,maximum,flush=True)
    hidden=m.model(ids[None]).last_hidden_state[0];parallel=m.lm_head(hidden);errors=[0.,0.,0.]
    for i,a in enumerate(observed):
        e=finite_errors(a.cuda(),parallel[i],ids[i+1:i+2] if i+1<len(ids) else None);errors=[max(a,b) for a,b in zip(errors,e)]
    result={'independent_cached_oracle_passed':True,'tokens':1153,'independent_max_logit':maximum,'mixed_max_logit':errors[0],'mixed_relative_l2':errors[1],'mixed_max_target_ce':errors[2],'mixed_original_thresholds_passed':errors[0]<.01 and errors[1]<.001 and errors[2]<.001,'policy':'Cached independent delta reference blocking; mixed FP32 checks diagnostics, declared before outcomes; no relabeling.'}
    del m,ref,decoder,observed,parallel,hidden,pairs;gc.collect();torch.cuda.empty_cache();return result

def hf_reference(root):
    from transformers import AutoModelForCausalLM
    m=manifest(root);network=AutoModelForCausalLM.from_pretrained(m['models']['qwen']['path'],torch_dtype=torch.float32,local_files_only=True,attn_implementation='eager').cuda().eval()
    ids=torch.tensor(np.load(m['qwen_dev'][0]['tokens']['qwen']['path'])[:64],device='cuda')
    with torch.no_grad():value=network(ids[None],use_cache=False).logits[0].cpu()
    assert torch.isfinite(value).all();torch.save({'ids':ids.cpu(),'logits':value},root/'qwen/hf-reference.pt')

def gate(root):
    out=root/'qwen';out.mkdir(exist_ok=True);m=manifest(root)
    # Independent official HF process uses its own isolated pinned dependencies.
    env=dict(os.environ);env['PYTHONPATH']=str(root/'hf-reference-dependencies')+os.pathsep+env['PYTHONPATH'];subprocess.run([sys.executable,__file__,'hf','--root',str(root)],env=env,check=True)
    reference=torch.load(out/'hf-reference.pt',map_location='cpu');network=base(root)
    with torch.no_grad():actual=network.lm_head(network.model(reference['ids'].cuda()[None]).last_hidden_state)[0].cpu()
    finite_errors(actual.flatten(),reference['logits'].flatten());torch.testing.assert_close(actual,reference['logits'],atol=.003,rtol=.0001);base_error=(actual-reference['logits']).abs().max().item()
    prefixes=[m['qwen_original_prefix']]+m['training_prefixes']['qwen']
    for name,ids in zip(['initial','prose0','prose1'],prefixes):
        pairs=capture_prefix(network,torch.tensor(ids,device='cuda'));torch.save([(k.cpu(),v.cpu()) for k,v in pairs],out/f'{name}.pt')
    del network,actual,reference,pairs;gc.collect();torch.cuda.empty_cache()
    probe=setup(root,'joint');before=memory(probe);digest=backbone(probe);params=[p for p in probe.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=.001,weight_decay=0.,foreach=False)
    ids=torch.tensor(np.load(m['qwen_dev'][0]['tokens']['qwen']['path'])[:64],device='cuda')[None];probe.train();loss(probe,ids).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params);assert norm(params,True)>0;optimizer.step();assert any(not torch.equal(v,before[n]) for n,v in memory(probe).items());assert backbone(probe)==digest
    del probe,optimizer,params,ids;gc.collect();torch.cuda.empty_cache()
    result=oracle(root);write(out/'validation.json',{'pretrained_official_hf_max_logit':base_error,'prefix_gradient_and_update_passed':True,'joint_prefix_parameters':sum(v.numel() for v in before.values()),'gqa_representation':'perKVhead,notperqueryhead','initial_oracle':result,'initial_sha256':sha(out/'initial.pt'),'source_sha256':sha(root/'source-sha256.json')})

def qualify(root,index):
    case=cases()[index];p=root/'qwen/training'/case['label'];summary=json.loads((p/'qualification-input.json').read_text());assert sha(p/'final.pt')==summary['final_sha256']
    assert summary['identity']['case']==case and summary['identity']['source_sha256']==sha(root/'source-sha256.json') and summary['identity']['data_manifest_sha256']==sha(root/'data-manifest.json')
    attempt=p/'qualification-attempts';attempt.mkdir(exist_ok=True);name=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json'
    try:q=oracle(root,p/'final.pt')
    except Exception as error:write(attempt/name,{'status':'failed','error':repr(error),'checkpoint':summary['final_sha256']});raise
    write(attempt/name,{'status':'qualified_cached_oracle','oracle':q,'checkpoint':summary['final_sha256']});write(p/'oracle.json',q);write(p/'summary.json',summary)

def train(root,index):
    assert (root/'qwen/validation.json').exists();case=cases()[index];p=root/'qwen/training'/case['label'];p.mkdir(parents=True,exist_ok=True)
    if (p/'summary.json').exists():assert sha(p/'final.pt')==json.loads((p/'summary.json').read_text())['final_sha256'];return
    torch.manual_seed(case['seed']);m=setup(root,case['arm']);initial=memory(m);digest=backbone(m);groups={name:[v for n,v in m.named_parameters() if v.requires_grad and n.endswith('.virtual_'+name)] for name in ['keys','values']}
    optimizer=torch.optim.AdamW([{'params':v,'lr':.0001 if name=='keys' else case['value_rate'],'name':name} for name,v in groups.items() if v],weight_decay=0.,foreach=False);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    order=np.random.RandomState(case['seed']).permutation(np.arange(1,2049));np.save(p/'block-order.npy',order);ident={'case':case,'source_sha256':sha(root/'source-sha256.json'),'data_manifest_sha256':sha(root/'data-manifest.json'),'initial_sha256':sha(root/'qwen/initial.pt'),'block_order_sha256':sha(p/'block-order.npy')}
    if (p/'identity.json').exists():assert json.loads((p/'identity.json').read_text())==ident
    else:write(p/'identity.json',ident)
    first=0;elapsed=0.
    if (p/'resume.pt').exists():
        ck=torch.load(p/'resume.pt',map_location='cpu');assert ck['identity']==ident;m.load_state_dict(ck['memory'],strict=False);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);first=ck['step'];elapsed=ck['elapsed'];torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    else:write(p/'initial.json',{'monitoring_training_anchor_ce':monitoring(m,root),'backbone_sha256':digest,'component_norms':{k:norm(v) for k,v in groups.items()}})
    reconcile_metrics(p/'metrics.jsonl',first);data=np.memmap(manifest(root)['qwen_train_path'],dtype='<i8',mode='r');m.gradient_checkpointing_enable();start=time.monotonic();lastloss=ids=ck=None
    with (p/'metrics.jsonl').open('a') as f:
        for step in range(first,1024):
            m.train();optimizer.zero_grad(set_to_none=True);total=0.;used={g['name']:g['lr'] for g in optimizer.param_groups}
            for micro in range(2):
                block=int(order[2*step+micro]);ids=torch.tensor(data[block*2048:(block+1)*2048].copy(),device='cuda')[None];lastloss=loss(m,ids)
                if not torch.isfinite(lastloss):raise FloatingPointError('Nonfinite language loss')
                (lastloss/2).backward();total+=lastloss.item()/2
            before={k:norm(v,True) for k,v in groups.items()}
            if not all(math.isfinite(v) for v in before.values()):raise FloatingPointError('Nonfinite gradient')
            
            try:globalnorm=float(torch.nn.utils.clip_grad_norm_([p for v in groups.values() for p in v],1.,error_if_nonfinite=True))
            except RuntimeError as error:
                if 'non-finite' in str(error):raise FloatingPointError(str(error)) from error
                raise
            after={k:norm(v,True) for k,v in groups.items()};old={k:[p.detach().clone() for p in v] for k,v in groups.items()};oldnorm={k:norm(v) for k,v in groups.items()}
            optimizer.step();scheduler.step();update={k:math.sqrt(sum((p.detach().double()-o.double()).square().sum().item() for p,o in zip(v,old[k]))) for k,v in groups.items()}
            row={'step':step+1,'lm_ce':total,'elapsed_seconds':elapsed+time.monotonic()-start,'used_lr':used,'next_lr':{g['name']:g['lr'] for g in optimizer.param_groups},'gradient_global_preclip':globalnorm,'gradient_group_preclip':before,'gradient_group_postclip':after,'clipped':globalnorm>1.,'optimizer_update_l2':update,'relative_optimizer_update':{k:update[k]/max(oldnorm[k],1e-30) for k in groups}}
            if (step+1)%64==0:
                row['monitoring_training_anchor_ce']=monitoring(m,root);row['component_parameter_norms']={k:norm(v) for k,v in groups.items()}
                with torch.no_grad():
                    row['relative_parameter_change_by_layer_head']={n:((v-initial[n].to(v.device)).double().square().sum((2,3)).sqrt()/initial[n].to(v.device).double().square().sum((2,3)).sqrt().clamp_min(1e-30)).cpu().tolist() for n,v in m.named_parameters() if n in initial}
                    from virtualsink.uptraining.alternating_windows import rotate
                    l=m.model.layers[0];a=l.self_attn;probe=torch.tensor(data[:32].copy(),device='cuda')[None];q=a.q_proj(l.input_layernorm(m.model.embed_tokens(probe))).view(1,32,a.heads,a.head_dim).transpose(1,2);qm=rotate(q,torch.arange(32,device='cuda')+4,a.rope_theta)
                    k0=initial['model.layers.0.self_attn.virtual_keys'].to(q.device);delta=rotate(a.virtual_keys-k0,torch.arange(4,device=q.device),a.rope_theta).repeat_interleave(a.heads//a.kv_heads,1)
                    row['first_layer_training_probe_virtual_logit_max_change']=float((qm@delta.transpose(-1,-2)/a.head_dim**.5).abs().max())

            f.write(json.dumps(row)+'\n');f.flush();print(json.dumps(row),flush=True)
            if (step+1)%64==0:
                ck={'identity':ident,'memory':memory(m),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'step':step+1,'elapsed':elapsed+time.monotonic()-start,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()};torch.save(ck,p/'resume.tmp');(p/'resume.tmp').replace(p/'resume.pt')
    final=memory(m);assert backbone(m)==digest
    if case['arm']=='values':assert all(torch.equal(v,initial[n]) for n,v in final.items() if n.endswith('.virtual_keys'))
    if (p/'final.pt').exists():
        saved=torch.load(p/'final.pt',map_location='cpu');assert saved.keys()==final.keys() and all(torch.equal(saved[n],v) for n,v in final.items())
    else:torch.save(final,p/'final.tmp');(p/'final.tmp').replace(p/'final.pt')
    summary={'identity':ident,'steps':1024,'input_tokens':4194304,'final_sha256':sha(p/'final.pt'),'backbone_unchanged':True,'inactive_unchanged':True,'training_seconds':elapsed+time.monotonic()-start};write(p/'qualification-input.json',summary)
    del m,optimizer,groups,lastloss,ids,ck;gc.collect();torch.cuda.empty_cache();qualify(root,index)

class Natural:
    def __init__(self,m):
        from run_streaming_replication import QwenDecoder
        self.decoder=QwenDecoder(m,1024,4,True)
    def step(self,t):return self.decoder.step(t)
def documents(root,phase):return manifest(root)['qwen_dev'] if phase=='dev' else manifest(root)['pg19']+manifest(root)['scientific']
def cell(root,phase,policy,index):
    b=documents(root,phase)[index];n=2040 if b['domain']=='scientific' else 16384;p=root/'qwen/results'/phase/policy/b['key']
    if (p/'complete.json').exists():checked(root,phase,policy,index);return
    if phase=='test':assert policy in json.loads((root/'qwen/selection.json').read_text())['policies']
    p.mkdir(parents=True,exist_ok=False);checkpoint_info=None;q=None
    if policy=='natural':m=base(root);decoder=Natural(m)
    else:
        prefix=policy if policy in ['prose0','prose1'] else 'initial';m=setup(root,'frozen',prefix)
        if policy not in ['frozen','prose0','prose1']:
            f=root/'qwen/training'/policy;s=json.loads((f/'summary.json').read_text());q=json.loads((f/'oracle.json').read_text());assert q['independent_cached_oracle_passed'];assert sha(f/'final.pt')==s['final_sha256'];m.load_state_dict(torch.load(f/'final.pt',map_location='cpu'),strict=False);checkpoint_info=s['final_sha256']
        decoder=Decoder(m)
    write(p/'identity.json',{'book':b,'phase':phase,'policy':policy,'checkpoint_sha256':checkpoint_info,'qualification':q,'source_sha256':sha(root/'source-sha256.json'),'data_manifest_sha256':sha(root/'data-manifest.json'),'selection_sha256':sha(root/'qwen/selection.json') if phase=='test' else None,'initial_sha256':sha(root/'qwen/initial.pt'),'prefix_initialization':({'kind':'first4currentarticle','token_ids':np.load(b['tokens']['qwen']['path'])[:4].astype(int).tolist()} if policy=='natural' else {'kind':'training-only-sequential','sha256':sha(root/'qwen'/f'{policy if policy in ["prose0","prose1"] else "initial"}.pt')}),'cache_saved':1024,'cache_transient':1025,'positions':'prefixRoPE0..3/rebasedrecent','model':'Qwen2.5-0.5B BASE','decoder':'QwenFullKV Decoder or official-style natural QwenDecoder','cache_reset':True})
    ids=torch.tensor(np.load(b['tokens']['qwen']['path'])[:n+1],device='cuda');v=np.empty(n,dtype='<f8');start=time.monotonic()
    for i in range(n):
        logits=decoder.step(ids[i]);assert torch.isfinite(logits).all();v[i]=torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]).item();assert math.isfinite(v[i])
        if (i+1)%512==0:write(p/'progress.json',{'predictions':i+1,'budget':n,'elapsed_seconds':time.monotonic()-start});print('SCORED',phase,policy,b['key'],i+1,flush=True)
    np.save(p/'losses.npy',v);write(p/'complete.json',{'predictions':n,'ce':float(v.mean()),'post_ce':float(v[1024:].mean()),'loss_sha256':sha(p/'losses.npy'),'elapsed_seconds':time.monotonic()-start})

def checked(root,phase,policy,index):
    b=documents(root,phase)[index];n=2040 if b['domain']=='scientific' else 16384;p=root/'qwen/results'/phase/policy/b['key'];i=json.loads((p/'identity.json').read_text());c=json.loads((p/'complete.json').read_text());v=np.load(p/'losses.npy')
    assert v.shape==(n,) and np.isfinite(v).all() and sha(p/'losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-10
    assert i['book']==b and i['policy']==policy and i['phase']==phase and i['source_sha256']==sha(root/'source-sha256.json') and i['data_manifest_sha256']==sha(root/'data-manifest.json')
    if phase=='test':assert i['selection_sha256']==sha(root/'qwen/selection.json')
    if policy not in ['natural','frozen','prose0','prose1']:
        assert i['checkpoint_sha256']==sha(root/'qwen/training'/policy/'final.pt') and i['qualification']==json.loads((root/'qwen/training'/policy/'oracle.json').read_text())
    return v

def select(root):
    assert not list((root/'qwen/results/test').glob('*/*/complete.json'));scores={};chosen={};ineligible=[]
    for arm in ['values','joint']:
        scores[arm]={}
        for r in RATES:
            labels=[f'{arm}-{tag(r)}-{s}' for s in SEEDS]
            if any((root/'qwen/training'/p/'DIVERGED.json').exists() for p in labels):ineligible.append({'arm':arm,'rate':r});continue
            scores[arm][r]=float(np.mean([checked(root,'dev',p,i)[1024:].mean() for p in labels for i in range(4)]))
        assert .0001 in scores[arm];best=min(scores[arm].values());chosen[arm]=min(r for r,v in scores[arm].items() if v<=best+1e-6)
    policies=['natural','frozen','prose0','prose1']
    for a in ['values','joint']:
        for r in sorted({.0001,chosen[a]}):policies.extend(f'{a}-{tag(r)}-{s}' for s in SEEDS)
    write(root/'qwen/selection.json',{'selected_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'chosen_value_rates':chosen,'development_scores':scores,'ineligible':ineligible,'policies':policies,'source_sha256':sha(root/'source-sha256.json'),'data_manifest_sha256':sha(root/'data-manifest.json'),'rule':'Only4devbooks/all3seeds postCE;tieswithin1e-6lowerLR;test neverread'})

def worker(root,phase,index):
    if phase=='dev':
        p=cases()[index]['label']
        if (root/'qwen/training'/p/'DIVERGED.json').exists():print('INELIGIBLE',p,flush=True);return
        policies=[p];indices=range(4)
    else:policies=json.loads((root/'qwen/selection.json').read_text())['policies'];indices=[index]
    for p in policies:
        for i in indices:subprocess.run([sys.executable,__file__,'cell','--root',str(root),'--phase',phase,'--policy',p,'--index',str(i)],check=True)

def report(root):
    sel=json.loads((root/'qwen/selection.json').read_text());out={};flags={};rng=np.random.RandomState(8112026)
    for c in cases():
        p=root/'qwen/training'/c['label'];flags[c['label']]=json.loads((p/('DIVERGED.json' if (p/'DIVERGED.json').exists() else 'oracle.json')).read_text())
    for domain,indices in [('pg19',range(20)),('scientific',range(20,24))]:
        allvalues={p:[checked(root,'test',p,i) for i in indices] for p in sel['policies']};results={p:{r:[float(v[a:b].mean()) for v in vv] for r,a,b in [('pre',0,1020),('post',1024,None),('all',0,None)]} for p,vv in allvalues.items()};contrasts={}
        def contrast(d):
            samples=[d[np.ix_(rng.randint(0,3,3),rng.randint(0,d.shape[1],d.shape[1]))].mean() for _ in range(20000)]
            return {'mean_ce_delta':float(d.mean()),'ppl_percent':float(100*np.expm1(d.mean())),'interval95_percent':(100*np.expm1(np.percentile(samples,[2.5,97.5]))).tolist(),'interval97_5_percent':(100*np.expm1(np.percentile(samples,[1.25,98.75]))).tolist(),'per_seed':d.mean(1).tolist(),'per_book':d.mean(0).tolist(),'book_wins':int((d.mean(0)<0).sum())}
        chosen={a:np.array([results[f'{a}-{tag(sel["chosen_value_rates"][a])}-{s}']['post'] for s in SEEDS]) for a in ['values','joint']}
        for a in chosen:
            for ref in ['natural','frozen']:contrasts[a+'_vs_'+ref]=contrast(chosen[a]-np.array(results[ref]['post']))
            base=np.array([results[f'{a}-v1e-4-{s}']['post'] for s in SEEDS]);contrasts[a+'_vs_base']=contrast(chosen[a]-base)
        contrasts['joint_vs_values']=contrast(chosen['joint']-chosen['values']);out[domain]={'results':results,'contrasts':contrasts}
    write(root/'qwen/statistics.json',{'domains':out,'selection':sel,'all_candidate_outcomes':flags,'source_sha256':sha(root/'source-sha256.json'),'scope':'Qwen BASE full-valued GQA prefixonly adaptation; no originalzero-valuecheckpoint; no cross-tokenizer ranking;3seeds/20PG19/4scientificdocs; allnumericalflagsretained; independentverificationrequired.'})
    (root/'qwen/REPORT.md').write_text('# Qwen full-valued KV transfer complete\n\nAll prescribed selected outcomes complete; independent verification required. Full per-domain results/flags in statistics.json.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['hf','gate','train','qualify','cell','worker','select','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--phase',choices=['dev','test']);p.add_argument('--policy');a=p.parse_args();assert os.environ.get('SLURM_JOB_ID');verify_sources(a.root);torch.set_num_threads(4)
    if a.mode=='hf':hf_reference(a.root)
    elif a.mode=='gate':gate(a.root)
    elif a.mode=='train':
        folder=a.root/'qwen/training'/cases()[a.index]['label']
        if not (folder/'DIVERGED.json').exists():
            try:train(a.root,a.index)
            except FloatingPointError as error:
                records=[json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()] if (folder/'metrics.jsonl').exists() else []
                write(folder/'DIVERGED.json',{'case':cases()[a.index],'last_completed_step':records[-1]['step'] if records else 0,'error':repr(error),'classification':'Scientific divergence retained; no reducedLR/reseed/rescue','source_sha256':sha(a.root/'source-sha256.json'),'data_manifest_sha256':sha(a.root/'data-manifest.json')})
    elif a.mode=='qualify':qualify(a.root,a.index)
    elif a.mode=='cell':cell(a.root,a.phase,a.policy,a.index)
    elif a.mode=='worker':worker(a.root,a.phase,a.index)
    elif a.mode=='select':select(a.root)
    else:report(a.root)
