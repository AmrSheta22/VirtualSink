"""Fourfold unique training data, value-rate sweep, sealed fresh-book confirmation."""
import argparse,datetime,gc,hashlib,json,math,os,shutil,subprocess,sys,time,urllib.request
from pathlib import Path
import numpy as np
import torch
from kv_scale_plan import *
from kv_scale_recovery import finite_errors,reconcile_metrics
from run_kv_factorial import setup,backbone_hash,verify_sources
from run_prefix_kv import ASSETS,load,sha,write,language_loss,validation,memory_state
from virtualsink.uptraining.prefix_kv import PrefixKVDecoder
from virtualsink.uptraining.neox_streaming import NeoXDecoder


def metadata(root):
    m=json.loads((root/'prepared.json').read_text())
    for path,digest in m['assets'].items():assert sha(path)==digest,path
    assert sha(root/'initial.pt')==m['initial_sha256']
    return m


def prepare(root):
    from tokenizers import Tokenizer
    old=Path('/cluster/users/alex116u1/data/pythia-kv-factorial-20261104-streaming-followup')
    previous=json.loads((old/'prepared.json').read_text());original=json.loads((ASSETS/'manifest.json').read_text())
    assert sha(old/'initial.pt')==previous['initial_sha256'];shutil.copyfile(old/'initial.pt',root/'initial.pt')
    tokenizer_path=Path(original['models']['pythia410']['path'])/'tokenizer.json';tok=Tokenizer.from_file(str(tokenizer_path))
    data=root/'data';data.mkdir(exist_ok=True);assets={str(tokenizer_path):sha(tokenizer_path)}
    for p in [ASSETS/'manifest.json',old/'prepared.json']+[ASSETS/'data'/f'{split}-files.txt' for split in ['train','validation','test']]:assets[str(p)]=sha(p)
    assets.update({p:h for p,h in previous['assets'].items() if p.endswith(('model.safetensors','config.json','pythia410-validation.bin','pythia28-test.npz'))})
    identities={};ids=[];budget=(TRAIN_BLOCKS+1)*BLOCK
    def text(name):
        p=data/name.replace('/','-')
        if not p.exists():
            with urllib.request.urlopen('https://storage.googleapis.com/deepmind-gutenberg/'+name,timeout=120) as response:p.write_bytes(response.read())
        return p,p.read_bytes()
    for name in sorted((ASSETS/'data/train-files.txt').read_text().splitlines()):
        path,raw=text(name);encoded=tok.encode(raw.decode('utf-8')).ids;ids.extend(encoded);ids.append(tok.token_to_id('<|endoftext|>'))
        identities[name]={'text_sha256':sha(path),'tokens':len(encoded)};assets[str(path)]=sha(path);print('TRAIN_DATA',name,len(ids),budget,flush=True)
        if len(ids)>=budget:break
    assert len(ids)>=budget;trainpath=data/'train.bin';np.asarray(ids[:budget],dtype='<i8').tofile(trainpath);assets[str(trainpath)]=sha(trainpath)
    used_test={x['file'] for x in original['books']['test']}|{x['source'] for x in previous['books']}
    used_test_hash={x['sha256'] for x in original['books']['test']}|{x['text_sha256'] for x in previous['books']}
    used_val={x['file'] for x in original['books']['validation']};books={};excluded=[]
    for phase,split,count,used,used_hash in [('dev','validation',DEV_BOOKS,used_val,{x['sha256'] for x in original['books']['validation']}),('test','test',TEST_BOOKS,used_test,used_test_hash)]:
        books[phase]=[]
        for name in sorted((ASSETS/'data'/f'{split}-files.txt').read_text().splitlines()):
            if name in used:continue
            path,raw=text(name);digest=sha(path)
            assert digest not in used_hash and digest not in {b['text_sha256'] for bb in books.values() for b in bb}
            encoded=np.asarray(tok.encode(raw.decode('utf-8')).ids,dtype='<i8')
            if len(encoded)<PREDICTIONS+1:excluded.append({'source':name,'tokens':len(encoded),'reason':'length'});continue
            key=f'book{len(books[phase]):02d}';p=data/f'{phase}-{key}.npy';np.save(p,encoded[:PREDICTIONS+1]);assets[str(p)]=sha(p)
            assets[str(path)]=digest;books[phase].append({'key':key,'source':name,'text_sha256':digest,'path':str(p),'token_sha256':sha(p),'full_tokens':len(encoded)})
            print('EVAL_DATA',phase,len(books[phase]),name,flush=True)
            if len(books[phase])==count:break
        assert len(books[phase])==count
    write(root/'prepared.json',{'assets':assets,'train_path':str(trainpath),'train_books':identities,'books':books,'length_exclusions':excluded,'excluded_previous_test_files':sorted(used_test),
                              'initial_sha256':sha(root/'initial.pt'),'dataset_revision':original['dataset_revision'],'initializer_provenance':'Original parallel-captured training-only KV, unchanged from earlier factorial.',
                              'test_sealed_until_selection':True,'train_tokens':TRAIN_BLOCKS*BLOCK,'steps':STEPS,'seeds':SEEDS,'value_rates':VALUE_RATES})


@torch.no_grad()
def oracle(root,checkpoint=None):
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    from streaming_llm.kv_cache import StartRecentKVCache
    model,_=setup(root)
    if checkpoint:model.load_state_dict(torch.load(checkpoint,map_location='cpu'),strict=False)
    teacher=load();enable_gpt_neox_pos_shift_attention(teacher);past=tuple((l.attention.virtual_keys[None].clone(),l.attention.virtual_values[None].clone()) for l in model.gpt_neox.layers);cache=StartRecentKVCache(4,1020)
    with np.load(ASSETS/'data/pythia28-test.npz') as f:ids=torch.tensor(f['book000'][:1153],device='cuda')
    decoder=PrefixKVDecoder(model);observed=[];maximum=0.
    for i,t in enumerate(ids):
        reference=teacher(t.reshape(1,1),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True);past=cache(reference.past_key_values)
        value=decoder.step(t);cached_error=finite_errors(value,reference.logits[0,0])[0];maximum=max(maximum,cached_error);torch.testing.assert_close(value,reference.logits[0,0],atol=.003,rtol=.0001);observed.append(value.cpu())
        if (i+1)%256==0:print('CACHED_ORACLE',i+1,maximum,flush=True)
    for l in model.gpt_neox.layers:l.attention.observe_virtual=False
    parallel=model(ids[None],use_cache=False).logits[0];logit=relative=ce=0.
    for i,value in enumerate(observed):
        value=value.cuda()
        errors=finite_errors(value,parallel[i],ids[i+1:i+2] if i+1<len(ids) else None)
        logit=max(logit,errors[0]);relative=max(relative,errors[1]);ce=max(ce,errors[2])
    result={'tokens':1153,'cached_oracle_passed':True,'cached_max_logit_error':maximum,'mixed_max_logit':logit,'mixed_relative_l2':relative,'mixed_max_target_ce':ce,'mixed_original_thresholds_passed':logit<.01 and relative<.001 and ce<.001,
            'prespecified_policy':'Independent cached/HF oracle is blocking. Mixed batched/streaming limits are recorded diagnostics for all arms, including failures, not posthoc waived gates.'}
    del model,teacher,decoder,parallel,past;gc.collect();torch.cuda.empty_cache();return result


def group_norm(parameters,gradient=False):
    values=[p.grad.detach() if gradient else p.detach() for p in parameters]
    if not values:return 0.
    return torch.stack([v.double().square().sum() for v in values]).sum().sqrt().item()


def train(root,index):
    m=metadata(root);assert (root/'validation.json').exists();case=training_cases()[index];seed,arm=case['seed'],case['arm'];torch.manual_seed(seed)
    folder=root/'training'/case['label'];folder.mkdir(parents=True,exist_ok=True);model,selected=setup(root,arm);initial=memory_state(model);base=backbone_hash(model)
    groups=[];components={}
    for component in ['keys','values']:
        params=[p for n,p in model.named_parameters() if p.requires_grad and n.endswith('.virtual_'+component)];components[component]=params
        if params:groups.append({'params':params,'lr':KEY_RATE if component=='keys' else case['value_rate'],'name':component})
    optimizer=torch.optim.AdamW(groups,weight_decay=0.,foreach=False);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule_factor)
    order=np.random.RandomState(seed).permutation(np.arange(1,TRAIN_BLOCKS+1));np.save(folder/'block-order.npy',order)
    identity={'case':case,'prepared_sha256':sha(root/'prepared.json'),'initial_sha256':sha(root/'initial.pt'),'source_sha256':sha(root/'source-sha256.json'),'block_order_sha256':sha(folder/'block-order.npy')}
    if (folder/'identity.json').exists():assert json.loads((folder/'identity.json').read_text())==identity
    else:write(folder/'identity.json',identity)
    data=np.memmap(m['train_path'],dtype='<i8',mode='r');val=np.memmap(ASSETS/'data/pythia410-validation.bin',dtype='<i8',mode='r');first=0;elapsed=0.
    if (folder/'resume.pt').exists():
        ck=torch.load(folder/'resume.pt',map_location='cpu');assert ck['identity']==identity;model.load_state_dict(ck['memory'],strict=False);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);first=ck['step'];elapsed=ck['elapsed'];torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);print('RESUME',first,flush=True)
    else:write(folder/'initial.json',{'validation_tail_ce':validation(model,val),'backbone_sha256':base,'initial_component_norms':{k:group_norm(v) for k,v in components.items()}})
    reconcile_metrics(folder/'metrics.jsonl',first)
    loss=ids=ck=None  # Conditional optimizer-loop temporaries also exist on final-step recovery.
    model.gradient_checkpointing_enable();model.enable_input_require_grads();start=time.monotonic()
    with (folder/'metrics.jsonl').open('a') as f:
        for step in range(first,STEPS):
            model.train();optimizer.zero_grad(set_to_none=True);loss_total=0.;used_lr={g['name']:g['lr'] for g in optimizer.param_groups}
            for micro in range(2):
                block=int(order[2*step+micro]);ids=torch.tensor(data[block*BLOCK:(block+1)*BLOCK].copy(),device='cuda')[None];loss=language_loss(model,ids)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite language loss')
                (loss/2).backward();loss_total+=loss.item()/2
            before={k:group_norm(v,True) for k,v in components.items()}
            if not all(math.isfinite(v) for v in before.values()):raise FloatingPointError('Nonfinite accumulated gradient group norm')
            try:global_before=float(torch.nn.utils.clip_grad_norm_(selected,1.,error_if_nonfinite=True))
            except RuntimeError as error:
                if 'non-finite' in str(error):raise FloatingPointError(str(error)) from error
                raise
            after={k:group_norm(v,True) for k,v in components.items()}
            optimizer.step();scheduler.step();row={'step':step+1,'lm_ce':loss_total,'elapsed_seconds':elapsed+time.monotonic()-start,'used_lr':used_lr,'next_lr':{g['name']:g['lr'] for g in optimizer.param_groups},'gradient_global_preclip':global_before,'gradient_group_preclip':before,'gradient_group_postclip':after,'clipped':global_before>1.}
            if (step+1)%64==0:
                row['validation_tail_ce']=validation(model,val);row['component_parameter_norms']={k:group_norm(v) for k,v in components.items()}
            f.write(json.dumps(row)+'\n');f.flush();print(json.dumps(row),flush=True)
            if (step+1)%64==0:
                ck={'identity':identity,'memory':memory_state(model),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'step':step+1,'elapsed':elapsed+time.monotonic()-start,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()};torch.save(ck,folder/'resume.tmp');(folder/'resume.tmp').replace(folder/'resume.pt')
                if step+1 in [256,512,1024]:torch.save(ck['memory'],folder/f'step{step+1}.pt')
    final=memory_state(model);assert backbone_hash(model)==base
    for n,v in final.items():
        if arm=='values' and n.endswith('.virtual_keys'):assert torch.equal(v,initial[n])
    torch.save(final,folder/'final.pt');summary={'identity':identity,'steps':STEPS,'input_tokens':TRAIN_BLOCKS*BLOCK,'final_validation_tail_ce':validation(model,val),'training_seconds':elapsed+time.monotonic()-start,'final_sha256':sha(folder/'final.pt'),'backbone_unchanged':True,'inactive_unchanged':True}
    write(folder/'qualification-input.json',summary)
    del model,optimizer,selected,groups,components,loss,ids,ck;gc.collect();torch.cuda.empty_cache();qualify(root,index)


def qualify(root,index):
    """Repeatable read-only checkpoint qualification; never takes optimizer steps.

    Write only new qualification-attempt evidence and passing summary. Repeated
    qualification cannot overwrite earlier failed attempt evidence or change KV.
    """
    metadata(root);case=training_cases()[index];folder=root/'training'/case['label']
    summary=json.loads((folder/'qualification-input.json').read_text())
    assert summary['identity']['case']==case and summary['steps']==STEPS
    assert summary['identity']['source_sha256']==sha(root/'source-sha256.json')
    assert summary['identity']['prepared_sha256']==sha(root/'prepared.json')
    assert sha(folder/'final.pt')==summary['final_sha256']
    attempts=folder/'qualification-attempts';attempts.mkdir(exist_ok=True)
    import uuid
    attempt=attempts/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-'+uuid.uuid4().hex+'.json')
    try:
        result=oracle(root,folder/'final.pt')
        assert result['cached_oracle_passed']
    except Exception as error:
        write(attempt,{'status':'failed','checkpoint_sha256':summary['final_sha256'],'error':repr(error)})
        raise
    write(attempt,{'status':'passed_cached_gate','checkpoint_sha256':summary['final_sha256'],'oracle':result})
    write(folder/'oracle.json',result);write(folder/'summary.json',summary)


@torch.no_grad()
def cell(root,phase,policy,book_index):
    m=metadata(root);book=m['books'][phase][book_index]
    if phase=='test':
        selected=json.loads((root/'selection.json').read_text());assert policy in selected['policies']
    else:assert policy in {c['label'] for c in training_cases()}
    folder=root/'results'/phase/policy/book['key']
    if (folder/'complete.json').exists():
        checked(root,phase,policy,book);return
    folder.mkdir(parents=True,exist_ok=False);checkpoint=None;qual=None
    if policy=='natural':model=load();decoder=NeoXDecoder(model,CAPACITY,4,True)
    else:
        model,_=setup(root)
        if policy!='frozen':
            training=root/'training'/policy;summary=json.loads((training/'summary.json').read_text());qual=json.loads((training/'oracle.json').read_text());assert qual['cached_oracle_passed'];checkpoint=sha(training/'final.pt');assert checkpoint==summary['final_sha256'];model.load_state_dict(torch.load(training/'final.pt',map_location='cpu'),strict=False)
        decoder=PrefixKVDecoder(model)
    write(folder/'identity.json',{'phase':phase,'policy':policy,'book':book,'checkpoint_sha256':checkpoint,'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json'),'initial_sha256':sha(root/'initial.pt'),'selection_sha256':sha(root/'selection.json') if phase=='test' else None,'oracle':qual,'cache_reset':True})
    ids=torch.tensor(np.load(book['path']),device='cuda');losses=np.empty(PREDICTIONS,dtype='<f8');mass=None;start=time.monotonic()
    for i in range(PREDICTIONS):
        logits=decoder.step(ids[i]);losses[i]=torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]).item();assert math.isfinite(losses[i])
        if policy!='natural':
            u=decoder.usage().double();mass=u if mass is None else mass+u
        if (i+1)%512==0:
            row={'predictions':i+1,'budget':PREDICTIONS,'elapsed_seconds':time.monotonic()-start,'seconds_per_prediction':(time.monotonic()-start)/(i+1)};write(folder/'progress.json',row);print(phase,policy,book['key'],json.dumps(row),flush=True)
    np.save(folder/'losses.npy',losses);write(folder/'complete.json',{'predictions':PREDICTIONS,'ce':float(losses.mean()),'post_ce':float(losses[1024:].mean()),'loss_sha256':sha(folder/'losses.npy'),'elapsed_seconds':time.monotonic()-start,'virtual_usage':(mass/PREDICTIONS).cpu().tolist() if mass is not None else None})


def checked(root,phase,policy,book):
    folder=root/'results'/phase/policy/book['key'];c=json.loads((folder/'complete.json').read_text());i=json.loads((folder/'identity.json').read_text());v=np.load(folder/'losses.npy')
    assert v.shape==(PREDICTIONS,) and np.isfinite(v).all() and sha(folder/'losses.npy')==c['loss_sha256'] and abs(v[1024:].mean()-c['post_ce'])<1e-9 and abs(v.mean()-c['ce'])<1e-9
    assert i['book']==book and i['policy']==policy and i['phase']==phase and i['cache_reset'] and i['source_sha256']==sha(root/'source-sha256.json') and i['prepared_sha256']==sha(root/'prepared.json') and i['initial_sha256']==sha(root/'initial.pt')
    if policy not in ['frozen','natural']:
        assert i['checkpoint_sha256']==sha(root/'training'/policy/'final.pt')
        assert i['oracle']==json.loads((root/'training'/policy/'oracle.json').read_text()) and i['oracle']['cached_oracle_passed']
    if phase=='test':assert i['selection_sha256']==sha(root/'selection.json')
    return v


def select(root):
    m=metadata(root);scores={};selected={};ineligible=[]
    for arm in ARMS:
        scores[arm]={}
        for rate in VALUE_RATES:
            failed=[f'{arm}-{rate_tag(rate)}-{seed}' for seed in SEEDS if (root/'training'/f'{arm}-{rate_tag(rate)}-{seed}'/'DIVERGED.json').exists()]
            if failed:
                ineligible.append({'arm':arm,'value_rate':rate,'diverged_cases':failed});continue
            scores[arm][rate]=float(np.mean([checked(root,'dev',f'{arm}-{rate_tag(rate)}-{seed}',b)[1024:].mean() for seed in SEEDS for b in m['books']['dev']]))
        assert 1e-4 in scores[arm],'Mandatory base-rate arm diverged; confirmation cannot silently omit it'
        selected[arm]=choose_rate(scores[arm])
    assert not any((root/'results/test').glob('*/*/complete.json')) if (root/'results/test').exists() else True
    write(root/'selection.json',{'selected_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'chosen_value_rates':selected,'development_scores':scores,'ineligible_rate_outcomes':ineligible,'policies':final_policies(selected),'selection_rule':'Lowest3seed/4devbook mean postevictionCE among rates with all3finitecompletedseeds; tieswithin1e-6 preferlowerLR; never reads confirmation losses. All divergence outcomes retained.','source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json')})


def worker(root,phase,index):
    if phase=='dev':
        case=training_cases()[index]
        if (root/'training'/case['label']/'DIVERGED.json').exists():print('DEV_INELIGIBLE_RECORDED_DIVERGENCE',case['label'],flush=True);return
        policies=[case['label']];books=range(DEV_BOOKS)
    else:policies=json.loads((root/'selection.json').read_text())['policies'];books=[index]
    for policy in policies:
        for b in books:subprocess.run([sys.executable,__file__,'cell','--root',str(root),'--phase',phase,'--policy',policy,'--index',str(b)],check=True)


def report(root):
    m=metadata(root);selection=json.loads((root/'selection.json').read_text());results={};qualifications={};divergences={}
    assert selection['source_sha256']==sha(root/'source-sha256.json') and selection['prepared_sha256']==sha(root/'prepared.json')
    for case in training_cases():
        p=root/'training'/case['label']
        if (p/'DIVERGED.json').exists():divergences[case['label']]=json.loads((p/'DIVERGED.json').read_text());continue
        summary=json.loads((p/'summary.json').read_text());assert summary['steps']==STEPS and summary['input_tokens']==TRAIN_BLOCKS*BLOCK and summary['backbone_unchanged'] and summary['inactive_unchanged'];qualifications[case['label']]=json.loads((p/'oracle.json').read_text());assert qualifications[case['label']]['cached_oracle_passed']
    for arm in ARMS:
        scores={}
        for rate in VALUE_RATES:
            labels=[f'{arm}-{rate_tag(rate)}-{seed}' for seed in SEEDS]
            if any(label in divergences for label in labels):continue
            scores[rate]=float(np.mean([checked(root,'dev',label,book)[1024:].mean() for label in labels for book in m['books']['dev']]))
            assert abs(scores[rate]-selection['development_scores'][arm][str(rate)])<1e-12
        assert choose_rate(scores)==selection['chosen_value_rates'][arm]
    for policy in selection['policies']:
        results[policy]=[{region:float(v[a:b].mean()) for region,a,b in [('pre',0,1020),('post',1024,None),('beyond10',10240,None),('all',0,None)]} for v in [checked(root,'test',policy,book) for book in m['books']['test']]]
    contrasts={};rng=np.random.RandomState(6112026)
    def contrast(d):
        bootstrap=[]
        for _ in range(20000):
            ss=rng.randint(0,len(SEEDS),len(SEEDS));bb=rng.randint(0,TEST_BOOKS,TEST_BOOKS);bootstrap.append(float(d[np.ix_(ss,bb)].mean()))
        return {'mean_ce_delta':float(d.mean()),'ppl_percent':100*math.expm1(float(d.mean())),'interval95_percent':(100*np.expm1(np.percentile(bootstrap,[2.5,97.5]))).tolist(),'interval97_5_percent_two_coprimary':(100*np.expm1(np.percentile(bootstrap,[1.25,98.75]))).tolist(),'per_seed_ce_delta':d.mean(1).tolist(),'per_book_seed_mean_ce_delta':d.mean(0).tolist(),'seed_mean_book_wins':int((d.mean(0)<0).sum())}
    for arm in ARMS:
        chosen=selection['chosen_value_rates'][arm];selected_values=np.asarray([[r['post'] for r in results[f'{arm}-{rate_tag(chosen)}-{seed}']] for seed in SEEDS]);base=np.asarray([[r['post'] for r in results[f'{arm}-v1e-4-{seed}']] for seed in SEEDS]);contrasts[arm]={}
        for ref in ['natural','frozen']:contrasts[arm]['selected_vs_'+ref]=contrast(selected_values-np.asarray([r['post'] for r in results[ref]]))
        for ref in ['natural','frozen']:contrasts[arm]['base_rate_vs_'+ref]=contrast(base-np.asarray([r['post'] for r in results[ref]]))
        contrasts[arm]['selected_vs_base_rate']=contrast(selected_values-base)
    left=np.asarray([[r['post'] for r in results[f'joint-{rate_tag(selection["chosen_value_rates"]["joint"])}-{seed}']] for seed in SEEDS]);right=np.asarray([[r['post'] for r in results[f'values-{rate_tag(selection["chosen_value_rates"]["values"])}-{seed}']] for seed in SEEDS]);contrasts['selected_joint_vs_selected_values']=contrast(left-right)
    write(root/'statistics.json',{'results':results,'contrasts':contrasts,'selection':selection,'training_oracles':qualifications,'divergence_outcomes':divergences,'scope':'Prespecified scaled-data/valueLRstudy: selectiononly4devbooks; confirmation20newbooks;3seeds; cachedoracleblocking,mixedFP32thresholddiagnosticsflagged. Bootstrap97.5%intervals descriptive two-coprimary adjustment,3seedlimitations remain.'})
    lines=['# Scaled KV/value learning-rate confirmation','', '| Policy | Post-eviction PPL |','|---|---:|']
    for policy,rows in results.items():lines.append('| {} | {:.6f} |'.format(policy,math.exp(np.mean([r['post'] for r in rows]))))
    lines+=['','Chosen value rates: '+str(selection['chosen_value_rates']), 'Mixed-path diagnostic failures: '+str([p for p,q in qualifications.items() if not q['mixed_original_thresholds_passed']]),'These diagnostic flags remain failures of their recorded limits; strict independent cached/HF runtime gates passed. No old checkpoint gates relabeled.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('SCALE_REPORT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','gate','train','worker','cell','select','report','qualify']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--phase',choices=['dev','test']);p.add_argument('--policy');a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID');verify_sources(a.root);torch.set_num_threads(4)
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='gate':metadata(a.root);write(a.root/'validation.json',oracle(a.root))
    elif a.mode=='train':
        case=training_cases()[a.index];folder=a.root/'training'/case['label']
        if not (folder/'DIVERGED.json').exists():
            try:train(a.root,a.index)
            except FloatingPointError as error:
                rows=[json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()] if (folder/'metrics.jsonl').exists() else []
                write(folder/'DIVERGED.json',{'case':case,'last_completed_step':rows[-1]['step'] if rows else 0,'error':str(error),'source_sha256':sha(a.root/'source-sha256.json'),'prepared_sha256':sha(a.root/'prepared.json'),'classification':'Prespecified nonfinite optimization outcome, not a harness recovery/retry. Retain failed candidate, no reducedLR/rescuedcheckpoint.'});print('RECORDED_SCIENTIFIC_DIVERGENCE',case['label'],str(error),flush=True)
    elif a.mode=='worker':worker(a.root,a.phase,a.index)
    elif a.mode=='cell':cell(a.root,a.phase,a.policy,a.index)
    elif a.mode=='qualify':qualify(a.root,a.index)
    elif a.mode=='select':select(a.root)
    else:report(a.root)
