"""Matched K-only/V-only/joint training and fresh-book persistent streaming."""
import argparse, gc, hashlib, json, math, os, shutil, time, urllib.request
from pathlib import Path
import numpy as np
import torch
from kv_factorial_plan import *
from run_prefix_kv import ASSETS, load, language_loss, validation, memory_state, oracle_parity, sha, write
from virtualsink.uptraining.prefix_kv import install, PrefixKVDecoder
from virtualsink.uptraining.neox_streaming import NeoXDecoder


def verify_sources(root):
    for name, digest in json.loads((root/'source-sha256.json').read_text()).items():
        assert sha(root/'release'/name) == digest, name


def prepared(root):
    manifest=json.loads((root/'prepared.json').read_text())
    for filename,digest in manifest['assets'].items():
        assert sha(filename)==digest,filename
    assert sha(root/'initial.pt')==manifest['initial_sha256']
    return manifest


def setup(root,arm='frozen'):
    model=load()
    pairs=torch.load(root/'initial.pt',map_location='cpu')
    install(model,[(p['key'].cuda(),p['value'].cuda()) for p in pairs],CAPACITY)
    selected=select_parameters(model,arm)
    expected={'frozen':0,'keys':98304,'values':98304,'joint':196608}[arm]
    assert sum(p.numel() for p in selected)==expected
    return model,selected


def backbone_hash(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        if not name.endswith(('.virtual_keys','.virtual_values')):
            digest.update(name.encode());digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def prepare(root):
    from tokenizers import Tokenizer
    original=Path('/cluster/users/alex116u1/data/pythia-prefix-kv-20261018-r4')
    ident=json.loads((original/'identity.json').read_text())
    for filename,digest in ident['assets'].items():assert sha(filename)==digest
    old=json.loads((ASSETS/'manifest.json').read_text())
    assert sha(original/'initial.pt')==ident['initial_sha256']
    shutil.copyfile(original/'initial.pt',root/'initial.pt')
    tokenizer_path=Path(old['models']['pythia410']['path'])/'tokenizer.json'
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    used={b['file'] for b in old['books']['test']}
    used_hashes={b['sha256'] for b in old['books']['test']}
    files=sorted((ASSETS/'data/test-files.txt').read_text().splitlines())
    data=root/'data';data.mkdir(exist_ok=True);books=[];rejected=[]
    # Prespecified first twelve eligible UNUSED files in pinned sorted order;
    # length eligibility only, before any model losses are computed.
    for name in files:
        if name in used:continue
        path=data/Path(name).name
        if not path.exists():
            with urllib.request.urlopen('https://storage.googleapis.com/deepmind-gutenberg/'+name,timeout=120) as response:
                path.write_bytes(response.read())
        text=path.read_bytes();digest=hashlib.sha256(text).hexdigest()
        assert digest not in used_hashes and digest not in {b['text_sha256'] for b in books}
        ids=np.asarray(tokenizer.encode(text.decode('utf-8')).ids,dtype='<i8')
        if len(ids)<PREDICTIONS+1:
            rejected.append({'file':name,'reason':'fewer_than_16385_tokens','tokens':len(ids),'sha256':digest});continue
        key=f'book{len(books):02d}';tokenpath=data/(key+'.npy')
        np.save(tokenpath,ids[:PREDICTIONS+1])
        books.append({'key':key,'source':name,'text_sha256':digest,'token_sha256':sha(tokenpath),'path':str(tokenpath),'full_token_count':len(ids),'predictions':PREDICTIONS})
        print('FRESH_BOOK',len(books),name,len(ids),flush=True)
        if len(books)==BOOKS:break
    assert len(books)==BOOKS
    assets=dict(ident['assets']);assets[str(tokenizer_path)]=sha(tokenizer_path)
    assets.update({b['path']:b['token_sha256'] for b in books})
    assets[str(ASSETS/'data/test-files.txt')]=sha(ASSETS/'data/test-files.txt')
    manifest={'assets':assets,'books':books,'rejected_by_length':rejected,'dataset_revision':old['dataset_revision'],
              'initial_sha256':sha(root/'initial.pt'),'original_initialization_root':str(original),
              'capture_provenance':'Original PARALLEL-captured training-only initial KV. Identical causal baseline for all arms. Not the later sequential-control repair.',
              'anchor_token_ids':ident['anchor_token_ids'],'selection':'First12 sorted unused pinned PG19 test files with >=16385 tokens; no loss-based selection.',
              'seeds':SEEDS,'steps':STEPS,'input_tokens_per_trained_arm':1048576,'training_blocks':'Permutation of complete 2048-token blocks1..512; excludes anchor-containing block0, no repeats.',
              'evaluation':'Reset cache per book;16384 targets/book;1024 total saved including4 permanent slots,1025 transient; same token targets all policies.'}
    write(root/'prepared.json',manifest)
    print('PREPARATION_COMPLETE',flush=True)


def gate(root):
    prepared(root)
    result={'oracle':oracle_parity(root),'gradient_checks':{}}
    model,_=setup(root);base=backbone_hash(model);initial=memory_state(model)
    train_data=np.memmap(ASSETS/'data/pythia410-train.bin',dtype='<i8',mode='r')
    ids=torch.tensor(train_data[2048:2560].copy(),device='cuda')[None]
    for arm in ARMS:
        model.load_state_dict(initial,strict=False);selected=select_parameters(model,arm)
        optimizer=torch.optim.AdamW(selected,lr=1e-4,weight_decay=0.,foreach=False)
        loss=language_loss(model,ids);loss.backward()
        norms={n:p.grad.norm().item() for n,p in model.named_parameters() if p.requires_grad}
        assert all(math.isfinite(v) and v>0 for v in norms.values())
        assert all(p.grad is None for n,p in model.named_parameters() if not p.requires_grad)
        optimizer.step();after=memory_state(model)
        for n,value in initial.items():
            active=(n.endswith('.virtual_keys') and arm in ['keys','joint']) or (n.endswith('.virtual_values') and arm in ['values','joint'])
            assert (not torch.equal(after[n],value)) if active else torch.equal(after[n],value)
        assert backbone_hash(model)==base
        result['gradient_checks'][arm]={'parameters':sum(p.numel() for p in selected),'gradient_norms':norms,'inactive_and_backbone_unchanged':True}
        del optimizer
    write(root/'validation.json',result);print('FACTORIAL_GATE_PASSED',flush=True)


def train(root,index):
    prepared(root);assert (root/'validation.json').exists()
    seed,arm=training_cases()[index];torch.manual_seed(seed);model,selected=setup(root,arm)
    folder=root/'training'/f'{arm}-{seed}';folder.mkdir(parents=True,exist_ok=True)
    identity={'seed':seed,'arm':arm,'initial_sha256':sha(root/'initial.pt'),'prepared_sha256':sha(root/'prepared.json'),'source_sha256':sha(root/'source-sha256.json')}
    if (folder/'identity.json').exists():assert json.loads((folder/'identity.json').read_text())==identity
    else:write(folder/'identity.json',identity)
    data=np.memmap(ASSETS/'data/pythia410-train.bin',dtype='<i8',mode='r');val=np.memmap(ASSETS/'data/pythia410-validation.bin',dtype='<i8',mode='r')
    order=np.random.RandomState(seed).permutation(np.arange(1,513));assert len(data)>=513*2048
    np.save(folder/'block-order.npy',order)
    initial=memory_state(model);backbone=backbone_hash(model)
    optimizer=torch.optim.AdamW(selected,lr=1e-4,weight_decay=0.,foreach=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min(s/25,1.) if s<25 else .5*(1+math.cos(math.pi*(s-25)/231)))
    first=0;elapsed_before=0.
    if (folder/'resume.pt').exists():
        resumed=torch.load(folder/'resume.pt',map_location='cpu');assert resumed['identity']==identity
        model.load_state_dict(resumed['memory'],strict=False);optimizer.load_state_dict(resumed['optimizer']);scheduler.load_state_dict(resumed['scheduler'])
        first=resumed['step'];elapsed_before=resumed['elapsed'];torch.set_rng_state(resumed['cpu_rng']);torch.cuda.set_rng_state(resumed['cuda_rng'])
        print('RESUMING',seed,arm,first,flush=True)
    else:write(folder/'initial.json',{'validation_tail_ce':validation(model,val),'backbone_sha256':backbone,'parameters':sum(p.numel() for p in selected),'block_order_sha256':sha(folder/'block-order.npy')})
    model.gradient_checkpointing_enable();model.enable_input_require_grads();started=time.monotonic()
    with (folder/'metrics.jsonl').open('a') as log:
        for step in range(first,STEPS):
            model.train();optimizer.zero_grad(set_to_none=True);total=0.
            for micro in range(2):
                block=int(order[step*2+micro]);ids=torch.tensor(data[block*2048:(block+1)*2048].copy(),device='cuda')[None]
                loss=language_loss(model,ids);assert torch.isfinite(loss);(loss/2).backward();total+=loss.item()/2
            torch.nn.utils.clip_grad_norm_(selected,1.,error_if_nonfinite=True)
            optimizer.step();scheduler.step()
            row={'step':step+1,'lm_ce':total,'elapsed_seconds':elapsed_before+time.monotonic()-started,'lr':scheduler.get_last_lr()[0]}
            if (step+1)%32==0:row['validation_tail_ce']=validation(model,val)
            log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
            if (step+1)%32==0:
                checkpoint={'identity':identity,'memory':memory_state(model),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'step':step+1,'elapsed':elapsed_before+time.monotonic()-started,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()}
                torch.save(checkpoint,folder/'resume.tmp');(folder/'resume.tmp').replace(folder/'resume.pt')
    final=memory_state(model)
    for n,value in initial.items():
        if (arm=='keys' and n.endswith('.virtual_values')) or (arm=='values' and n.endswith('.virtual_keys')):assert torch.equal(value,final[n])
    assert backbone_hash(model)==backbone
    torch.save(final,folder/'final.pt');tail=validation(model,val)
    summary={'identity':identity,'steps':STEPS,'input_tokens':1048576,'final_validation_tail_ce':tail,'elapsed_training_seconds':elapsed_before+time.monotonic()-started,'final_sha256':sha(folder/'final.pt'),'backbone_unchanged':True,'inactive_memory_unchanged':True}
    del model,optimizer,selected;gc.collect();torch.cuda.empty_cache()
    # Reuse the frozen independent HF cached oracle and unchanged mixed-path gates.
    if not (folder/'initial.pt').exists():(folder/'initial.pt').symlink_to(root/'initial.pt')
    oracle=oracle_parity(folder,True);write(folder/'trained-validation.json',oracle)
    write(folder/'summary.json',summary);print('TRAINING_COMPLETE',seed,arm,flush=True)


@torch.no_grad()
def evaluate(root,index):
    manifest=prepared(root);policy,book_index=evaluation_cases()[index];book=manifest['books'][book_index]
    folder=root/'results'/policy/book['key'];folder.mkdir(parents=True,exist_ok=False)
    checkpoint=None
    if policy=='natural':model=load();decoder=NeoXDecoder(model,CAPACITY,4,True)
    else:
        model,_=setup(root)
        if policy!='frozen':
            training=root/'training'/policy;assert (training/'summary.json').exists() and (training/'trained-validation.json').exists()
            checkpoint=sha(training/'final.pt');assert checkpoint==json.loads((training/'summary.json').read_text())['final_sha256']
            model.load_state_dict(torch.load(training/'final.pt',map_location='cpu'),strict=False)
        decoder=PrefixKVDecoder(model)
    ids=torch.tensor(np.load(book['path']),device='cuda');values=np.empty(PREDICTIONS,dtype='<f8');mass=None;start=time.monotonic()
    write(folder/'identity.json',{'policy':policy,'book':book,'checkpoint_sha256':checkpoint,'initial_sha256':sha(root/'initial.pt'),'prepared_sha256':sha(root/'prepared.json'),'source_sha256':sha(root/'source-sha256.json'),'cache_reset':True})
    for i in range(PREDICTIONS):
        logits=decoder.step(ids[i]);values[i]=torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]).item();assert math.isfinite(values[i])
        if policy!='natural':
            observed=decoder.usage().double();mass=observed if mass is None else mass+observed
        if (i+1)%512==0:
            row={'predictions':i+1,'budget':PREDICTIONS,'elapsed_seconds':time.monotonic()-start,'seconds_per_prediction':(time.monotonic()-start)/(i+1)}
            write(folder/'progress.json',row);print(policy,book['key'],json.dumps(row),flush=True)
    np.save(folder/'losses.npy',values)
    write(folder/'complete.json',{'predictions':PREDICTIONS,'loss_sha256':sha(folder/'losses.npy'),'ce':float(values.mean()),'post_ce':float(values[1024:].mean()),'elapsed_seconds':time.monotonic()-start,'virtual_usage':(mass/PREDICTIONS).cpu().tolist() if mass is not None else None})


def report(root):
    manifest=prepared(root);results={};missing=[]
    training_rows={};initial=torch.load(root/'initial.pt',map_location='cpu')
    for seed,arm in training_cases():
        folder=root/'training'/f'{arm}-{seed}'
        if not (folder/'summary.json').exists():missing.append(str(folder));continue
        summary=json.loads((folder/'summary.json').read_text());oracle=json.loads((folder/'trained-validation.json').read_text())
        assert summary['steps']==STEPS and summary['input_tokens']==1048576 and summary['backbone_unchanged'] and summary['inactive_memory_unchanged']
        assert summary['final_sha256']==sha(folder/'final.pt')
        assert summary['identity']['initial_sha256']==sha(root/'initial.pt') and summary['identity']['source_sha256']==sha(root/'source-sha256.json')
        assert np.array_equal(np.load(folder/'block-order.npy'),np.random.RandomState(seed).permutation(np.arange(1,513)))
        assert oracle['oracle_max_logit_error']<.01 and oracle['parallel_streaming_max_target_ce_error']<.001
        training_rows[f'{arm}-{seed}']={'summary':summary,'oracle':oracle,'initial':json.loads((folder/'initial.json').read_text())}
    for policy in evaluation_policies():
        results[policy]=[]
        for book in manifest['books']:
            folder=root/'results'/policy/book['key']
            if not (folder/'complete.json').exists():missing.append(str(folder));continue
            row=json.loads((folder/'complete.json').read_text());identity=json.loads((folder/'identity.json').read_text());v=np.load(folder/'losses.npy')
            assert v.shape==(PREDICTIONS,) and np.isfinite(v).all() and sha(folder/'losses.npy')==row['loss_sha256']
            assert abs(v.mean()-row['ce'])<1e-9 and abs(v[1024:].mean()-row['post_ce'])<1e-9
            assert identity['book']==book and identity['policy']==policy and identity['prepared_sha256']==sha(root/'prepared.json') and identity['source_sha256']==sha(root/'source-sha256.json')
            if policy not in ['natural','frozen']:assert identity['checkpoint_sha256']==sha(root/'training'/policy/'final.pt')
            results[policy].append({region:float(v[begin:].mean()) for region,begin in [('all',0),('post',1024),('beyond10',10240)]})
    if missing:write(root/'INCOMPLETE.json',{'missing':missing});raise SystemExit(2)
    contrasts={};rng=np.random.RandomState(4011729)
    for arm in ARMS:
        a=np.asarray([[[r[region] for r in results[f'{arm}-{seed}']] for seed in SEEDS] for region in ['all','post','beyond10']])
        contrasts[arm]={}
        for label in ['frozen','natural']:
            ref=np.asarray([r['post'] for r in results[label]]);d=a[1]-ref
            boot=[]
            for _ in range(10000):
                ss=rng.randint(0,len(SEEDS),len(SEEDS));bb=rng.randint(0,BOOKS,BOOKS)
                boot.append(float(d[np.ix_(ss,bb)].mean()))
            contrasts[arm][label]={'mean_ce_delta':float(d.mean()),'ppl_change_percent':100*math.expm1(float(d.mean())),'crossed_seed_book_bootstrap95_ppl_percent':(100*np.expm1(np.percentile(boot,[2.5,97.5]))).tolist(),'per_seed_ce_deltas':d.mean(1).tolist(),'per_book_seed_mean_wins':int((d.mean(0)<0).sum())}
    # Matched arm-to-arm comparisons use the same training seed and book cells.
    for left,right in [('joint','keys'),('joint','values'),('keys','values')]:
        d=np.asarray([[results[f'{left}-{seed}'][b]['post']-results[f'{right}-{seed}'][b]['post'] for b in range(BOOKS)] for seed in SEEDS]);boot=[]
        for _ in range(10000):
            ss=rng.randint(0,len(SEEDS),len(SEEDS));bb=rng.randint(0,BOOKS,BOOKS);boot.append(float(d[np.ix_(ss,bb)].mean()))
        contrasts[left+'-minus-'+right]={'mean_ce_delta':float(d.mean()),'ppl_change_percent':100*math.expm1(float(d.mean())),'crossed_seed_book_bootstrap95_ppl_percent':(100*np.expm1(np.percentile(boot,[2.5,97.5]))).tolist()}
    write(root/'statistics.json',{'training':training_rows,'results':results,'contrasts':contrasts,'scope':'Three training seeds and12 fresh-to-campaign PG19 books. Reset cache/book. Crossed seed/book resampling; limited3seed precision. Multiple comparisons exploratory; no uncorrected family-wise significance claim.'})
    (root/'REPORT.md').write_text('# Matched KV factorial completed\n\nAll132 book-policy outputs verified. See statistics.json. Final256-step checkpoints, not validation-selected. No memory/serving advantage claim.\n')
    print('FACTORIAL_REPORT_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','gate','train','evaluate','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID');verify_sources(a.root);torch.set_num_threads(4)
    if a.mode in ['train','evaluate']:assert a.index is not None
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='gate':gate(a.root)
    elif a.mode=='train':train(a.root,a.index)
    elif a.mode=='evaluate':evaluate(a.root,a.index)
    else:report(a.root)


if __name__=='__main__':main()
