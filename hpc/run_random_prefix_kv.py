"""Frozen random-KV streaming on the identical first PG19 book; no optimization."""
import argparse,csv,json,math,os,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from run_prefix_kv import load,sha,write,ASSETS
from random_prefix_initializer import randomize_kv
from virtualsink.uptraining.prefix_kv import install,PrefixKVDecoder

SEEDS=[1729,2718,3141]
REGIONS={'all':(0,None),'before_eviction':(0,1020),'post_eviction':(1024,None),'beyond10windows':(10240,None),'last16k':(-16384,None)}

def metrics(values):
    result={}
    for name,(a,b) in REGIONS.items():
        v=values[a:b];ce=float(v.mean());result[name]={'ce':ce,'ppl':math.exp(ce),'predictions':len(v)}
    return result

def status(folder,phase,**fields):
    write(folder/'status.json',{'phase':phase,'utc':datetime.now(timezone.utc).isoformat(),**fields})

@torch.no_grad()
def oracle(model,ids):
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    from streaming_llm.kv_cache import StartRecentKVCache
    teacher=load();enable_gpt_neox_pos_shift_attention(teacher)
    past=tuple((l.attention.virtual_keys[None].detach().clone(),l.attention.virtual_values[None].detach().clone()) for l in model.gpt_neox.layers)
    cache=StartRecentKVCache(4,1020);decoder=PrefixKVDecoder(model)
    max_logit=0.;max_ce=0.;started=time.monotonic()
    for i,token in enumerate(ids[:1153]):
        ref=teacher(token.reshape(1,1),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True)
        past=cache(ref.past_key_values);actual=decoder.step(token)
        max_logit=max(max_logit,(actual-ref.logits[0,0]).abs().max().item())
        torch.testing.assert_close(actual,ref.logits[0,0],atol=.003,rtol=.0001)
        target=ids[i+1:i+2]
        ce=float(torch.nn.functional.cross_entropy(actual[None],target));other=float(torch.nn.functional.cross_entropy(ref.logits[0],target))
        assert math.isfinite(ce);max_ce=max(max_ce,abs(ce-other));assert max_ce<.003
        assert all(k.shape[2]+4<=1024 for k,v in decoder.cache)
        if (i+1)%256==0:print('ORACLE',i+1,max_logit,max_ce,flush=True)
    return {'predictions':1153,'max_logit_error':max_logit,'max_target_ce_error':max_ce,'elapsed_seconds':time.monotonic()-started,'atol':.003,'rtol':.0001}

@torch.no_grad()
def evaluate(root,index):
    seed=SEEDS[index];folder=root/'results'/('seed'+str(seed));folder.mkdir(exist_ok=False)
    status(folder,'initializing',seed=seed);started=time.monotonic()
    manifest=json.loads((root/'manifest.json').read_text())
    for name,expected in json.loads((root/'source-sha256.json').read_text()).items():assert sha(root/'release'/name)==expected
    fit=Path(manifest['fit_checkpoint']);assert sha(fit)==manifest['fit_checkpoint_sha256']
    for filename,expected in manifest['assets'].items():assert sha(filename)==expected
    original=torch.load(fit,map_location='cpu')
    source={'K':np.stack([p['key'].numpy() for p in original]),'V':np.stack([p['value'].numpy() for p in original])}
    randomized,mappings,checks=randomize_kv(source,seed,16)
    initial=[{'key':torch.from_numpy(randomized['K'][l].copy()),'value':torch.from_numpy(randomized['V'][l].copy())} for l in range(24)]
    torch.save(initial,folder/'initial.pt');np.savez(folder/'coordinate-permutations.npz',**mappings)
    write(folder/'initialization-statistics.json',checks)
    identity={'seed':seed,'manifest_sha256':sha(root/'manifest.json'),'initial_sha256':sha(folder/'initial.pt'),'fit_checkpoint_sha256':manifest['fit_checkpoint_sha256'],'scheme':manifest['scheme'],'training':False,'book':'book000','predictions':manifest['predictions'],'target_ids_sha256':manifest['target_ids_sha256'],'precision':'float32','saved_cache':1024,'virtual_slots':4,'transient_cache':1025}
    write(folder/'identity.json',identity)
    with np.load(ASSETS/'data/pythia28-test.npz') as data:tokens=data['book000'].astype('<i8',copy=True)
    import hashlib
    assert hashlib.sha256(tokens.tobytes()).hexdigest()==manifest['target_ids_sha256'];assert len(tokens)-1==manifest['predictions']
    ids=torch.tensor(tokens,device='cuda');model=load()
    install(model,[(p['key'].cuda(),p['value'].cuda()) for p in initial],1024)
    for parameter in model.parameters():parameter.requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())
    status(folder,'validating',seed=seed)
    validation=oracle(model,ids);write(folder/'validation.json',validation);print('VALIDATION_PASSED',seed,validation,flush=True)
    torch.cuda.empty_cache();decoder=PrefixKVDecoder(model);count=len(tokens)-1
    values=np.empty(count,dtype='<f8');mass=torch.zeros((24,16,4),device='cuda',dtype=torch.float64)
    inference_started=time.monotonic();status(folder,'evaluating',seed=seed,predictions=0,budget=count)
    for i in range(count):
        logits=decoder.step(ids[i]);ce=float(torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]));assert math.isfinite(ce)
        values[i]=ce;mass+=decoder.usage().double()
        if (i+1)%512==0:
            elapsed=time.monotonic()-inference_started;spp=elapsed/(i+1)
            row={'seed':seed,'predictions':i+1,'budget':count,'inference_seconds':elapsed,'seconds_per_prediction':spp,'estimated_remaining_scoring_seconds':spp*(count-i-1),'mean_virtual_attention':float((mass/(i+1)).sum(-1).mean())}
            write(folder/'progress.json',row);print('PROGRESS',json.dumps(row),flush=True)
    np.save(folder/'losses.npy',values)
    row={'seed':seed,'predictions':count,'identity_sha256':sha(folder/'identity.json'),'losses_sha256':sha(folder/'losses.npy'),'metrics':metrics(values),'scoring_seconds':time.monotonic()-inference_started,'oracle_seconds':validation['elapsed_seconds'],'total_seconds':time.monotonic()-started,'mean_virtual_attention':float((mass/count).sum(-1).mean()),'mean_virtual_attention_by_head_slot':(mass/count).cpu().tolist()}
    write(folder/'complete.json',row);status(folder,'completed',seed=seed,predictions=count);print('COMPLETED',seed,row['metrics'],flush=True)

def report(root):
    manifest=json.loads((root/'manifest.json').read_text());result={'manifest':manifest,'baselines':{},'random_seeds':{},'missing':[],'scope':'No-training random coordinate-permutation ablation. Empirical marginals/norms matched; learned coordinate directions/joint geometry are deliberately not preserved. Same first PG19 book, not a new-corpus test.'}
    arrays={};budget=manifest['predictions']
    for name,pin in manifest['baselines'].items():
        folder=Path(pin['folder'])
        for file,expected in pin['files'].items():assert sha(folder/file)==expected
        v=np.load(folder/'losses.npy')[:budget];assert v.shape==(budget,) and np.isfinite(v).all()
        result['baselines'][name]=metrics(v);arrays[name]=v
    assert np.array_equal(arrays['fixed'],arrays['frozen'])
    initial_shas=[]
    for seed in SEEDS:
        folder=root/'results'/('seed'+str(seed))
        if not (folder/'complete.json').exists():result['missing'].append(seed);continue
        c=json.loads((folder/'complete.json').read_text());identity=json.loads((folder/'identity.json').read_text());validation=json.loads((folder/'validation.json').read_text())
        assert identity['manifest_sha256']==sha(root/'manifest.json') and identity['target_ids_sha256']==manifest['target_ids_sha256']
        assert identity['initial_sha256']==sha(folder/'initial.pt') and c['identity_sha256']==sha(folder/'identity.json')
        assert c['losses_sha256']==sha(folder/'losses.npy') and validation['max_target_ce_error']<.003
        v=np.load(folder/'losses.npy');assert v.shape==(budget,) and np.isfinite(v).all()
        measured=metrics(v)
        for region in REGIONS:assert abs(measured[region]['ce']-c['metrics'][region]['ce'])<1e-12
        result['random_seeds'][str(seed)]=c;initial_shas.append(identity['initial_sha256'])
    assert len(set(initial_shas))==len(initial_shas)
    if result['missing']:
        write(root/'INCOMPLETE.json',result);raise SystemExit(2)
    result['random_aggregate']={}
    for region in REGIONS:
        ces=[result['random_seeds'][str(s)]['metrics'][region]['ce'] for s in SEEDS]
        ppls=[math.exp(c) for c in ces]
        result['random_aggregate'][region]={'mean_seed_ce':float(np.mean(ces)),'exp_mean_seed_ce':math.exp(float(np.mean(ces))),'min_seed_ppl':min(ppls),'max_seed_ppl':max(ppls)}
    write(root/'statistics.json',result)
    lines=['# Random virtual KV on the same first PG19 book','',result['scope'],'','All entries score exactly '+str(budget)+' identical next-token targets. No model parameters were optimized.','',
           '| Method | Before eviction PPL | Post-eviction PPL | Beyond10 windows PPL | Last16k PPL |','|---|---:|---:|---:|---:|']
    rows={**result['baselines'],**{'random seed'+str(seed):result['random_seeds'][str(seed)]['metrics'] for seed in SEEDS}}
    for name,row in rows.items():lines.append('| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |'.format(name,*[row[k]['ppl'] for k in ['before_eviction','post_eviction','beyond10windows','last16k']]))
    lines+=['','Before=first1020 targets; post=zero-based1024 onward; beyond10windows=10240 onward. Three random seeds measure initialization variability only; this is one previously inspected book. Trained baseline, where shown, is the original saved trained KV, not new training.','',
            'Randomization independently permutes K and V coordinates per layer/head, using one mapping shared across all four slots. Keys are permuted separately within16 rotary and48 non-rotary coordinates. Exact per-vector coordinate multisets, norms, moments and raw slot similarities are preserved. Learned directional alignment and K/V joint geometry are not preserved. Initial values are nonzero; RoPE positions0-3 and cache budget remain unchanged.','',
            'Only training-prefix KV determines random initialization; no test-prefix vectors or test losses are used for fitting or seed selection.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'random_aggregate':result['random_aggregate'],'baselines':result['baselines']}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['evaluate','report']);parser.add_argument('--root',type=Path,required=True);a=parser.parse_args()
    if a.mode=='report':report(a.root)
    else:
        index=int(os.environ['SLURM_ARRAY_TASK_ID'])
        try:evaluate(a.root,index)
        except Exception:
            folder=a.root/'results'/('seed'+str(SEEDS[index]));folder.mkdir(exist_ok=True)
            write(folder/'FAILED.json',{'error':traceback.format_exc(),'utc':datetime.now(timezone.utc).isoformat()});status(folder,'failed',seed=SEEDS[index]);raise
