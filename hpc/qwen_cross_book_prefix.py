"""Inference-only, same-target first-four-token KV swap. No scientific edits."""
import argparse,hashlib,json,math,os,subprocess,sys,time
from pathlib import Path


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)


def donor_indices(prefixes,target_count=4,donor_count=3):
    """Length/order/token-identity selection only; no loss-based donor search."""
    used={tuple(x) for x in prefixes[:target_count]};chosen=[]
    for i,tokens in enumerate(prefixes[target_count:],start=target_count):
        if tuple(tokens) not in used:
            chosen.append(i);used.add(tuple(tokens))
        if len(chosen)==donor_count:return chosen
    raise ValueError('Not enough distinct eligible donor prefixes')


def region_slices():return {'all':slice(None),'startup':slice(0,1020),'transition':slice(1020,1024),'post':slice(1024,None),'tail1024':slice(-1024,None)}


def modules(root):
    p=json.loads((root/'plan.json').read_text());parent=Path(p['parent'])
    sys.path[:0]=[str(parent),str(parent/'release/hpc'),str(parent/'release/src'),str(parent/'upstream')]
    import run_qwen_full_kv_transfer as m
    m.verify_sources(parent);assert sha(parent/'source-sha256.json')==p['scientific_source_sha256']
    assert sha(parent/'data-manifest.json')==p['data_manifest_sha256']
    assert sha(__file__)==p['runner_sha256'];m.torch.set_num_threads(4)
    m.torch.manual_seed(1729);m.np.random.seed(1729);m.torch.use_deterministic_algorithms(True)
    m.torch.backends.cuda.matmul.allow_tf32=False;m.torch.backends.cudnn.benchmark=False;m.torch.backends.cudnn.deterministic=True
    return m,parent,p


def tokens(m,doc):
    p=doc['tokens']['qwen'];assert sha(p['path'])==p['sha256'];return m.np.load(p['path'])


def prefix_hash(pairs):
    h=hashlib.sha256()
    for pair in pairs:
        for tensor in pair:h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def prepare(root):
    m,parent,p=modules(root);assert not (root/'prepared.json').exists()
    manifest=m.manifest(parent);assert p['model']==manifest['models']['qwen']
    for index,doc in enumerate(p['targets']):
        reference=m.checked(parent,'test','natural',index)
        assert doc==manifest['pg19'][index] and len(reference)>=p['predictions']
        assert tokens(m,doc)[:4].astype(int).tolist()==p['target_prefix_ids'][index]
        folder=root/'references'/doc['key'];folder.mkdir(parents=True)
        m.np.save(folder/'losses.npy',reference[:p['predictions']]);write(folder/'identity.json',{'book':doc,'original_source':str(parent/'qwen/results/test/natural'/doc['key']),'source_loss_sha256':m.sha(parent/'qwen/results/test/natural'/doc['key']/'losses.npy'),'local_loss_sha256':sha(folder/'losses.npy')})
    for doc,want in zip(p['donors'],p['donor_prefix_ids']):assert tokens(m,doc)[:4].astype(int).tolist()==want
    write(root/'prepared.json',{'plan_sha256':sha(root/'plan.json'),'reference_cells_verified':4,'no_training':True})
    print('PREPARED four targets, three distinct foreign prefixes',flush=True)


def gate(root):
    m,parent,p=modules(root);torch=m.torch
    from virtualsink.uptraining.qwen_full_kv import install,Decoder,DeltaReference
    from virtualsink.uptraining.frozen_window_sinks import capture_prefix
    from run_streaming_replication import QwenDecoder
    model=m.base(parent);ids=torch.tensor(tokens(m,p['targets'][0])[:1158],device='cuda')
    # Same-content raw KV after actual four-token priming must reproduce retained prefix.
    own=capture_prefix(model,ids[:4]);natural=QwenDecoder(model,1024,4,True)
    same_other=capture_prefix(model,torch.tensor(tokens(m,p['same_token_other_book'])[:4].copy(),device='cuda'))
    assert prefix_hash(own)==prefix_hash(same_other)
    print('SAME_TOKENS_OTHER_BOOK_EXACT_KV_MATCH',p['same_token_other_book']['key'],flush=True)
    for token in ids[:4]:natural.step(token)
    install(model,own,1024,'frozen');decoder=Decoder(model);maximum=0.
    for i in range(4,len(ids)-1):
        a=decoder.step(ids[i]);b=natural.step(ids[i]);err=m.finite_errors(a,b,ids[i+1:i+2])[2];maximum=max(maximum,err);assert err<.003
    independent=[]
    for donor in p['donors']:
        pairs=capture_prefix(model,torch.tensor(tokens(m,donor)[:4].copy(),device='cuda'))
        install(model,pairs,1024,'frozen');a=Decoder(model);b=DeltaReference(model,pairs);max_logit=max_ce=0.
        # Both start after four protected tokens, on the exact same target continuation.
        for i in range(4,1157):
            actual=a.step(ids[i]);expected=b.step(ids[i]);errors=m.finite_errors(actual,expected,ids[i+1:i+2]);max_logit=max(max_logit,errors[0]);max_ce=max(max_ce,errors[2]);torch.testing.assert_close(actual,expected,atol=.003,rtol=.0001)
        independent.append({'donor':donor['key'],'predictions':1153,'max_logit_error':max_logit,'max_target_ce_error':max_ce})
        print('GATE_DONOR',donor['key'],max_logit,flush=True)
    write(root/'validation.json',{'same_tokens_other_book_kv_bitwise_equal':True,'same_content_retained_prefix_max_ce':maximum,'same_content_gate_passed':True,'independent_delta_gates':independent,'strict_atol':.003,'strict_rtol':.0001,'all_finite':True,'plan_sha256':sha(root/'plan.json')})
    print('GATES_PASSED',flush=True)


def cell(root,index):
    m,parent,p=modules(root);torch=m.torch;case=p['cases'][index];doc=p['targets'][case['target']];folder=root/'results'/case['policy']/doc['key']
    assert json.loads((root/'validation.json').read_text())['same_content_gate_passed']
    if (folder/'complete.json').exists():check(root,index,m.np);return
    folder.mkdir(parents=True,exist_ok=False);model=m.base(parent)
    for param in model.parameters():param.requires_grad_(False)
    ids=torch.tensor(tokens(m,doc)[:p['predictions']+1].copy(),device='cuda');reference=m.np.load(root/'references'/doc['key']/'losses.npy');losses=m.np.empty(p['predictions'],dtype='<f8');pairs=None
    from run_streaming_replication import QwenDecoder
    if case['policy']=='fifo':decoder=QwenDecoder(model,1024,0,True);start_index=0;source=None
    else:
        from virtualsink.uptraining.frozen_window_sinks import capture_prefix
        from virtualsink.uptraining.qwen_full_kv import install,Decoder
        source=doc if case['policy']=='own' else p['donors'][case['donor']]
        pairs=capture_prefix(model,torch.tensor(tokens(m,source)[:4].copy(),device='cuda'));before=prefix_hash(pairs)
        install(model,pairs,1024,'frozen');decoder=Decoder(model);start_index=4;losses[:4]=reference[:4]
    write(folder/'identity.json',{'case':case,'book':doc,'prefix_source':source,'prefix_token_ids':tokens(m,source)[:4].astype(int).tolist() if source else [],'model':p['model'],'plan_sha256':sha(root/'plan.json'),'source_sha256':p['scientific_source_sha256'],'target_token_sha256':doc['tokens']['qwen']['sha256'],'cache_saved':1024,'cache_transient':1025,'positional_policy':'four protected RoPE0..3/rebased recent for own/donors; cache-relative recent-only for FIFO','swap_after_four_tokens':case['policy']!='fifo','first_four_prediction_losses':'shared natural baseline for own/donors; measured FIFO','no_training':True,'prefix_tensor_sha256':before if pairs else None})
    start=time.monotonic()
    with torch.no_grad():
        for i in range(start_index,p['predictions']):
            logits=decoder.step(ids[i]);assert torch.isfinite(logits).all();losses[i]=torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]).item();assert math.isfinite(losses[i])
            if (i+1)%512==0:write(folder/'progress.json',{'predictions':i+1,'budget':p['predictions'],'elapsed_seconds':time.monotonic()-start});print('SCORED',case['policy'],doc['key'],i+1,flush=True)
    if pairs:
        current=[(l.self_attn.virtual_keys,l.self_attn.virtual_values) for l in model.model.layers];assert prefix_hash(current)==before
    same_error=float(m.np.max(m.np.abs(losses-reference))) if case['policy']=='own' else None
    if same_error is not None:assert same_error<.003
    m.np.save(folder/'losses.npy',losses);write(folder/'complete.json',{'predictions':len(losses),'loss_sha256':sha(folder/'losses.npy'),'ce':float(losses.mean()),'post_ce':float(losses[1024:].mean()),'same_content_vs_natural_max_ce':same_error,'prefix_unchanged':True,'elapsed_seconds':time.monotonic()-start})


def check(root,index,np):
    p=json.loads((root/'plan.json').read_text());case=p['cases'][index];doc=p['targets'][case['target']];folder=root/'results'/case['policy']/doc['key'];i=json.loads((folder/'identity.json').read_text());c=json.loads((folder/'complete.json').read_text());v=np.load(folder/'losses.npy')
    assert i['case']==case and i['book']==doc and i['plan_sha256']==sha(root/'plan.json') and i['target_token_sha256']==doc['tokens']['qwen']['sha256']
    assert v.shape==(p['predictions'],) and np.isfinite(v).all() and sha(folder/'losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-12 and abs(v[1024:].mean()-c['post_ce'])<1e-12 and c['prefix_unchanged']
    return v


def report(root):
    import numpy as np
    p=json.loads((root/'plan.json').read_text());values={};result={'plan_sha256':sha(root/'plan.json'),'per_case':{},'contrasts':{},'scope':'Four reused target books, three prespecified foreign book prefixes, one model. Frozen inference only; exploratory, no token-independent replication or best-donor selection.'}
    for index,case in enumerate(p['cases']):
        book=p['targets'][case['target']]['key'];values[case['policy'],book]=check(root,index,np)
    for book in [d['key'] for d in p['targets']]:values['natural',book]=np.load(root/'references'/book/'losses.npy')
    for (policy,book),v in values.items():result['per_case'][policy+'/'+book]={r:{'ce':float(v[s].mean()),'ppl':float(np.exp(v[s].mean()))} for r,s in region_slices().items()}
    for control in ['natural','fifo']:
        for region,s in region_slices().items():
            matrix=np.array([[values[f'donor{k}',d['key']][s].mean()-values[control,d['key']][s].mean() for d in p['targets']] for k in range(3)])
            result['contrasts'][control+'/'+region]={'mean_delta_ce':float(matrix.mean()),'ppl_percent':float(100*np.expm1(matrix.mean())),'per_donor_ppl_percent':(100*np.expm1(matrix.mean(1))).tolist(),'per_target_ppl_percent':(100*np.expm1(matrix.mean(0))).tolist(),'pair_wins':int((matrix<0).sum()),'pairs':int(matrix.size),'matrix_ce':matrix.tolist()}
    write(root/'statistics.json',result);print('COMPLETE all20 finite matched cells',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['all','prepare','gate','cell','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args();assert os.environ.get('SLURM_JOB_ID')
    if a.mode=='all':
        for mode in ['prepare','gate']:
            subprocess.run([sys.executable,__file__,mode,'--root',str(a.root)],check=True)
        plan=json.loads((a.root/'plan.json').read_text())
        for index in range(len(plan['cases'])):subprocess.run([sys.executable,__file__,'cell','--root',str(a.root),'--index',str(index)],check=True)
        subprocess.run([sys.executable,__file__,'report','--root',str(a.root)],check=True)
    elif a.mode=='prepare':prepare(a.root)
    elif a.mode=='gate':gate(a.root)
    elif a.mode=='cell':cell(a.root,a.index)
    else:report(a.root)


if __name__=='__main__':main()
