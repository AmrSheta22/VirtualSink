"""Four versus one attention-weighted frozen-backbone full-KV initializers."""
import argparse,gc,json,math,os,subprocess,sys,time,types
from pathlib import Path
import numpy as np
import torch
import run_kv_slots as slots
from weighted_prefix_initialization import weights_from_totals,collapse


def cases():
    return [dict(seed=s,arm='joint',value_rate=1e-3,condition='books',blocks=2048,steps=1024,label=f'books-1024-{s}') for s in [1729,1730]]


def bind():
    slots.bind();slots.cases=cases;slots.experiment.cases=cases
    slots.experiment.reproduction=lambda r,i:None


def verify(root):
    slots.factorial.verify_sources(root);torch.set_num_threads(4);bind()
    from kv_storage_guard import require_space
    require_space(root)


def prepare(root):
    from tokenizers import Tokenizer
    parent=Path(json.loads((root/'design.json').read_text())['data_parent']);m=json.loads((parent/'prepared.json').read_text())
    assert '1228.txt' not in json.dumps(m['training_sources'])
    for name,digest in m['assets'].items():assert slots.base.sha(name)==digest,name
    rows=[]
    for case in cases():
        source=next(x for x in m['cases'] if x['case']['label']==case['label'])
        rows.append({**source,'case':case})
    model=m['model'];tokenizer=Tokenizer.from_file(str(Path(model['path'])/'tokenizer.json'))
    text=(root/'data/science-book.txt').read_bytes();provenance=json.loads((root/'book-provenance.json').read_text());assert slots.base.sha(root/'data/science-book.txt')==provenance['body_sha256']
    ids=np.asarray(tokenizer.encode(text.decode()).ids,dtype='<i8');assert len(ids)>8192;np.save(root/'data/science-book.npy',ids[:8193])
    science={'key':'darwin-origin','domain':'science-book','source':provenance['retrieved_from'],'text_sha256':provenance['body_sha256'],'path':str(root/'data/science-book.npy'),'token_sha256':slots.base.sha(root/'data/science-book.npy'),'predictions':8192}
    books=[]
    for domain,count,n in [('books',4,8192),('science',4,2040)]:
        for old in [b for b in m['books']['test'] if b['domain']==domain][:count]:
            tokens=np.load(old['path']);assert slots.base.sha(old['path'])==old['token_sha256'];path=root/'data'/f"test-{old['key']}.npy";np.save(path,tokens[:n+1]);books.append({**old,'path':str(path),'token_sha256':slots.base.sha(path),'predictions':n})
    books.append(science);assets=dict(m['assets'])
    for p in (root/'data').glob('*.npy'):assets[str(p)]=slots.base.sha(p)
    assets[str(root/'data/science-book.txt')]=provenance['body_sha256']
    data={'assets':assets,'model':model,'cases':rows,'books':{'test':books},'calibration':{'source':'first2048PG19TRAINtokens,anchorblock0excludedfromoptimizer','window_saved':1023,'attention_including_current':1024,'queries_used':[4,2048],'normalization':'perlayer/perhead sum of attention to original four tokens, then normalized across those four. Queries after eviction contribute zero.','rawKV_average_before_RoPE':True},'science_provenance':provenance}
    slots.base.write(root/'prepared.json',data);print('DATA_PREPARED',len(books),'evaluation documents; same4.2Mtrainingtokens/seed',flush=True)


@torch.no_grad()
def initialize(root):
    meta=json.loads((root/'prepared.json').read_text());source=np.memmap(meta['cases'][0]['train_path'],dtype='<i8',mode='r');ids=torch.tensor(source[:2048].copy(),device='cuda');model=slots.base.load()
    from virtualsink.uptraining.neox_streaming import NeoXDecoder
    decoder=NeoXDecoder(model,1023,0,True);totals=torch.zeros((len(model.gpt_neox.layers),model.config.num_attention_heads,4),dtype=torch.float64,device='cuda');original=[];captured=None
    for index,layer in enumerate(model.gpt_neox.layers):
        attention=layer.attention;old=attention._attn;original.append(old)
        def make(index,old):
            def measured(self,q,k,v,attention_mask=None,head_mask=None):
                out,w=old(q,k,v,attention_mask=attention_mask,head_mask=head_mask)
                pos=decoder.position;left=pos-k.shape[2]+1
                if pos>=4:
                    for first in range(4):
                        if left<=first<=pos:totals[index,:,first].add_(w[0,:,0,first-left].double())
                return out,w
            return measured
        attention._attn=types.MethodType(make(index,old),attention)
    try:
        for i,token in enumerate(ids):
            logits=decoder.step(token);assert torch.isfinite(logits).all()
            if i==3:captured=[{'key':k[0].detach().cpu().clone(),'value':v[0].detach().cpu().clone()} for k,v in decoder.cache]
            if (i+1)%256==0:print('SWA_CALIBRATION',i+1,flush=True)
    finally:
        for layer,old in zip(model.gpt_neox.layers,original):layer.attention._attn=old
    weights=weights_from_totals(totals.cpu());one=collapse(captured,weights)
    for count,pairs in [(4,captured),(1,one)]:
        r=root/f'slots{count}';torch.save(pairs,r/'initial.pt');arm={**meta,'initial_sha256':slots.base.sha(r/'initial.pt'),'design_sha256':slots.base.sha(r/'design.json'),'short_book_reproduction_references':{}}
        slots.base.write(r/'prepared.json',arm)
        slots.base.write(r/'initializer.json',{'slots':count,'parameters':49152*count,'token_ids':ids[:4].cpu().tolist(),'sha256':slots.base.sha(r/'initial.pt'),'method':'sequential actual first-four rawKV' if count==4 else 'perlayer/head SWA attention-weighted rawK/rawV convexmean, RoPEposition0','attention_weights':weights.tolist(),'attention_percentage_per_original_token':(100*totals.cpu()/2044).tolist()})
    slots.base.write(root/'weighting.json',{'weights':weights.tolist(),'totals':totals.cpu().tolist(),'total_query_count':2044,'calibration_token_sha256':__import__('hashlib').sha256(ids.cpu().numpy().tobytes()).hexdigest(),'token_ids':ids[:4].cpu().tolist(),'source':'training-only PG19block0; no evaluation text used'})
    del model,decoder,ids;gc.collect();torch.cuda.empty_cache();print('BOTH_INITIALIZERS_SAVED',flush=True)


def gate(root,count):
    r=root/f'slots{count}';model,selected=slots.setup(r,'joint');before=slots.base.memory_state(model);digest=slots.factorial.backbone_hash(model);model.gradient_checkpointing_enable();model.enable_input_require_grads();model.train()
    opt=torch.optim.AdamW(selected,lr=1e-4,weight_decay=0.,foreach=False);data=np.memmap(json.loads((r/'prepared.json').read_text())['cases'][0]['train_path'],dtype='<i8',mode='r');loss=slots.base.language_loss(model,torch.tensor(data[2048:4096].copy(),device='cuda')[None]);assert torch.isfinite(loss);loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in selected);opt.step();after=slots.base.memory_state(model);assert slots.factorial.backbone_hash(model)==digest
    assert all(any(not torch.equal(v,before[n]) for n,v in after.items() if n.endswith('.virtual_'+k)) for k in ['keys','values'])
    del model,opt,selected,loss,data;gc.collect();torch.cuda.empty_cache();oracle=slots.oracle(r);slots.base.write(r/'validation.json',{**oracle,'source_sha256':slots.base.sha(root/'source-sha256.json'),'discarded_probe_updated_both_components':True,'backbone_unchanged':True});print('ARM_GATE_PASSED',count,flush=True)


def policies():return ['natural','frozen4','frozen1']+[f's{count}-{s}' for count in [4,1] for s in [1729,1730]]


def eligible(root,policy):
    if policy in ['natural','frozen4','frozen1']:return True
    count,seed=map(int,policy[1:].split('-'));p=root/f'slots{count}'/'training'/f'books-1024-{seed}'
    if (p/'summary.json').exists():
        s=json.loads((p/'summary.json').read_text());q=json.loads((p/'oracle.json').read_text());assert q['cached_oracle_passed'] and slots.base.sha(p/'final.pt')==s['final_sha256'];return True
    if (p/'DIVERGED.json').exists():return False
    failures=[json.loads(f.read_text()) for f in (p/'qualification-attempts').glob('*.json')]
    if failures and (p/'final.pt').exists():
        h=slots.base.sha(p/'final.pt');matched=[x for x in failures if x.get('checkpoint_sha256')==h and x['status']=='failed'];assert matched
        assert all('Tensor-likes are not close' in x.get('error','') or 'Nonfinite' in x.get('error','') for x in matched),'Execution error during qualification needs recovery, not exclusion'
        return False
    raise FileNotFoundError(f'Unexplained missing completed/qualified training outcome: {p}')


@torch.no_grad()
def cell(root,policy,index):
    meta=json.loads((root/'prepared.json').read_text());book=meta['books']['test'][index];p=root/'results'/policy/book['key']
    if not eligible(root,policy):return
    if (p/'complete.json').exists():checked(root,policy,index);return
    if policy=='natural':model=slots.base.load();decoder=slots.NeoXDecoder(model,1024,4,True);count=4;checkpoint=None;qualification=None
    else:
        count=int(policy[6:]) if policy.startswith('frozen') else int(policy[1:].split('-')[0]);model,_=slots.setup(root/f'slots{count}');checkpoint=None;qualification=None
        if not policy.startswith('frozen'):
            seed=int(policy.split('-')[1]);training=root/f'slots{count}'/'training'/f'books-1024-{seed}';state=torch.load(training/'final.pt',map_location='cpu');model.load_state_dict(state,strict=False);checkpoint=slots.base.sha(training/'final.pt');qualification=json.loads((training/'oracle.json').read_text())
        decoder=slots.PrefixKVDecoder(model)
    p.mkdir(parents=True,exist_ok=False);ids=torch.tensor(np.load(book['path']),device='cuda');v=np.empty(book['predictions'],dtype='<f8');start=time.monotonic()
    slots.base.write(p/'identity.json',{'policy':policy,'book':book,'model':meta['model'],'slots':count,'cache_saved':1024,'cache_transient':1025,'recent':1024-count,'positions':f'prefix0..{count-1}/cache-relative recent and query','source_sha256':slots.base.sha(root/'source-sha256.json'),'prepared_sha256':slots.base.sha(root/'prepared.json'),'initial_sha256':None if policy=='natural' else slots.base.sha(root/f'slots{count}'/'initial.pt'),'checkpoint_sha256':checkpoint,'qualification':qualification,'cache_reset':True})
    for i,token in enumerate(ids[:-1]):
        logits=decoder.step(token);assert torch.isfinite(logits).all();v[i]=torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]).item();assert math.isfinite(v[i])
        if (i+1)%512==0:slots.base.write(p/'progress.json',{'predictions':i+1,'budget':len(v),'elapsed_seconds':time.monotonic()-start});print('SCORED',policy,book['key'],i+1,flush=True)
    np.save(p/'losses.npy',v);slots.base.write(p/'complete.json',{'predictions':len(v),'ce':float(v.mean()),'post_ce':float(v[1024:].mean()),'loss_sha256':slots.base.sha(p/'losses.npy'),'elapsed_seconds':time.monotonic()-start})


def checked(root,policy,index):
    b=json.loads((root/'prepared.json').read_text())['books']['test'][index];p=root/'results'/policy/b['key'];i=json.loads((p/'identity.json').read_text());c=json.loads((p/'complete.json').read_text());v=np.load(p/'losses.npy')
    assert i['policy']==policy and i['book']==b and i['source_sha256']==slots.base.sha(root/'source-sha256.json') and i['prepared_sha256']==slots.base.sha(root/'prepared.json') and eligible(root,policy)
    assert v.shape==(b['predictions'],) and np.isfinite(v).all() and slots.base.sha(p/'losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-10
    return v


def report(root):
    meta=json.loads((root/'prepared.json').read_text());out={'outcomes':{},'results':{},'non_estimable':[],'scope':'Two paired seeds, sequential first-four rawKV vs attention-weighted single rawKV; totalcache equal, slot/parameter/recent counts differ; same4.2Mbookstokens and objective; exploratory reused docs + one sciencebook.'}
    for count in [4,1]:
        for seed in [1729,1730]:
            p=root/f'slots{count}'/'training'/f'books-1024-{seed}';policy=f's{count}-{seed}';ok=eligible(root,policy);out['outcomes'][policy]={'qualified':ok,'records':{n:json.loads((p/n).read_text()) for n in ['summary.json','oracle.json','DIVERGED.json'] if (p/n).exists()},'failed_attempts':[json.loads(f.read_text()) for f in (p/'qualification-attempts').glob('*.json')]}
            if not ok:out['non_estimable'].append(policy)
    for policy in policies():
        if not eligible(root,policy):continue
        out['results'][policy]={b['key']:{name:float(checked(root,policy,j)[s].mean()) for name,s in [('all',slice(None)),('startup',slice(0,1020)),('post',slice(1024,None))]} for j,b in enumerate(meta['books']['test'])}
    slots.base.write(root/'statistics.json',out);print('ALL_AVAILABLE_ENDPOINTS_COMPLETE; qualification flags retained',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','initialize','gate','train','worker','cell','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--slots',type=int,choices=[1,4]);p.add_argument('--index',type=int);p.add_argument('--slot',type=int);p.add_argument('--policy');a=p.parse_args();assert os.environ.get('SLURM_JOB_ID');verify(a.root)
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='initialize':initialize(a.root)
    elif a.mode=='gate':gate(a.root,a.slots)
    elif a.mode=='train':
        r=a.root/f'slots{a.slots}';assert json.loads((r/'validation.json').read_text())['cached_oracle_passed']
        slots.experiment.train(r,a.index)
    elif a.mode=='worker':
        index=2*int(os.environ['SLURM_ARRAY_TASK_ID'])+a.slot
        if index>=len(json.loads((a.root/'prepared.json').read_text())['books']['test']):return
        for policy in policies():
            if eligible(a.root,policy):subprocess.run([sys.executable,__file__,'cell','--root',str(a.root),'--policy',policy,'--index',str(index)],check=True)
    elif a.mode=='cell':cell(a.root,a.policy,a.index)
    else:report(a.root)


if __name__=='__main__':main()
