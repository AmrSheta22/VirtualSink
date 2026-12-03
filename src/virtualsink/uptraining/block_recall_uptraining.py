"""Matched LM plus answer-only recall uptraining, with detached long prefill."""
import argparse,json,os,time,math,random,hashlib
from pathlib import Path
import torch
from .block_long import build_model as old_model,verify_files,atomic_json
from .transformed_block_memory import TransformedBlockMemoryLM
from .native import load_native
from .recurrent_data import TokenDocuments
from .train_recurrent import load_checkpoint,token_losses
from .long_retrieval import HEADER,PROSE

ARMS=('matrix_recall','matrix_lm','plain_recall','plain_lm','null_recall','fifo_recall')
CFG=dict(steps=512,seed=20261031,capacity=128,block_size=128,base_lr=1e-5,memory_lr=3e-4,lm_tokens=256,answer_weight=1.,gaps=[64,256,512,1024,2048])

def flags(arm):
    return dict(read_memory=False,read_null=arm!='fifo_recall') if arm in ('null_recall','fifo_recall') else {}

def model_for(training,arm):
    plan,manifest,_=verify_files(training)
    source=arm.split('_')[0] if arm in ('null_recall','fifo_recall') else 'block'
    saved=load_checkpoint(training/'runs'/source/'best.pt')
    assert saved['step']==2048
    assert saved['identity']==dict(arm=source,common=plan['common'],data_sha256=plan['data_manifest_sha256'],sources=plan['source_sha256'])
    torch.manual_seed(CFG['seed'])
    model=(TransformedBlockMemoryLM(load_native(manifest['model_path']),128,128) if arm.startswith('matrix') else old_model(manifest,plan['common'],'cpu'))
    state=saved['model']
    if arm.startswith('matrix'):
        state=dict(state);state['_extra_state']=model.get_extra_state()
        missing,unexpected=model.load_state_dict(state,strict=False)
        assert not unexpected and all(k.endswith(('key_matrix','value_matrix')) for k in missing)
    else:model.load_state_dict(state)
    model.checkpointing=True
    return model,manifest

def recall_case(encode,step):
    rng=random.Random(CFG['seed']+step);key=rng.randrange(1000,9000)
    color=rng.choice(('red','blue','green','yellow','black','white','orange','pink'))
    gap=CFG['gaps'][step%len(CFG['gaps'])]
    fact=encode(HEADER+f'Record: Item {key} has the color')+encode(' '+color)+encode('.\n')
    text='\nUnrelated archive notes follow.\n'
    while len(encode(text))<gap:
        text+=rng.choice(PROSE)+'\n'
        if step%2:text+=f'Record: Item {rng.randrange(9000,9999)} has the color {rng.choice(("red","blue","green","yellow"))}.\n'
    query=encode(f'\nQuestion: What color does item {key} have?\nAnswer:')
    target=encode(' '+color);assert len(target)==1
    return fact+encode(text)[:gap],query,target[0],gap

def answer_loss(model,prefix,query,target,policy):
    device=next(model.parameters()).device;state=None
    with torch.no_grad():
        for start in range(0,len(prefix),256):
            state=model(torch.tensor([prefix[start:start+256]],device=device),state,**policy).state
    out=model(torch.tensor([query],device=device),state.detach(),**policy)
    return torch.nn.functional.cross_entropy(model.base.lm_head(out.hidden[:,-1]),torch.tensor([target],device=device))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--training',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--gate',action='store_true');a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4)
    plan=json.loads((a.root/'plan.json').read_text());assert plan['config']==CFG
    for name,digest in plan['source_sha256'].items():
        assert hashlib.sha256((a.root/'release'/name).read_bytes()).hexdigest()==digest
    model,manifest=model_for(a.training,a.arm);model.cuda().train()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(Path(manifest['model_path'])/'tokenizer.json'));encode=lambda s:tok.encode(s,add_special_tokens=False).ids
    data=TokenDocuments(Path(json.loads((a.training/'plan.json').read_text())['data']),'train',model.base.config.vocab_size)
    groups=model.parameter_groups('full',CFG['base_lr'],CFG['memory_lr'])
    for name,param in model.memory.named_parameters():
        if a.arm=='fifo_recall' or (a.arm=='null_recall' and not name.endswith(('null_weight','null_bias'))):param.requires_grad_(False)
    groups=[dict(g,params=[p for p in g['params'] if p.requires_grad]) for g in groups];groups=[g for g in groups if g['params']]
    opt=torch.optim.AdamW(groups,foreach=False)
    run=a.root/('gate' if a.gate else a.arm);run.mkdir(exist_ok=True)
    identity=dict(arm=a.arm,config=CFG,parent=str(a.training),sources=plan['source_sha256'])
    step=0;cursor=[0,0];total=0
    if (run/'last.pt').exists():
        ck=load_checkpoint(run/'last.pt');assert ck['identity']==identity
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);step=ck['step'];cursor=ck['cursor'];total=ck['lm_predictions'];del ck
    limit=2 if a.gate else CFG['steps'];started=time.monotonic()
    for i in range(step,limit):
        opt.zero_grad(set_to_none=True)
        # All arms see exactly the same corpus positions; reset LM state per example.
        doc,start=cursor;n=min(CFG['lm_tokens'],data.length(doc)-1-start)
        x,y=data.segment(doc,start,n);out=model(x.cuda(),**flags(a.arm));lm=token_losses(model,out.hidden,y.cuda(),8).mean();lm.backward();del out
        prefix,query,target,gap=recall_case(encode,i)
        recall=answer_loss(model,prefix,query,target,flags(a.arm))
        weight=0. if a.arm.endswith('_lm') else CFG['answer_weight']
        (weight*recall).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if a.gate:
            for bank in model.memory:
                for param in (bank.key_matrix,bank.value_matrix):assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0
        opt.step();total+=n;cursor=[doc,start+n] if start+n<data.length(doc)-1 else [doc+1,0]
        row=dict(step=i+1,lm_ce=lm.item(),answer_ce=recall.item(),answer_weight=weight,gap=gap,lm_predictions=total,cursor=cursor,gradient_norm=norm.item(),elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        if not all(math.isfinite(row[k]) for k in ('lm_ce','answer_ce','gradient_norm')):raise FloatingPointError('nonfinite metrics')
        with (run/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        if (i+1)%32==0 or i+1==limit:
            tmp=run/'last.tmp';torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=i+1,cursor=cursor,lm_predictions=total,identity=identity),tmp);tmp.replace(run/'last.pt')
    ck=load_checkpoint(run/'last.pt');assert ck['step']==limit and ck['identity']==identity
    for k,v in model.state_dict().items():
        if isinstance(v,torch.Tensor):assert torch.equal(v.cpu(),ck['model'][k])
    atomic_json(run/'complete.json',dict(status='complete',steps=limit,arm=a.arm,lm_predictions=total,cursor=cursor,checkpoint_roundtrip=True,seconds=time.monotonic()-started))
    print('RECALL_UPTRAINING_COMPLETE',flush=True)
if __name__=='__main__':main()
