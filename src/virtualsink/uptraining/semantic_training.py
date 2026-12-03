"""Frozen-reader semantic writing, streaming retention, then competence-gated joint uptraining."""
import argparse,hashlib,json,math,os,time,random
from pathlib import Path
import torch
from .semantic_memory import SemanticMemoryLM
from .semantic_facts import episode
from .block_long import verify_files,atomic_json,backbone_digest
from .native import load_native
from .qwen import disable_sinks
from .train_recurrent import load_checkpoint,token_losses
from .recurrent_data import TokenDocuments

CONFIG=dict(seed=20261031,slots_per_block=3,capacity=128,stage_steps=128,stages=['fact_writing','paraphrase','streaming','joint'],memory_lr=3e-4,base_lr=1e-5,joint_accuracy_min=.5,joint_memory_advantage_min=.1)

def build(training):
    p,m,_=verify_files(training);torch.manual_seed(CONFIG['seed'])
    model=SemanticMemoryLM(load_native(m['model_path']))
    saved=load_checkpoint(training/'runs/block/best.pt')
    assert saved['step']==2048 and saved['identity']==dict(arm='block',common=p['common'],data_sha256=p['data_manifest_sha256'],sources=p['source_sha256'])
    state=dict(saved['model']);state['_extra_state']=model.get_extra_state()
    missing,unexpected=model.load_state_dict(state,strict=False)
    assert not unexpected and missing and all(x.startswith('writers.') for x in missing)
    disable_sinks(model.base)
    return model,m

def tokens(encode,text,device):return torch.tensor([encode(text)],dtype=torch.long,device=device)

def write_episode(model,encode,item,learned):
    ids=encode(item['source']);device=next(model.parameters()).device
    return [model.write(model.features(torch.tensor([ids[i:i+128]],device=device)),learned) for i in range(0,len(ids),128)]

def memory_for(model,encode,item,learned,count=0,index=0):
    blocks=write_episode(model,encode,item,learned)
    # Distractors differ in names and facts, never carry the target person's names.
    insertion=index%(count+1)
    for j in range(count):
        distractor_index=10000+index*19+j
        other=episode('train',distractor_index,paraphrase=j%3)
        while set(other['people'])&set(item['people']):
            distractor_index+=1;other=episode('train',distractor_index,paraphrase=j%3)
        extra=write_episode(model,encode,other,learned)
        if j<insertion:blocks=extra+blocks
        else:blocks+=extra
    return model.query_state(blocks)

def qa_prompt(q):return 'Answer using the stored facts.\nQuestion: '+q+'\nAnswer:'

def nll(model,encode,prompt,answer,state=None,disabled=False,source=None):
    device=next(model.parameters()).device;q=encode(prompt);a=encode(' '+answer)
    ids=q+a[:-1]
    if source is None:
        if len(ids)>model.capacity:raise ValueError('query/answer exceeds query budget')
        out=model(torch.tensor([ids],device=device),state,read_memory=not disabled)
        hidden=out.hidden[:,len(q)-1:]
    else:
        prefix=encode(source+'\n');allids=prefix+ids
        hidden=model.base.model(torch.tensor([allids],device=device)).last_hidden_state[:,len(prefix)+len(q)-1:]
    return token_losses(model,hidden,torch.tensor([a],device=device),8).mean()

@torch.no_grad()
def assess(model,encode,learned,split='validation',count=0,examples=4):
    was=model.training;model.eval();correct={p:0 for p in ('memory','disabled','full_source')};n=0;records=[]
    try:
        for case in range(examples*2):
            i=case//2
            item=episode(split,i,paraphrase=3,swap=bool(case%2));state=memory_for(model,encode,item,learned,count,i)
            for relation in range(3):
                q=item['questions'][(i%2)*3+relation];prompt=qa_prompt(q['question'])
                for policy in correct:
                    scores=[nll(model,encode,prompt,a,state,disabled=policy=='disabled',source=item['source'] if policy=='full_source' else None).item() for a in q['candidates']]
                    if not all(math.isfinite(x) for x in scores):raise FloatingPointError('nonfinite eval')
                    predicted=q['candidates'][min(range(4),key=lambda x:scores[x])]
                    correct[policy]+=predicted==q['answer']
                    records.append(dict(document=i,counterfactual=bool(case%2),person=q['person'],relation=q['relation'],question=q['question'],answer=q['answer'],policy=policy,prediction=predicted,candidates=q['candidates'],candidate_nll=scores))
                n+=1
        return dict(split=split,distractor_documents=count,questions=n,accuracy={p:v/n for p,v in correct.items()},correct=correct,chance=.25,records=records)
    finally:model.train(was)


@torch.no_grad()
def language_report(model,data_dir):
    was=model.training;model.eval()
    data=TokenDocuments(data_dir,'validation',model.base.config.vocab_size)
    x,y=data.segment(4,0,min(512,data.length(4)-1));x=x.cuda();y=y.cuda()
    loss=token_losses(model,model.base.model(x).last_hidden_state,y,8).mean().item()
    model.train(was)
    return dict(document=4,start=0,predictions=y.numel(),ce=loss,target_sha256=hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest(),kind='same-region base LM diagnostic without virtual reads')

def checkpoint(path,model,opt,step,identity,joint):
    temp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,identity=identity,joint=joint),temp);temp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--training',type=Path,required=True);p.add_argument('--arm',choices=('learned','mean'),required=True);p.add_argument('--gate',action='store_true');p.add_argument('--evaluate',action='store_true');p.add_argument('--eval-joint',action='store_true');a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4)
    plan=json.loads((a.root/'plan.json').read_text());assert plan['config']==CONFIG
    for name,digest in plan['source_sha256'].items():assert hashlib.sha256((a.root/'release'/name).read_bytes()).hexdigest()==digest
    model,manifest=build(a.training);model.cuda();learned=a.arm=='learned';model.configure_training(learned)
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(Path(manifest['model_path'])/'tokenizer.json'));encode=lambda x:tok.encode(x,add_special_tokens=False).ids
    run=a.root/('gate' if a.gate else a.arm);run.mkdir(exist_ok=True)
    identity=dict(config=CONFIG,arm=a.arm,parent=str(a.training),sources=plan['source_sha256'])
    if a.evaluate or a.eval_joint:
        done=json.loads((run/'complete.json').read_text());assert done['status']=='complete'
        if a.eval_joint and not done['joint']:
            atomic_json(run/'joint-test-complete.json',dict(status='skipped',reason='frozen-memory competence gate not passed'));return
        selected=run/('last.pt' if a.eval_joint or not done['joint'] else 'frozen.pt')
        saved=load_checkpoint(selected);assert saved['identity']==identity;model.load_state_dict(saved['model']);del saved
        label='joint-test' if a.eval_joint else 'test'
        results=[]
        for count in (0,3,15,63,127):
            result=assess(model,encode,learned,'test',count,examples=16);results.append(result);atomic_json(run/(label+'-progress.json'),results);print(json.dumps(result),flush=True)
        atomic_json(run/(label+'-complete.json'),dict(status='complete',checkpoint=str(selected),reports=results,peak_allocated_bytes=torch.cuda.max_memory_allocated(),identity=identity));return
    model.train();opt=torch.optim.AdamW(model.configure_training(learned),foreach=False);step=0;joint=False
    if (run/'last.pt').exists():
        if a.eval_joint and not done['joint']:
            atomic_json(run/'joint-test-complete.json',dict(status='skipped',reason='frozen-memory competence gate not passed'));return
        selected=run/('last.pt' if a.eval_joint or not done['joint'] else 'frozen.pt')
        saved=load_checkpoint(selected);assert saved['identity']==identity;model.load_state_dict(saved['model']);del saved
        label='joint-test' if a.eval_joint else 'test';step=saved['step'];joint=saved['joint']
        opt=torch.optim.AdamW(model.configure_training(learned,joint),foreach=False);opt.load_state_dict(saved['optimizer']);del saved
    frozen=backbone_digest(model);limit=2 if a.gate else 512;started=time.monotonic()
    data_dir=Path(json.loads((a.training/'plan.json').read_text())['data']);lmdata=TokenDocuments(data_dir,'train',model.base.config.vocab_size)
    for i in range(step,limit):
        stage=i//128
        if stage==3 and not joint:
            prior=json.loads((run/'validation-0384.json').read_text());acc=prior['accuracy']
            qualified=acc['memory']>=CONFIG['joint_accuracy_min'] and acc['memory']-acc['disabled']>=CONFIG['joint_memory_advantage_min']
            atomic_json(run/'joint-decision.json',dict(qualified=qualified,validation=prior))
            if not qualified:break
            atomic_json(run/'language-before-joint.json',language_report(model,data_dir))
            checkpoint(run/'frozen.pt',model,opt,i,identity,False)
            previous=opt;opt=torch.optim.AdamW(model.configure_training(learned,True),foreach=False)
            for group in opt.param_groups:
                for param in group['params']:
                    if param in previous.state:opt.state[param]=previous.state[param]
            joint=True
        item=episode('train',i,paraphrase=0 if stage==0 else i%3,swap=bool(i%2))
        count=(1,3,7,15)[i%4] if stage>=2 else 0
        opt.zero_grad(set_to_none=True);state=memory_for(model,encode,item,learned,count,i)
        chosen=(i%6,(i+3)%6);qa=sum(nll(model,encode,qa_prompt(item['questions'][j]['question']),item['questions'][j]['answer'],state) for j in chosen)/2
        recon=nll(model,encode,'Recall the facts:\n',item['facts'],state)
        loss=qa+(1. if stage==0 else .5 if stage==1 else .25)*recon
        loss.backward()
        if a.gate:
            for writer in model.writers:
                for param in writer.parameters():assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0
        lm=None
        if joint:
            x,y=lmdata.segment(i%len(lmdata),0,min(256,lmdata.length(i%len(lmdata))-1))
            out=model(x.cuda(),read_memory=False,read_null=False);lm=token_losses(model,out.hidden,y.cuda(),8).mean();lm.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        row=dict(step=i+1,stage=CONFIG['stages'][stage],qa_ce=qa.item(),fact_ce=recon.item(),lm_ce=None if lm is None else lm.item(),distractor_documents=count,gradient_norm=norm.item(),seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        assert all(math.isfinite(row[k]) for k in ('qa_ce','fact_ce','gradient_norm'))
        with (run/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True);step=i+1
        if step%32==0 or step==limit:checkpoint(run/'last.pt',model,opt,step,identity,joint)
        if step%128==0 and not a.gate:
            if not joint:assert backbone_digest(model)==frozen
            report=assess(model,encode,learned,count=3 if step>=384 else 0);atomic_json(run/f'validation-{step:04d}.json',report);print(json.dumps(report),flush=True)
    checkpoint(run/'last.pt',model,opt,step,identity,joint)
    if not joint:assert backbone_digest(model)==frozen
    if joint:atomic_json(run/'language-after-joint.json',language_report(model,data_dir))
    saved=load_checkpoint(run/'last.pt');assert saved['identity']==identity and saved['step']==step
    for key,value in model.state_dict().items():
        if isinstance(value,torch.Tensor):assert torch.equal(value.cpu(),saved['model'][key])
    atomic_json(run/'complete.json',dict(status='complete',steps=step,joint=joint,joint_skipped=step==384,checkpoint_roundtrip=True,frozen_backbone_verified=not joint,identity=identity))
    print('SEMANTIC_MEMORY_COMPLETE',flush=True)
if __name__=='__main__':main()
