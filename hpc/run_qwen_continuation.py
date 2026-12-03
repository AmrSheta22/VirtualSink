"""Restore Adam state, replay balanced training blocks, and measure development."""
import argparse,gc,json,math,os,shutil,subprocess,sys,time,uuid
from pathlib import Path
import numpy as np
import torch
import run_qwen_mixture_scale as prior
from run_prefix_kv import sha,write
from run_kv_factorial import verify_sources
from kv_scale_recovery import reconcile_metrics
from qwen_continuation_plan import cases,SIZES,SEEDS,SNAPSHOTS,PEAK,EXTRA_STEPS,PARENT_STEPS,factor,restart_optimizer,replay_order

def meta(root):
    m=json.loads((root/'prepared.json').read_text());assert m['source_sha256']==sha(root/'source-sha256.json') and m['design_sha256']==sha(root/'design.json');return m
def arm(root,size):return root/('size'+size)
def folder(root,index):return arm(root,cases()[index]['size'])/'qwen/training'/cases()[index]['label']
def gpu(root,label):
    import qwen_continuation_allocation as a
    a.check_adapter();a.gpu_proof(root,label)
def budget(root,phase,finish=False):
    import qwen_continuation_allocation as a
    a.check_adapter()
    if not a.budget_record(root,phase,finish):raise RuntimeError('CONTINUATION_BUDGET_EXHAUSTED '+phase)

def prepare(root):
    design=json.loads((root/'design.json').read_text());parent=Path(design['parent_root']);old=prior.metadata(parent);proof=json.loads((parent/'FINAL-VERIFIED.json').read_text());assert proof['passed'] and proof['statistics_sha256']==sha(parent/'statistics.json')
    assert not (root/'prepared.json').exists();data=root/'data';data.mkdir();inputs=root/'input-checkpoints';inputs.mkdir();parents={};replays={}
    for seed in SEEDS:
        semantic=np.load(old['streams'][str(seed)]['semantic_path']);order,selected=replay_order(semantic,seed);path=data/f'replay-{seed}.npy';sem=data/f'replay-{seed}-semantic.npy';np.save(path,order);np.save(sem,selected)
        assert np.bincount(selected[:,0],minlength=3).tolist()==[683,683,682];replays[str(seed)]={'order_path':str(path),'order_sha256':sha(path),'semantic_path':str(sem),'semantic_sha256':sha(sem),'stream_path':old['streams'][str(seed)]['path'],'stream_sha256':sha(old['streams'][str(seed)]['path'])}
    for case in cases():
        p=arm(parent,case['size'])/'qwen/training'/case['parent_label'];s=json.loads((p/'summary.json').read_text());assert s['steps']==4096 and s['backbone_unchanged'] and s['final_sha256']==sha(p/'final.pt');assert json.loads((p/'oracle.json').read_text())['independent_cached_oracle_passed']
        ck=torch.load(p/'resume.pt',map_location='cpu');assert ck['step']==4096 and ck['identity']==s['identity'] and ck['identity']['case']['seed']==case['seed'] and ck['identity']['case']['rate']=='x3'
        final=torch.load(p/'final.pt',map_location='cpu');assert final.keys()==ck['memory'].keys() and all(torch.equal(v,ck['memory'][n]) for n,v in final.items())
        assert all(int(v['step'])==4096 and torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all() for v in ck['optimizer']['state'].values())
        resume=inputs/(case['label']+'-resume.pt');prefix=inputs/(case['label']+'-parent.pt');shutil.copyfile(p/'resume.pt',resume);shutil.copyfile(p/'final.pt',prefix)
        parents[case['label']]={'resume_path':str(resume),'resume_sha256':sha(resume),'prefix_path':str(prefix),'prefix_sha256':sha(prefix),'identity':ck['identity'],'backbone_sha256':json.loads((p/'initial.json').read_text())['backbone_sha256']}
        print('PARENT_RESTORATION_VERIFIED',case['label'],'Adam4096',flush=True)
    probe=[]
    for domain in ['books','general','science']:probe.extend([i for i,b in enumerate(old['books']['dev']) if b['domain']==domain][:2])
    counts={str(i):min(4096 if old['books']['dev'][i]['domain']=='books' else 2040,old['books']['dev'][i]['predictions']) for i in probe}
    for size in SIZES:
        a=arm(root,size);a.mkdir();(a/'qwen').mkdir();(a/'qwen/training').mkdir()
        for name in ['release','source-sha256.json']:(a/name).symlink_to(root/name,target_is_directory=name=='release')
        (a/'data-manifest.json').symlink_to(arm(parent,size)/'data-manifest.json');(a/'qwen/initial.pt').symlink_to(arm(parent,size)/'qwen/initial.pt')
    write(root/'prepared.json',{'parent_root':str(parent),'parent_source_sha256':sha(parent/'source-sha256.json'),'parent_prepared_sha256':sha(parent/'prepared.json'),'parents':parents,'replays':replays,'books':{'dev':old['books']['dev']},'probe_indices':probe,'probe_predictions':counts,'additional_input_tokens':4194304,'total_processed_input_tokens':20971520,'unique_input_tokens_unchanged':16777216,'data_reused':True,'source_sha256':sha(root/'source-sha256.json'),'design_sha256':sha(root/'design.json')})
    print('CONTINUATION_PREPARED',flush=True)

def snapshot(root,index,step,state):
    p=folder(root,index);path=p/f'step{4096+step}.pt'
    if path.exists():
        existing=torch.load(path,map_location='cpu');assert existing.keys()==state.keys() and all(torch.equal(v,existing[n]) for n,v in state.items())
    else:torch.save(state,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
    write(p/f'step{4096+step}-identity.json',{'case':cases()[index],'continuation_step':step,'global_step':4096+step,'checkpoint_sha256':sha(path),'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json')})

def qualify(root,index,step):
    case=cases()[index];p=folder(root,index);path=p/f'step{4096+step}.pt';out=p/'qualification';out.mkdir(exist_ok=True);target=out/f'step{4096+step}.json';digest=sha(path)
    if target.exists():assert json.loads(target.read_text())['checkpoint_sha256']==digest;return
    attempt=out/(f'step{4096+step}-'+uuid.uuid4().hex+'.json')
    try:q=prior.old.oracle(arm(root,case['size']),path)
    except Exception as e:write(attempt,{'status':'failed','error':repr(e),'checkpoint_sha256':digest});raise
    assert q['independent_cached_oracle_passed'];write(target,{'status':'passed','checkpoint_sha256':digest,'oracle':q})

def train(root,index):
    c=cases()[index];m=meta(root);gpu(root,'train-'+c['label']);p=folder(root,index);p.mkdir(exist_ok=True)
    if (p/'summary.json').exists():return
    if (p/'DIVERGED.json').exists():return
    if (p/'qualification-input.json').exists():
        qualify(root,index,1024);write(p/'summary.json',json.loads((p/'qualification-input.json').read_text()));return
    info=m['parents'][c['label']];assert sha(info['resume_path'])==info['resume_sha256'];parent=torch.load(info['resume_path'],map_location='cpu');assert parent['step']==4096 and parent['identity']==info['identity']
    torch.manual_seed(c['seed']);model=prior.old.setup(arm(root,c['size']),'joint');model.load_state_dict(parent['memory'],strict=False);digest=prior.old.backbone(model);assert digest==info['backbone_sha256']
    assert all(torch.equal(v,parent['memory'][n]) for n,v in prior.old.memory(model).items())
    groups={k:[v for n,v in model.named_parameters() if v.requires_grad and n.endswith('.virtual_'+k)] for k in ['keys','values']};params=[v for vv in groups.values() for v in vv]
    optimizer=torch.optim.AdamW([{'params':groups[k],'name':k,'lr':PEAK[k]} for k in groups],weight_decay=0.,foreach=False);scheduler=restart_optimizer(optimizer,parent['optimizer'])
    assert all(int(v['step'])==4096 for v in optimizer.state.values()) and all(g['lr']==PEAK[g['name']] for g in optimizer.param_groups)
    identity={'case':c,'parent_resume_sha256':info['resume_sha256'],'parent_prefix_sha256':info['prefix_sha256'],'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json'),'replay_order_sha256':m['replays'][str(c['seed'])]['order_sha256'],'schedule':'freshcosine1.0to0.1;noWarmup;K3e-5/V3e-4'}
    if (p/'identity.json').exists():assert json.loads((p/'identity.json').read_text())==identity
    else:write(p/'identity.json',identity)
    torch.set_rng_state(parent['cpu_rng']);torch.cuda.set_rng_state(parent['cuda_rng']);del parent
    first=0;elapsed=0.;previous_peak=0;previous_allocated=0
    if (p/'resume.pt').exists():
        ck=torch.load(p/'resume.pt',map_location='cpu');assert ck['identity']==identity;model.load_state_dict(ck['memory'],strict=False);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);first=ck['step'];elapsed=ck['elapsed'];previous_peak=ck['peak_reserved_bytes'];previous_allocated=ck['peak_allocated_bytes'];torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);del ck
    else:write(p/'initial.json',{'monitoring_training_anchor_ce':prior.old.monitoring(model,arm(root,c['size'])),'parent_global_step':4096,'adam_step':4096,'used_lr':{g['name']:g['lr'] for g in optimizer.param_groups},'backbone_sha256':digest})
    replay=m['replays'][str(c['seed'])];assert sha(replay['order_path'])==replay['order_sha256'] and sha(replay['stream_path'])==replay['stream_sha256']
    reconcile_metrics(p/'metrics.jsonl',first);order=np.load(replay['order_path']);data=np.memmap(replay['stream_path'],dtype='<i8',mode='r');model.gradient_checkpointing_enable();torch.cuda.reset_peak_memory_stats();start=time.monotonic();loss=ids=None
    if first in SNAPSHOTS:snapshot(root,index,first,prior.old.memory(model))
    try:
        for step in range(first,EXTRA_STEPS):
            if step%16==0:budget(root,'train')
            model.train();optimizer.zero_grad(set_to_none=True);before=prior.old.memory(model);total=0.;rates={g['name']:g['lr'] for g in optimizer.param_groups};adam_before=sorted(set(int(v['step']) for v in optimizer.state.values()));assert adam_before==[4096+step]
            for micro in range(2):
                b=int(order[2*step+micro]);ids=torch.tensor(data[b*2048:(b+1)*2048].copy(),device='cuda')[None];loss=prior.old.loss(model,ids)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                (loss/2).backward();total+=loss.item()/2
            pre={k:prior.old.norm(v,True) for k,v in groups.items()}
            if not all(math.isfinite(v) for v in pre.values()):raise FloatingPointError('Nonfinite gradient')
            try:norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            except RuntimeError as e:
                if 'non-finite' in str(e):raise FloatingPointError(str(e)) from e
                raise
            optimizer.step();scheduler.step();after=prior.old.memory(model);update={k:math.sqrt(sum((v.double()-before[n].double()).square().sum().item() for n,v in after.items() if n.endswith('.virtual_'+k))) for k in groups}
            adam_after=sorted(set(int(v['step']) for v in optimizer.state.values()));assert adam_after==[4097+step]
            row={'step':step+1,'global_step':4097+step,'lm_ce':total,'elapsed_seconds':elapsed+time.monotonic()-start,'used_lr':rates,'next_lr':{g['name']:g['lr'] for g in optimizer.param_groups},'gradient_global_preclip':norm,'gradient_group_preclip':pre,'clipped':norm>1,'optimizer_update_l2':update,'adam_step_before':adam_before[0],'adam_step_after':adam_after[0]}
            if (step+1)%64==0:row['monitoring_training_anchor_ce']=prior.old.monitoring(model,arm(root,c['size']))
            with (p/'metrics.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(row),flush=True)
            if (step+1)%64==0:
                ck={'identity':identity,'step':step+1,'global_step':4097+step,'memory':after,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'elapsed':elapsed+time.monotonic()-start,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'peak_reserved_bytes':max(previous_peak,torch.cuda.max_memory_reserved()),'peak_allocated_bytes':max(previous_allocated,torch.cuda.max_memory_allocated())};torch.save(ck,p/'resume.tmp');(p/'resume.tmp').replace(p/'resume.pt');del ck
            if step+1 in SNAPSHOTS:snapshot(root,index,step+1,after)
        assert prior.old.backbone(model)==digest;shutil.copyfile(p/'step5120.pt',p/'final.pt')
        write(p/'qualification-input.json',{'case':c,'identity':identity,'steps':5120,'continuation_steps':1024,'additional_input_tokens':4194304,'total_processed_input_tokens':20971520,'unique_input_tokens':16777216,'data_replayed':True,'backbone_unchanged':True,'adam_final_step':5120,'training_seconds':elapsed+time.monotonic()-start,'peak_reserved_bytes':max(previous_peak,torch.cuda.max_memory_reserved()),'final_sha256':sha(p/'final.pt'),'final_lr':{g['name']:g['lr'] for g in optimizer.param_groups}})
    except FloatingPointError as e:write(p/'DIVERGED.json',{'case':c,'last_completed_continuation_step':step,'error':repr(e),'no_reseed_or_lowerLR_rescue':True});return
    finally:del model,optimizer,scheduler,groups,params,loss,ids;gc.collect();torch.cuda.empty_cache()
    qualify(root,index,1024);write(p/'summary.json',json.loads((p/'qualification-input.json').read_text()))

def predictions(m,step,j):return m['books']['dev'][j]['predictions'] if step==1024 else m['probe_predictions'][str(j)]

def checked(root,index,step,j):
    m=meta(root);b=m['books']['dev'][j];p=folder(root,index)/'development'/f'step{4096+step}'/b['key'];i=json.loads((p/'identity.json').read_text());s=json.loads((p/'complete.json').read_text());v=np.load(p/'losses.npy')
    assert i['case']==cases()[index] and i['book']==b and i['source_sha256']==sha(root/'source-sha256.json') and i['prepared_sha256']==sha(root/'prepared.json') and i['checkpoint_sha256']==sha(folder(root,index)/f'step{4096+step}.pt')
    assert v.shape==(predictions(m,step,j),) and np.isfinite(v).all() and sha(p/'losses.npy')==s['loss_sha256'] and abs(v.mean()-s['ce'])<1e-10
    return v

@torch.no_grad()
def cell(root,index,step,j):
    m=meta(root);c=cases()[index];b=m['books']['dev'][j];n=predictions(m,step,j);p=folder(root,index)/'development'/f'step{4096+step}'/b['key'];budget(root,'dev')
    if (p/'complete.json').exists():checked(root,index,step,j);return
    q=json.loads((folder(root,index)/'qualification'/f'step{4096+step}.json').read_text());checkpoint=folder(root,index)/f'step{4096+step}.pt';assert q['checkpoint_sha256']==sha(checkpoint) and q['oracle']['independent_cached_oracle_passed']
    if p.exists():p.rename(p.with_name(p.name+'.incomplete-'+uuid.uuid4().hex))
    p.mkdir(parents=True);model=prior.old.setup(arm(root,c['size']),'frozen');model.load_state_dict(torch.load(checkpoint,map_location='cpu'),strict=False);decoder=prior.old.Decoder(model)
    write(p/'identity.json',{'case':c,'book':b,'predictions':n,'global_step':4096+step,'checkpoint_sha256':sha(checkpoint),'source_sha256':sha(root/'source-sha256.json'),'prepared_sha256':sha(root/'prepared.json'),'cache_reset':True,'saved_capacity':1024,'transient_capacity':1025})
    ids=torch.tensor(np.load(b['tokens']['qwen']['path'])[:n+1],device='cuda');losses=np.empty(n,dtype='<f8');start=time.monotonic()
    for t in range(n):
        logits=decoder.step(ids[t]);assert torch.isfinite(logits).all();losses[t]=torch.nn.functional.cross_entropy(logits[None],ids[t+1:t+2]).item();assert math.isfinite(losses[t])
        if (t+1)%512==0:budget(root,'dev');write(p/'progress.json',{'predictions':t+1,'seconds':time.monotonic()-start});print('CONTINUATION_DEV',c['label'],4096+step,b['key'],t+1,flush=True)
    np.save(p/'losses.npy',losses);write(p/'complete.json',{'ce':float(losses.mean()),'loss_sha256':sha(p/'losses.npy'),'seconds':time.monotonic()-start})

def evaluate(root,index):
    c=cases()[index];gpu(root,'eval-'+c['label']);m=meta(root);p=folder(root,index)
    if (p/'DIVERGED.json').exists():raise RuntimeError('Diverged continuation; preserve outcome')
    assert json.loads((p/'summary.json').read_text())['continuation_steps']==1024
    for step in SNAPSHOTS:
        qualify(root,index,step);docs=range(len(m['books']['dev'])) if step==1024 else m['probe_indices']
        for j in docs:subprocess.run([sys.executable,__file__,'cell','--root',str(root),'--index',str(index),'--step',str(step),'--doc',str(j)],check=True)

def parent_losses(root,index,j):
    m=meta(root);c=cases()[index];assert sha(Path(m['parent_root'])/'source-sha256.json')==m['parent_source_sha256'] and sha(Path(m['parent_root'])/'prepared.json')==m['parent_prepared_sha256']
    return prior.checked(Path(m['parent_root']),c['size'],'dev',c['parent_label'],j)

def report(root):
    m=meta(root);out={};rng=np.random.RandomState(27112026)
    def bootstrap(matrices):
        samples=[]
        for _ in range(20000):
            ss=rng.randint(0,2,2);samples.append(np.mean([x[np.ix_(ss,rng.randint(0,x.shape[1],x.shape[1]))].mean() for x in matrices]))
        delta=float(np.mean([x.mean() for x in matrices]));return {'ce_delta':delta,'ppl_percent':100*math.expm1(delta),'ci95_percent':(100*np.expm1(np.percentile(samples,[2.5,97.5]))).tolist(),'ci97_5_percent':(100*np.expm1(np.percentile(samples,[1.25,98.75]))).tolist(),'per_seed_ce':np.mean([x.mean(1) for x in matrices],axis=0).tolist(),'seed_document_matrices':[x.tolist() for x in matrices]}
    for size in SIZES:
        indices=[i for i,c in enumerate(cases()) if c['size']==size];curves={}
        for step in [0]+SNAPSHOTS:
            domain_scores={}
            for domain in ['books','general','science']:
                docs=[j for j in m['probe_indices'] if m['books']['dev'][j]['domain']==domain]
                domain_scores[domain]=[[float((parent_losses(root,i,j) if step==0 else checked(root,i,step,j))[:m['probe_predictions'][str(j)]][1024:].mean()) for j in docs] for i in indices]
            curves[str(4096+step)]={'domains':domain_scores,'balanced_ce':float(np.mean(list(domain_scores.values()))),'balanced_ppl':math.exp(float(np.mean(list(domain_scores.values()))))}
        final={};contrasts={}
        for region in ['all','post']:
            a=0 if region=='all' else 1024;matrices={};scores={}
            for domain in ['books','general','science']:
                docs=[j for j,b in enumerate(m['books']['dev']) if b['domain']==domain]
                base=np.array([[parent_losses(root,i,j)[a:].mean() for j in docs] for i in indices]);continued=np.array([[checked(root,i,1024,j)[a:].mean() for j in docs] for i in indices]);matrices[domain]=continued-base;scores[domain]={'parent_ce':float(base.mean()),'continued_ce':float(continued.mean()),'parent_ppl':math.exp(float(base.mean())),'continued_ppl':math.exp(float(continued.mean()))}
            contrasts[region]={d:bootstrap([x]) for d,x in matrices.items()};contrasts[region]['balanced']=bootstrap(list(matrices.values()));scores['balanced']={'parent_ppl':math.exp(np.mean([v['parent_ce'] for v in scores.values()])),'continued_ppl':math.exp(np.mean([v['continued_ce'] for v in scores.values()]))};final[region]=scores
        out[size]={'probe_curves':curves,'final_development':final,'contrasts_vs_parent':contrasts,'training':[json.loads((folder(root,i)/'summary.json').read_text()) for i in indices]}
    write(root/'statistics.json',{'models':out,'scope':'Development-only continuation, two seeds per size, 1024 additional updates. Replay4.2M old training tokens; unique data unchanged. Six-document fixed probe trajectory; final comparison on all12 reused development documents. No new confirmation or historical1x baseline job.'})
    print('CONTINUATION_STATISTICS_COMPLETE',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','train','evaluate','cell','report','budget-start','budget-finish']);p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--step',type=int,choices=SNAPSHOTS);p.add_argument('--doc',type=int);p.add_argument('--phase',choices=['train','dev']);a=p.parse_args();assert os.environ.get('SLURM_JOB_ID');verify_sources(a.root);torch.set_num_threads(4)
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='train':train(a.root,a.index)
    elif a.mode=='evaluate':evaluate(a.root,a.index)
    elif a.mode=='cell':cell(a.root,a.index,a.step,a.doc)
    elif a.mode=='report':report(a.root)
    else:budget(a.root,a.phase,a.mode=='budget-finish')

if __name__=='__main__':main()
