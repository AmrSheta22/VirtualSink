"""Slot-count adapter over immutable parent attention and repaired optimization."""
import argparse, datetime, gc, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import run_prefix_kv as base
import run_kv_factorial as factorial
import run_kv_scale as scale
import run_kv_diversity as experiment
from kv_factorial_plan import select_parameters
from kv_scale_recovery import finite_errors
from kv_slot_plan import SLOTS, SEEDS, BLOCK, BLOCKS, STEPS, cases, pack, policies, decode_policy
from virtualsink.uptraining.prefix_kv import install, PrefixKVDecoder
from virtualsink.uptraining.neox_streaming import NeoXDecoder


def armroot(root, slots):
    return root / f'slots{slots}'


def setup(root, arm='frozen'):
    m = base.load()
    pairs = torch.load(root/'initial.pt', map_location='cpu')
    slots = pairs[0]['key'].shape[1]
    install(m, [(p['key'].cuda(), p['value'].cuda()) for p in pairs], 1024)
    selected = select_parameters(m, arm)
    assert sum(p.numel() for p in selected) == (49152*slots if arm=='joint' else 0)
    return m, selected


def bind():
    for module in [factorial, scale, experiment]:
        module.setup = setup
    experiment.cases = cases
    scale.oracle = oracle


def prepare(root):
    parent = Path(json.loads((root/'design.json').read_text())['parent_root'])
    m = json.loads((parent/'prepared.json').read_text())
    for p, digest in m['assets'].items():
        assert base.sha(p) == digest, p
    assert base.sha(parent/'initial.pt') == m['initial_sha256']
    assets = dict(m['assets'])
    assets[str(parent/'prepared.json')] = base.sha(parent/'prepared.json')
    assets[str(parent/'initial.pt')] = base.sha(parent/'initial.pt')
    pools = [np.fromfile(p, dtype='<i8') for p in m['domain_pools']]
    data = root/'data'; data.mkdir()
    rows = []
    for case in cases():
        old = next(c for c in m['cases'] if c['case']['label']==f'mixture-4096-{case["seed"]}')
        desired = np.load(old['desired_order_path'])[:BLOCKS].copy()
        assert np.bincount(desired[:,0], minlength=3).tolist() == [1366,1365,1365]
        path = data/(case['label']+'.bin'); orderpath=data/(case['label']+'-desired.npy')
        pack(path, pools, desired, case['seed']); np.save(orderpath, desired)
        # Independently reconstruct every consumed block from the written buffer.
        actual=np.random.RandomState(case['seed']).permutation(np.arange(1,BLOCKS+1))
        buf=np.fromfile(path,dtype='<i8')
        for dst,(domain,block) in zip(actual,desired):
            assert np.array_equal(buf[dst*BLOCK:(dst+1)*BLOCK],pools[domain][block*BLOCK:(block+1)*BLOCK])
        assets[str(path)]=base.sha(path);assets[str(orderpath)]=base.sha(orderpath)
        rows.append(dict(case=case,train_path=str(path),desired_order_path=str(orderpath),domain_blocks=[1366,1365,1365]))
    base.write(root/'prepared.json',dict(assets=assets,cases=rows,books=m['books'],model=m['model'],
        parent_initial_sha256=m['initial_sha256'],design_sha256=base.sha(root/'design.json'),
        parent_root=str(parent),shared_semantic_prefix_verified=True))
    print('SLOT_DATA_PREPARED',flush=True)


def initialize(root, slots):
    from run_kv_model_scale import capture_parallel
    p=armroot(root,slots);m=json.loads((root/'prepared.json').read_text())
    assert not (p/'prepared.json').exists(), 'Preserve any prior partial initialization'
    parent=Path(m['parent_root']); old=torch.load(parent/'initial.pt',map_location='cpu')
    ids=np.memmap(m['cases'][0]['train_path'],dtype='<i8',mode='r')[:slots].copy()
    if slots==4:
        shutil.copyfile(parent/'initial.pt',p/'initial.pt');pairs=old
        assert base.sha(p/'initial.pt')==m['parent_initial_sha256']
    elif slots==1:
        pairs=[{k:v[:,:1].clone() for k,v in layer.items()} for layer in old]
        torch.save(pairs,p/'initial.pt')
    else:
        model=base.load();pairs=capture_parallel(model,torch.tensor(ids,device='cuda'))
        del model;gc.collect();torch.cuda.empty_cache();torch.save(pairs,p/'initial.pt')
    delta=max((layer[k][:,:min(slots,4)]-ref[k][:,:min(slots,4)]).abs().max().item()
              for layer,ref in zip(pairs,old) for k in ['key','value'])
    base.write(p/'initializer.json',dict(slots=slots,token_ids=ids.tolist(),parameters=49152*slots,
        sha256=base.sha(p/'initial.pt'),parent_first_slots_max_error=delta,
        method='archived parallel first-slot slice' if slots==1 else 'byte-identical archived four-slot file' if slots==4 else 'official parallel eight-token raw-QKV capture'))
    m.update(initial_sha256=base.sha(p/'initial.pt'),design_sha256=base.sha(p/'design.json'),
             short_book_reproduction_references={},slots=slots)
    base.write(p/'prepared.json',m)


@torch.no_grad()
def oracle(root, checkpoint=None):
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    from streaming_llm.kv_cache import StartRecentKVCache
    student,_=setup(root)
    if checkpoint: student.load_state_dict(torch.load(checkpoint,map_location='cpu'),strict=False)
    slots=student.gpt_neox.layers[0].attention.virtual_keys.shape[1]
    teacher=base.load();enable_gpt_neox_pos_shift_attention(teacher)
    past=tuple((l.attention.virtual_keys[None].detach().clone(),l.attention.virtual_values[None].detach().clone()) for l in student.gpt_neox.layers)
    cache=StartRecentKVCache(slots,1024-slots)
    ids=torch.tensor(np.load(base.ASSETS/'data/pythia28-test.npz')['book000'][:1153],device='cuda')
    decoder=PrefixKVDecoder(student);observed=[];maximum=0.
    for i,t in enumerate(ids):
        reference=teacher(t.reshape(1,1),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True)
        past=cache(reference.past_key_values);value=decoder.step(t)
        maximum=max(maximum,finite_errors(value,reference.logits[0,0])[0])
        torch.testing.assert_close(value,reference.logits[0,0],atol=.003,rtol=.0001);observed.append(value.cpu())
        if (i+1)%256==0:print('SLOT_CACHED_ORACLE',slots,i+1,maximum,flush=True)
    del teacher,past,reference;gc.collect();torch.cuda.empty_cache()
    for layer in student.gpt_neox.layers:layer.attention.observe_virtual=False
    parallel=student(ids[None],use_cache=False).logits[0];errors=[0.,0.,0.]
    for i,value in enumerate(observed):
        current=finite_errors(value.cuda(),parallel[i],ids[i+1:i+2] if i+1<len(ids) else None)
        errors=[max(a,b) for a,b in zip(errors,current)]
    result=dict(slots=slots,tokens=1153,cached_oracle_passed=True,cached_max_logit_error=maximum,
        mixed_max_logit=errors[0],mixed_relative_l2=errors[1],mixed_max_target_ce=errors[2],
        mixed_original_thresholds_passed=errors[0]<.01 and errors[1]<.001 and errors[2]<.001,
        prespecified_policy='Official HF cached finite all-logit .003/.0001 blocking; mixed .01/.001/.001 diagnostic')
    del student,decoder,parallel;gc.collect();torch.cuda.empty_cache();return result


def gate(root, slots):
    initialize(root,slots);p=armroot(root,slots)
    m,selected=setup(p,'joint');before=base.memory_state(m);backbone=factorial.backbone_hash(m)
    m.gradient_checkpointing_enable();m.enable_input_require_grads();m.train()
    opt=torch.optim.AdamW([dict(params=[v for n,v in m.named_parameters() if v.requires_grad and n.endswith('.virtual_'+k)],lr=lr) for k,lr in [('keys',1e-4),('values',1e-3)]],weight_decay=0.,foreach=False)
    data=np.memmap(json.loads((p/'prepared.json').read_text())['cases'][0]['train_path'],dtype='<i8',mode='r')
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for block in [1,2]:
        loss=base.language_loss(m,torch.tensor(data[block*BLOCK:(block+1)*BLOCK].copy(),device='cuda')[None])
        assert torch.isfinite(loss);(loss/2).backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in selected)
    norm=float(torch.nn.utils.clip_grad_norm_(selected,1.,error_if_nonfinite=True));opt.step();after=base.memory_state(m)
    updates={k:math.sqrt(sum((v.double()-before[n].double()).square().sum().item() for n,v in after.items() if n.endswith('.virtual_'+k))) for k in ['keys','values']}
    assert all(v>0 for v in updates.values()) and factorial.backbone_hash(m)==backbone
    probe=dict(seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(),gradient_global_preclip=norm,updates=updates,backbone_unchanged=True)
    del m,opt,selected,loss,data;gc.collect();torch.cuda.empty_cache()
    result=oracle(p);base.write(p/'validation.json',{**result,'probe':probe,'source_sha256':base.sha(p/'source-sha256.json')})


def budget(root, phase, finish=False):
    import kv_slots_packed as packed
    if not packed.budget_record(root,phase,finish=finish):raise experiment.BudgetExhausted(phase)


def checked(root,phase,policy,index):
    b=json.loads((root/'prepared.json').read_text())['books'][phase][index]
    p=root/'results'/phase/policy/b['key'];c=json.loads((p/'complete.json').read_text());i=json.loads((p/'identity.json').read_text());v=np.load(p/'losses.npy')
    assert v.shape==(b['predictions'],) and np.isfinite(v).all()
    assert base.sha(p/'losses.npy')==c['loss_sha256'] and abs(v.mean()-c['ce'])<1e-10
    assert i['book']==b and i['policy']==policy and i['source_sha256']==base.sha(root/'source-sha256.json') and i['prepared_sha256']==base.sha(root/'prepared.json')
    slots,seed=decode_policy(policy)
    if policy!='natural':assert i['initializer_sha256']==base.sha(armroot(root,slots)/'initial.pt')
    if seed is not None:
        t=armroot(root,slots)/'training'/f'mixture-{STEPS}-{seed}'
        assert i['checkpoint_sha256']==base.sha(t/'final.pt') and i['qualification']==json.loads((t/'oracle.json').read_text())
    if phase=='test':assert i['review_sha256']==base.sha(root/'development-review.json')
    return v


@torch.no_grad()
def cell(root,phase,policy,index):
    b=json.loads((root/'prepared.json').read_text())['books'][phase][index]
    p=root/'results'/phase/policy/b['key']
    if (p/'complete.json').exists():checked(root,phase,policy,index);return
    if phase=='test':assert (root/'development-review.json').exists()
    budget(root,phase);slots,seed=decode_policy(policy);checkpoint=None;qual=None
    if policy=='natural':m=base.load();decoder=NeoXDecoder(m,1024,4,True)
    else:
        r=armroot(root,slots)
        if seed is not None:
            t=r/'training'/f'mixture-{STEPS}-{seed}'
            if (t/'DIVERGED.json').exists():return
            summary=json.loads((t/'summary.json').read_text());qual=json.loads((t/'oracle.json').read_text());assert qual['cached_oracle_passed']
            checkpoint=base.sha(t/'final.pt');assert checkpoint==summary['final_sha256']
        m,_=setup(r)
        if seed is not None:m.load_state_dict(torch.load(t/'final.pt',map_location='cpu'),strict=False)
        decoder=PrefixKVDecoder(m)
    p.mkdir(parents=True,exist_ok=False)
    base.write(p/'identity.json',dict(model='Pythia-410M FP32 frozen',book=b,policy=policy,phase=phase,slots=slots,
        cache_saved=1024,cache_transient=1025,recent=1024-slots,positions=f'prefix0..{slots-1}, cache-relative real/query',
        cache_reset=True,checkpoint_sha256=checkpoint,qualification=qual,
        initializer_sha256=None if policy=='natural' else base.sha(armroot(root,slots)/'initial.pt'),
        source_sha256=base.sha(root/'source-sha256.json'),prepared_sha256=base.sha(root/'prepared.json'),
        review_sha256=base.sha(root/'development-review.json') if phase=='test' else None))
    ids=torch.tensor(np.load(b['path']),device='cuda');losses=np.empty(b['predictions'],dtype='<f8');start=time.monotonic()
    assert len(ids)==len(losses)+1
    for i,tok in enumerate(ids[:-1]):
        logits=decoder.step(tok);assert torch.isfinite(logits).all()
        losses[i]=torch.nn.functional.cross_entropy(logits[None],ids[i+1:i+2]).item();assert math.isfinite(losses[i])
        if (i+1)%512==0:
            budget(root,phase);print('SLOT_SCORED',phase,policy,b['key'],i+1,flush=True)
            base.write(p/'progress.json',dict(predictions=i+1,elapsed_seconds=time.monotonic()-start))
    np.save(p/'losses.npy',losses);base.write(p/'complete.json',dict(ce=float(losses.mean()),loss_sha256=base.sha(p/'losses.npy'),elapsed_seconds=time.monotonic()-start))


def review(root):
    assert not list((root/'results/test').glob('*/*/complete.json'))
    outcomes={}
    for slots in SLOTS:
        for case in cases():
            t=armroot(root,slots)/'training'/case['label']
            if (t/'DIVERGED.json').exists():outcomes[f's{slots}-{case["seed"]}']=json.loads((t/'DIVERGED.json').read_text())
            else:
                summary=json.loads((t/'summary.json').read_text());qual=json.loads((t/'oracle.json').read_text())
                assert qual['cached_oracle_passed'] and summary['final_sha256']==base.sha(t/'final.pt')
                outcomes[f's{slots}-{case["seed"]}']=dict(summary=summary,qualification=qual)
    for policy in policies():
        if policy in outcomes and 'summary' not in outcomes[policy]:continue
        for index in range(12):checked(root,'dev',policy,index)
    if not (root/'development-review.json').exists():base.write(root/'development-review.json',dict(outcomes=outcomes,selection='NONE: all fixed endpoints',policies=policies(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))


def report(root):
    # Read-only independent recomputation from each saved token-loss array.
    docs=json.loads((root/'prepared.json').read_text())['books']['test'];values={};missing=[]
    for policy in policies():
        for j,b in enumerate(docs):
            try:values[policy,b['key']]=checked(root,'test',policy,j)
            except (FileNotFoundError,AssertionError) as e:missing.append(dict(policy=policy,doc=b['key'],error=repr(e)))
    if missing:base.write(root/'INCOMPLETE.json',dict(missing=missing));return
    regions={'all':(0,None),'pre_old':(0,1020),'transition_old':(1020,1024),'post':(1024,None),'common_pre':(0,1016),'beyond10':(10240,None)}
    scores={}
    for domain in ['books','general','science']:
        dd=[b for b in docs if b['domain']==domain];scores[domain]={}
        for policy in policies():
            slots,_=decode_policy(policy);rr={**regions,'slot_transition':(1024-slots,1024)}
            scores[domain][policy]={r:[float(values[policy,b['key']][a:z].mean()) for b in dd] for r,(a,z) in rr.items() if r!='beyond10' or domain=='books'}
    rng=np.random.RandomState(12112026)
    def boot(matrices):
        out=[]
        for _ in range(20000):
            ss=rng.randint(0,2,2);out.append(float(np.mean([v[np.ix_(ss,rng.randint(0,v.shape[1],v.shape[1]))].mean() for v in matrices])))
        delta=float(np.mean([v.mean() for v in matrices]))
        return dict(delta_ce=delta,ppl_percent=100*math.expm1(delta),ci95_percent=(100*np.expm1(np.percentile(out,[2.5,97.5]))).tolist(),ci97_5_percent=(100*np.expm1(np.percentile(out,[1.25,98.75]))).tolist(),per_domain_seed_doc=[v.tolist() for v in matrices])
    contrasts={}
    for slots in SLOTS:
        for control in ['s4','natural',f'frozen{slots}']:
            if slots==4 and control=='s4':continue
            name=f's{slots}_vs_{control}';matrices={}
            for domain in scores:
                matrices[domain]=np.array([np.array(scores[domain][f's{slots}-{seed}']['all'])-np.array(scores[domain][f's4-{seed}' if control=='s4' else control]['all']) for seed in SEEDS])
            contrasts[name]={d:boot([v]) for d,v in matrices.items()}
            contrasts[name]['balanced_transfer']=boot([matrices['general'],matrices['science']])
    base.write(root/'statistics.json',dict(regions=scores,contrasts=contrasts,independent_raw_arrays_verified=True,source_sha256=base.sha(root/'source-sha256.json'),scope='Exploratory reused documents, paired two seeds, equal total cache; initializer length and recent capacity vary with slots'))
    (root/'REPORT.md').write_text('# Slot-count study\n\nAll 360 confirmation arrays independently reconstructed and identity-checked. See statistics.json for absolute per-document CE and paired slot/control contrasts. Retain qualification flags in development-review.json.\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','gate','train','worker','cell','review','report','budget-start','budget-finish']);p.add_argument('--root',type=Path,required=True);p.add_argument('--slots',type=int,choices=SLOTS);p.add_argument('--index',type=int);p.add_argument('--phase',choices=['dev','test']);p.add_argument('--policy');p.add_argument('--slot',type=int);a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID');factorial.verify_sources(a.root);torch.set_num_threads(4);bind()
    from kv_storage_guard import require_space
    require_space(a.root)
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='gate':gate(a.root,a.slots)
    elif a.mode=='train':
        import kv_slots_packed as packed
        packed.gpu_proof(a.root,f's{a.slots}-seed{SEEDS[a.index]}')
        r=armroot(a.root,a.slots);assert json.loads((r/'validation.json').read_text())['cached_oracle_passed']
        from kv_storage_guard import install as guard
        guard(r,experiment);experiment.train(r,a.index)
    elif a.mode in ['budget-start','budget-finish']:budget(a.root,a.phase,finish=a.mode=='budget-finish')
    elif a.mode=='worker':
        import kv_slots_packed as packed
        index=2*int(os.environ['SLURM_ARRAY_TASK_ID'])+a.slot;packed.gpu_proof(a.root,f'{a.phase}-{index}')
        for policy in policies():subprocess.run([sys.executable,__file__,'cell','--root',str(a.root),'--phase',a.phase,'--index',str(index),'--policy',policy],check=True)
    elif a.mode=='cell':cell(a.root,a.phase,a.policy,a.index)
    elif a.mode=='review':review(a.root)
    else:report(a.root)


if __name__=='__main__':
    try:main()
    except experiment.BudgetExhausted as e:print('SLOT_BUDGET_EXHAUSTED',str(e),flush=True)
