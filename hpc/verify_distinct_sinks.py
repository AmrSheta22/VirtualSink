"""Independent correctness, allocator-boundary, and reproduction audit.

Runs only under Slurm. Every allocation/performance case gets a fresh process
and explicit allocator environment. Historical scientific decoders unmodified.
"""
import argparse,gc,hashlib,json,math,os,random,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from benchmark_sink_fragmentation import memory,snapshot,metadata,write
from virtualsink.uptraining.prefix_kv import capture,rotate
from virtualsink.uptraining.preallocated_prefix_kv import PreallocatedPrefixKVDecoder
from virtualsink.uptraining.distinct_preallocated_kv import PackedSplitAttentionDecoder,SeparateVirtualKVDecoder

CAPACITIES=[512,1008,1020,1024,1028,1536]


class PackedArenaDecoder(PackedSplitAttentionDecoder):
    """Physical packed-prefix control; one allocation for ALL layers' raw KV."""
    def __init__(self,model,pairs,capacity=1024):
        self.model=model.eval();self.capacity=capacity;self.slots=pairs[0][0].shape[1]
        self.recent=capacity-self.slots;self.ring_size=self.recent+1;self.steps=0
        key=pairs[0][0]
        self.arena=torch.empty((len(pairs),2,1,key.shape[0],capacity+1,key.shape[-1]),device=key.device,dtype=key.dtype)
        self.cache=[]
        for i,(k,v) in enumerate(pairs):
            bank=(self.arena[i,0],self.arena[i,1])
            bank[0][:,:,:self.slots].copy_(k[None]);bank[1][:,:,:self.slots].copy_(v[None])
            self.cache.append(bank)


def telemetry():
    query=['nvidia-smi','--query-gpu=uuid,name,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits']
    try:
        p=subprocess.run(query,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=10)
        return {'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'cpu_affinity':sorted(os.sched_getaffinity(0)),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')}
    except Exception as e:return {'unavailable':str(e)}


def cache_tensors(decoder):
    return decoder.all_cache_tensors() if hasattr(decoder,'all_cache_tensors') else [t for pair in decoder.cache for t in pair]


def prefixes(decoder):
    return decoder.prefix_pairs() if hasattr(decoder,'prefix_pairs') else [(k[:,:,:decoder.slots],v[:,:,:decoder.slots]) for k,v in decoder.cache]


def mapping(tensors,raw_snapshot):
    """Match actual GPU storage pointers to allocator blocks, including slack."""
    blocks={}
    for seg in raw_snapshot:
        address=seg['address']
        for b in seg['blocks']:
            blocks[address]={'segment_address':seg['address'],'segment_size':seg['total_size'],**b}
            address+=b['size']
    unique={t.storage().data_ptr():t.storage().nbytes() for t in tensors}
    rows=[]
    for pointer,requested in unique.items():
        block=blocks[pointer]
        assert block['state']=='active_allocated' and block['size']>=requested
        rows.append({'pointer':pointer,'requested_storage_bytes':requested,'allocator_block_bytes':block['size'],
                     'internal_slack_bytes':block['size']-requested,'segment_address':block['segment_address'],'segment_bytes':block['segment_size']})
    return {'storage_count':len(rows),'raw_storage_bytes':sum(r['requested_storage_bytes'] for r in rows),
            'allocator_block_bytes':sum(r['allocator_block_bytes'] for r in rows),
            'internal_slack_bytes':sum(r['internal_slack_bytes'] for r in rows),'storages':rows}


@torch.no_grad()
def allocate(root,task):
    folder=root/'results'/task['id'];folder.mkdir()
    capacity=task['capacity'];layout=task['layout'];layers=24;h=16;d=64
    torch.empty(1,device='cuda');gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    tensors=[]
    if layout=='packed':
        for _ in range(layers):tensors.extend(torch.empty((1,h,capacity+1,d),device='cuda') for _ in range(2))
    elif layout=='separate':
        for _ in range(layers):
            tensors.extend(torch.empty((1,h,4,d),device='cuda') for _ in range(2))
            tensors.extend(torch.empty((1,h,capacity-3,d),device='cuda') for _ in range(2))
    elif layout=='memory_first':
        tensors.extend(torch.empty((1,h,4,d),device='cuda') for _ in range(layers*2))
        tensors.extend(torch.empty((1,h,capacity-3,d),device='cuda') for _ in range(layers*2))
    elif layout=='packed_arena':tensors=[torch.empty((layers,2,1,h,capacity+1,d),device='cuda')]
    elif layout=='separate_arena':tensors=[torch.empty((layers,2,1,h,4,d),device='cuda'),torch.empty((layers,2,1,h,capacity-3,d),device='cuda')]
    else:raise ValueError(layout)
    torch.cuda.synchronize();raw=torch.cuda.memory_snapshot()
    write(folder/'snapshot.json',raw)
    row={'task':task,'metadata':metadata(),'memory':memory(),'storage_mapping':mapping(tensors,raw),
         'scope':'Allocation-only, no attention/model/serving throughput; single deterministic allocation trace.'}
    assert row['storage_mapping']['raw_storage_bytes']==layers*2*h*(capacity+1)*d*4
    write(folder/'complete.json',row)


@torch.no_grad()
def performance(root,task):
    from run_prefix_kv import load,ASSETS
    folder=root/'results'/task['id'];folder.mkdir()
    with np.load(ASSETS/'data/pythia28-test.npz') as f:tokens=f['book000'][:3077].astype('<i8',copy=True)
    ids=torch.tensor(tokens,device='cuda');model=load()
    for p in model.parameters():p.requires_grad_(False)
    pairs=capture(model,ids[:4]);cls={'packed_native':PreallocatedPrefixKVDecoder,'packed_split':PackedSplitAttentionDecoder,'separate':SeparateVirtualKVDecoder,'packed_arena':PackedArenaDecoder}[task['layout']]
    decoder=cls(model,pairs,task['capacity']);del pairs
    fixed=[(k.cpu().clone(),v.cpu().clone()) for k,v in prefixes(decoder)]
    addresses=[t.data_ptr() for t in cache_tensors(decoder)]
    before_gpu=telemetry();gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    baseline=memory();losses=[];samples=[];steady=None;started=time.perf_counter()
    for i in range(3072):
        logits=decoder.step(ids[i+4]);ce=float(torch.nn.functional.cross_entropy(logits[None],ids[i+5:i+6]));assert math.isfinite(ce);losses.append(ce)
        if i+1 in [512,1020,1024,1536,2048,2560,3072]:
            torch.cuda.synchronize();row={'predictions':i+1,'seconds':time.perf_counter()-started,**memory()};samples.append(row)
            write(folder/'progress.json',row);print('PERFORMANCE',task['id'],i+1,flush=True)
        if i+1==2048:torch.cuda.synchronize();steady=(time.perf_counter(),memory())
    torch.cuda.synchronize();seconds=time.perf_counter()-started;steady_seconds=time.perf_counter()-steady[0]
    after=memory();raw=torch.cuda.memory_snapshot();write(folder/'snapshot.json',raw)
    allocated=mapping(cache_tensors(decoder),raw)
    assert addresses==[t.data_ptr() for t in cache_tensors(decoder)]
    for (k,v),(pk,pv) in zip(prefixes(decoder),fixed):assert torch.equal(k.cpu(),pk) and torch.equal(v.cpu(),pv)
    after_gpu=telemetry()
    # Diagnostic only AFTER recording all benchmark timing/memory.
    torch.cuda.empty_cache();post_release=memory()
    np.save(folder/'losses.npy',np.asarray(losses,dtype='<f8'))
    result={'task':task,'metadata':metadata(),'input_ids_sha256':hashlib.sha256(tokens.tobytes()).hexdigest(),
            'seconds':seconds,'steady_seconds':steady_seconds,'steady_tokens_per_second':1024/steady_seconds,
            'before':baseline,'after':after,'steady_before':steady[1],'samples':samples,
            'storage_mapping':allocated,'post_measurement_empty_cache':post_release,
            'telemetry_before':before_gpu,'telemetry_after':after_gpu,'immutable_prefix':True,'cache_pointers_stable':True,
            'losses_sha256':hashlib.sha256((folder/'losses.npy').read_bytes()).hexdigest()}
    write(folder/'complete.json',result)


@torch.no_grad()
def oracle(root,task):
    from run_prefix_kv import load,ASSETS
    from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
    from streaming_llm.kv_cache import StartRecentKVCache
    folder=root/'results'/task['id'];folder.mkdir()
    capacity=task['capacity'];n=2*(capacity-3)+17
    with np.load(ASSETS/'data/pythia28-test.npz') as f:tokens=f['book000'][:n+5].astype('<i8',copy=True)
    ids=torch.tensor(tokens,device='cuda');student=load();pairs=capture(student,ids[:4]);teacher=load()
    for model in [student,teacher]:
        for p in model.parameters():p.requires_grad_(False)
    enable_gpt_neox_pos_shift_attention(teacher)
    past=tuple((k[None].clone(),v[None].clone()) for k,v in pairs)
    cache=StartRecentKVCache(4,capacity-4)
    classes=[PreallocatedPrefixKVDecoder,PackedSplitAttentionDecoder,SeparateVirtualKVDecoder,PackedArenaDecoder]
    decoders=[c(student,pairs,capacity) for c in classes]
    audits={c.__name__:{'max_logit_error':0.,'max_relative_l2':0.,'max_target_ce_error':0.,'strict_logit_violation_elements':0} for c in classes}
    started=time.perf_counter()
    for i in range(n):
        ref=teacher(ids[i+4].reshape(1,1),past_key_values=past,position_ids=torch.tensor([[past[0][0].shape[2]]],device='cuda'),use_cache=True)
        past=cache(ref.past_key_values);expected=ref.logits[0,0]
        refce=float(torch.nn.functional.cross_entropy(expected[None],ids[i+5:i+6]))
        for cls,decoder in zip(classes,decoders):
            actual=decoder.step(ids[i+4]);assert torch.isfinite(actual).all()
            difference=(actual-expected).abs();a=audits[cls.__name__]
            a['max_logit_error']=max(a['max_logit_error'],float(difference.max()))
            a['max_relative_l2']=max(a['max_relative_l2'],float((actual-expected).norm()/expected.norm()))
            a['strict_logit_violation_elements']+=int((difference>(.003+.0001*expected.abs())).sum())
            ce=float(torch.nn.functional.cross_entropy(actual[None],ids[i+5:i+6]))
            a['max_target_ce_error']=max(a['max_target_ce_error'],abs(ce-refce))
            if (i+1)%256==0 or i+1==n:
                for (pk,pv),(k,v) in zip(prefixes(decoder),pairs):assert torch.equal(pk[0],k) and torch.equal(pv[0],v)
        if (i+1)%256==0:
            write(folder/'progress.json',{'predictions':i+1,'budget':n,'seconds':time.perf_counter()-started,'audits':audits})
            print('ORACLE',capacity,i+1,flush=True)
    result={'task':task,'predictions':n,'seconds':time.perf_counter()-started,'audits':audits,
            'original_target_ce_gate_passed':all(a['max_target_ce_error']<.003 for a in audits.values()),
            'additional_strict_full_logit_gate_passed':all(a['strict_logit_violation_elements']==0 for a in audits.values()),
            'atol':.003,'rtol':.0001,'scope':'Independent pinned official HF raw-key cache seeded with exact same sequential captured KV. More than two recent-ring wraps.'}
    write(folder/'complete.json',result)
    if not result['original_target_ce_gate_passed']:write(folder/'FAILED_TARGET_CE.json',result)
    if not result['additional_strict_full_logit_gate_passed']:write(folder/'FAILED_FULL_LOGITS.json',result)
    # Preserve diagnostic failures and continue other audit axes; never silently
    # weaken tolerance or label an additional failed gate passed.


def tasks():
    result=[]
    for c in [512,1024,1536]:result.append({'id':'oracle-'+str(c),'kind':'oracle','capacity':c,'config':'max64'})
    allocation=[]
    for config in ['default','max64']:
        for capacity in CAPACITIES:
            for layout in ['packed','separate','memory_first','packed_arena','separate_arena']:
                allocation.append({'id':'alloc-'+config+'-'+str(capacity)+'-'+layout,'kind':'allocate','config':config,'capacity':capacity,'layout':layout})
    random.Random(219115).shuffle(allocation);result+=allocation
    perf=[]
    for config in ['default','max64']:
        for repeat in range(3):
            for layout in ['packed_native','packed_split','separate','packed_arena']:
                perf.append({'id':'perf-'+config+'-1024-'+layout+'-'+str(repeat),'kind':'performance','config':config,'capacity':1024,'layout':layout,'repeat':repeat})
    for capacity in [1020,1028]:
        for layout in ['packed_split','separate','packed_arena']:
            perf.append({'id':'perf-max64-'+str(capacity)+'-'+layout+'-0','kind':'performance','config':'max64','capacity':capacity,'layout':layout,'repeat':0})
    random.Random(1729).shuffle(perf);return result+perf


def report(root):
    results=[];missing=[]
    for task in tasks():
        path=root/'results'/task['id']/'complete.json'
        if not path.exists():missing.append(task['id'])
        else:results.append(json.loads(path.read_text()))
    result={'results':results,'missing':missing,'case_count':len(results),'required':len(tasks()),'performance_parity':[]}
    if missing:write(root/'INCOMPLETE.json',result);raise SystemExit(2)
    for row in results:
        if row['task']['kind']!='performance':continue
        task=row['task'];reference=next(t for t in tasks() if t['kind']=='performance' and t['capacity']==task['capacity'] and t['config']==task['config'] and t['layout']=='packed_split' and t['repeat']==task['repeat'])
        values=np.load(root/'results'/task['id']/'losses.npy');ref=np.load(root/'results'/reference['id']/'losses.npy')
        assert values.shape==(3072,) and np.isfinite(values).all()
        assert hashlib.sha256((root/'results'/task['id']/'losses.npy').read_bytes()).hexdigest()==row['losses_sha256']
        error=float(np.max(np.abs(values-ref)));result['performance_parity'].append({'id':task['id'],'max_ce_difference_vs_packed_split':error,'passed':error<.003})
    historical=json.loads((root/'manifest.json').read_text())['historical_outputs']
    result['historical_reproduction']=[]
    for row in results:
        task=row['task']
        if task['kind']!='performance' or task['capacity']!=1024:continue
        label={'packed_native':'static_physical','packed_split':'packed_split','separate':'static_virtual','packed_arena':'packed_split'}[task['layout']]
        pin=historical[label];raw=Path(pin['path']);assert hashlib.sha256(raw.read_bytes()).hexdigest()==pin['sha256']
        old=np.load(raw);values=np.load(root/'results'/task['id']/'losses.npy')
        error=float(np.max(np.abs(values-old)));result['historical_reproduction'].append({'id':task['id'],'max_target_ce_error':error,'passed':error<.003})
    result['all_original_ce_gates_passed']=all(x['passed'] for x in result['performance_parity']) and all(x['original_target_ce_gate_passed'] for x in results if x['task']['kind']=='oracle')
    result['all_historical_reproductions_passed']=all(x['passed'] for x in result['historical_reproduction'])
    result['all_additional_full_logit_gates_passed']=all(x['additional_strict_full_logit_gate_passed'] for x in results if x['task']['kind']=='oracle')
    write(root/'statistics.json',result)
    if not result['all_original_ce_gates_passed'] or not result['all_historical_reproductions_passed']:
        write(root/'FAILED_ORIGINAL_CE.json',{'performance':result['performance_parity'],'historical':result['historical_reproduction']})
        raise SystemExit(2)
    (root/'REPORT.md').write_text('# Extensive verification completed\n\nSee statistics.json for all93 cases, new independent oracle results, exact cache-storage mapping/internal allocator slack, boundary/configuration/arena controls and full-model reproduction. Gate failures, if any, remain explicitly flagged.\n')
    print('AUDIT_REPORT_COMPLETE',result['all_original_ce_gates_passed'],result['all_additional_full_logit_gates_passed'],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['all','worker','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--task');a=p.parse_args()
    if a.mode=='report':return report(a.root)
    assert os.environ.get('SLURM_JOB_ID')
    if a.mode=='all':
        for name,digest in json.loads((a.root/'source-sha256.json').read_text()).items():assert hashlib.sha256((a.root/'release'/name).read_bytes()).hexdigest()==digest
        for filename,digest in json.loads((a.root/'manifest.json').read_text())['assets'].items():
            h=hashlib.sha256()
            with open(filename,'rb') as f:
                for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
            assert h.hexdigest()==digest
        for task in tasks():
            path=a.root/'results'/task['id']/'complete.json'
            if path.exists():
                assert json.loads(path.read_text())['task']==task
                print('REUSED_AUDIT_CASE',task['id'],flush=True);continue
            env=os.environ.copy();env.pop('PYTORCH_CUDA_ALLOC_CONF',None)
            if task['config']=='max64':env['PYTORCH_CUDA_ALLOC_CONF']='max_split_size_mb:64'
            write(a.root/'active-task.json',task)
            subprocess.run([sys.executable,__file__,'worker','--root',str(a.root),'--task',json.dumps(task)],env=env,check=True)
        return report(a.root)
    torch.set_num_threads(4);task=json.loads(a.task)
    {'oracle':oracle,'allocate':allocate,'performance':performance}[task['kind']](a.root,task)


if __name__=='__main__':main()
