"""Bounded no-checkpoint-I/O timing verification after the 93-case audit."""
import argparse,gc,hashlib,json,math,os,random,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from verify_distinct_sinks import PackedArenaDecoder,cache_tensors,prefixes,telemetry,mapping
from benchmark_sink_fragmentation import memory,metadata,write
from virtualsink.uptraining.prefix_kv import capture
from virtualsink.uptraining.preallocated_prefix_kv import PreallocatedPrefixKVDecoder
from virtualsink.uptraining.distinct_preallocated_kv import PackedSplitAttentionDecoder,SeparateVirtualKVDecoder


def plan():
    cases=[{'id':name+'-'+str(repeat),'layout':name,'repeat':repeat} for repeat in range(3)
           for name in ['packed_native','packed_split','separate','packed_arena']]
    random.Random(9330).shuffle(cases);return cases


@torch.no_grad()
def worker(root,case):
    from run_prefix_kv import load,ASSETS
    folder=root/'results'/case['id'];folder.mkdir()
    with np.load(ASSETS/'data/pythia28-test.npz') as f:tokens=f['book000'][:3077].astype('<i8',copy=True)
    ids=torch.tensor(tokens,device='cuda');model=load()
    for p in model.parameters():p.requires_grad_(False)
    pairs=capture(model,ids[:4]);cls={'packed_native':PreallocatedPrefixKVDecoder,'packed_split':PackedSplitAttentionDecoder,'separate':SeparateVirtualKVDecoder,'packed_arena':PackedArenaDecoder}[case['layout']]
    decoder=cls(model,pairs,1024);del pairs
    immutable=[(k.cpu().clone(),v.cpu().clone()) for k,v in prefixes(decoder)]
    pointers=[t.data_ptr() for t in cache_tensors(decoder)]
    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    begin.record();end.record();torch.cuda.synchronize()
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    losses=[]
    write(folder/'status.json',{'phase':'warmup','predictions':0});print('TIMING_WARMUP',case['id'],flush=True)
    for i in range(2048):
        logits=decoder.step(ids[i+4]);ce=float(torch.nn.functional.cross_entropy(logits[None],ids[i+5:i+6]));assert math.isfinite(ce);losses.append(ce)
    torch.cuda.synchronize();before=memory();gpu_before=telemetry()
    write(folder/'status.json',{'phase':'measuring_without_io','warmup_predictions':2048,'timed_predictions':1024})
    print('TIMING_BLOCK_BEGIN',case['id'],flush=True)
    torch.cuda.synchronize();begin.record();started=time.perf_counter()
    # No logging, file writes, snapshots, telemetry, allocator queries or
    # intentional sleeps in this entire timed region. Target CE/item remains
    # identical across methods and deliberately part of end-to-end latency.
    for i in range(2048,3072):
        logits=decoder.step(ids[i+4]);ce=float(torch.nn.functional.cross_entropy(logits[None],ids[i+5:i+6]));assert math.isfinite(ce);losses.append(ce)
    end.record();torch.cuda.synchronize();seconds=time.perf_counter()-started
    event_ms=begin.elapsed_time(end)
    after=memory();raw=torch.cuda.memory_snapshot();write(folder/'snapshot.json',raw)
    gpu_after=telemetry()
    assert pointers==[t.data_ptr() for t in cache_tensors(decoder)]
    for (k,v),(pk,pv) in zip(prefixes(decoder),immutable):assert torch.equal(k.cpu(),pk) and torch.equal(v.cpu(),pv)
    np.save(folder/'losses.npy',np.asarray(losses,dtype='<f8'))
    result={'case':case,'metadata':metadata(),'predictions':3072,'warmup_predictions':2048,'timed_predictions':1024,
            'wall_seconds':seconds,'cuda_stream_event_ms':event_ms,'wall_tokens_per_second':1024/seconds,
            'cuda_stream_event_tokens_per_second':1024/(event_ms/1000),'before':before,'after':after,
            'storage_mapping':mapping(cache_tensors(decoder),raw),'input_ids_sha256':hashlib.sha256(tokens.tobytes()).hexdigest(),
            'losses_sha256':hashlib.sha256((folder/'losses.npy').read_bytes()).hexdigest(),'prefix_and_pointers_unchanged':True,
            'telemetry_before':gpu_before,'telemetry_after':gpu_after,
            'scope':'CUDA stream elapsed time includes host-launch idle gaps; not a sum of isolated kernel times. No I/O inside timed region.'}
    write(folder/'complete.json',result);write(folder/'status.json',{'phase':'complete'});print('TIMING_COMPLETE',case['id'],seconds,event_ms,flush=True)


def report(root):
    manifest=json.loads((root/'manifest.json').read_text());rows=[];checks=[]
    for case in plan():
        folder=root/'results'/case['id'];row=json.loads((folder/'complete.json').read_text());values=np.load(folder/'losses.npy')
        assert values.shape==(3072,) and np.isfinite(values).all()
        assert row['input_ids_sha256']==manifest['input_ids_sha256'] and row['case']==case
        assert hashlib.sha256((folder/'losses.npy').read_bytes()).hexdigest()==row['losses_sha256']
        label={'packed_native':'static_physical','packed_split':'packed_split','separate':'static_virtual','packed_arena':'packed_split'}[case['layout']]
        pin=manifest['historical_outputs'][label];path=Path(pin['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==pin['sha256']
        error=float(np.max(np.abs(values-np.load(path))));checks.append({'case':case['id'],'max_historical_ce_error':error,'passed':error<.003});rows.append(row)
    result={'results':rows,'checks':checks,'all_original_ce_gates_passed':all(c['passed'] for c in checks),'summary':{}}
    for name in ['packed_native','packed_split','separate','packed_arena']:
        group=[r for r in rows if r['case']['layout']==name];speeds=[r['wall_tokens_per_second'] for r in group]
        result['summary'][name]={'wall_speeds':speeds,'median':statistics.median(speeds),'min':min(speeds),'max':max(speeds),
                                  'cuda_stream_speeds':[r['cuda_stream_event_tokens_per_second'] for r in group]}
    write(root/'statistics.json',result)
    if not result['all_original_ce_gates_passed']:
        write(root/'FAILED_ORIGINAL_CE.json',checks)
        raise SystemExit(2)
    (root/'REPORT.md').write_text('# No-I/O timing follow-up complete\n\nTwelve fresh-process cases, no diagnostic I/O in timed blocks; see statistics.json. No original threshold changed.\n')
    print('TIMING_REPORT_COMPLETE',result['all_original_ce_gates_passed'],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['all','worker','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--case');a=p.parse_args()
    if a.mode=='report':return report(a.root)
    assert os.environ.get('SLURM_JOB_ID')
    if a.mode=='all':
        for name,digest in json.loads((a.root/'source-sha256.json').read_text()).items():assert hashlib.sha256((a.root/'release'/name).read_bytes()).hexdigest()==digest
        for filename,digest in json.loads((a.root/'manifest.json').read_text())['assets'].items():
            h=hashlib.sha256()
            with open(filename,'rb') as f:
                for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
            assert h.hexdigest()==digest
        for case in plan():
            folder=a.root/'results'/case['id']
            if (folder/'complete.json').exists():assert json.loads((folder/'complete.json').read_text())['case']==case;continue
            write(a.root/'active-task.json',case)
            subprocess.run([sys.executable,__file__,'worker','--root',str(a.root),'--case',json.dumps(case)],check=True)
        return report(a.root)
    torch.set_num_threads(4);worker(a.root,json.loads(a.case))


if __name__=='__main__':main()
