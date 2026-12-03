"""Paired variable-capacity VRAM trace replay, model resident, no training."""
import argparse,gc,hashlib,json,math,os,random,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from variable_kv_trace import state_hash,TOKEN_BYTES
from benchmark_sink_fragmentation import memory,metadata,write

LAYOUTS=['packed','separate','packed_arena']


class RequestCache:
    def __init__(self,layout,pairs,capacity,rid,reuse_memory=None):
        self.layout=layout;self.capacity=capacity;self.rid=rid;self.slots=pairs[0][0].shape[1]
        self.recent=capacity-self.slots;self.ring=self.recent+1;self.count=0;self.write=0;self.total=0
        self.cache=[];self.memory=[]
        k=pairs[0][0];layers=len(pairs);h=k.shape[0];d=k.shape[-1]
        if layout=='packed_arena':
            self.arena=torch.empty((layers,2,1,h,capacity+1,d),device=k.device,dtype=k.dtype)
        for layer,(pk,pv) in enumerate(pairs):
            if layout=='separate':
                self.memory.append(reuse_memory[layer] if reuse_memory is not None else (pk[None].clone(),pv[None].clone()))
                bank=tuple(torch.empty((1,h,self.ring,d),device=k.device,dtype=k.dtype) for _ in range(2))
            else:
                bank=(self.arena[layer,0],self.arena[layer,1]) if layout=='packed_arena' else tuple(torch.empty((1,h,capacity+1,d),device=k.device,dtype=k.dtype) for _ in range(2))
                bank[0][:,:,:self.slots].copy_(pk[None]);bank[1][:,:,:self.slots].copy_(pv[None])
            self.cache.append(bank)

    def prefixes(self):
        return self.memory if self.layout=='separate' else [(k[:,:,:self.slots],v[:,:,:self.slots]) for k,v in self.cache]

    def real(self,layer):
        k,v=self.cache[layer];offset=0 if self.layout=='separate' else self.slots
        return k[:,:,offset:],v[:,:,offset:]

    @torch.no_grad()
    def append(self,n):
        # The values encode request and chronological token ID exactly in
        # FP32; no actual language-model output is inferred from this replay.
        keep=min(n,self.ring);start=self.total+n-keep
        column=torch.arange(start,start+keep,device=self.cache[0][0].device,dtype=torch.float32)+self.rid*32768
        negative=-column
        begin=(self.write+n-keep)%self.ring;first=min(keep,self.ring-begin)
        for layer in range(len(self.cache)):
            key,value=self.real(layer)
            key[:,:,begin:begin+first].copy_(column[:first][None,None,:,None]);value[:,:,begin:begin+first].copy_(negative[:first][None,None,:,None])
            if first<keep:
                key[:,:,:keep-first].copy_(column[first:][None,None,:,None]);value[:,:,:keep-first].copy_(negative[first:][None,None,:,None])
        self.total+=n;self.write=(self.write+n)%self.ring;self.count=min(self.recent,self.count+n)

    @torch.no_grad()
    def resized(self,capacity):
        pairs=[(k[0],v[0]) for k,v in self.prefixes()]
        other=RequestCache(self.layout,pairs,capacity,self.rid,self.memory if self.layout=='separate' else None)
        keep=min(self.count,other.recent);start=(self.write-keep)%self.ring;first=min(keep,self.ring-start)
        for layer in range(len(self.cache)):
            k,v=self.real(layer);nk,nv=other.real(layer)
            nk[:,:,:first].copy_(k[:,:,start:start+first]);nv[:,:,:first].copy_(v[:,:,start:start+first])
            if first<keep:
                nk[:,:,first:keep].copy_(k[:,:,:keep-first]);nv[:,:,first:keep].copy_(v[:,:,:keep-first])
        other.count=keep;other.write=keep%other.ring;other.total=self.total
        return other

    @torch.no_grad()
    def validate(self,pairs,full=False):
        for layer in (range(len(self.cache)) if full else [0,len(self.cache)-1]):
            pk,pv=self.prefixes()[layer];original_k,original_v=pairs[layer]
            assert torch.equal(pk[0],original_k) and torch.equal(pv[0],original_v)
            key,value=self.real(layer)
            positions=(torch.arange(self.count,device=key.device)+self.write-self.count)%self.ring
            # After shrinking then growing, only retained content survives.
            expected=torch.arange(self.total-self.count,self.total,device=key.device,dtype=torch.float32)+self.rid*32768
            if full:
                actual_k=key.index_select(2,positions);actual_v=value.index_select(2,positions)
                assert torch.equal(actual_k,expected[None,None,:,None].expand_as(actual_k))
                assert torch.equal(actual_v,-expected[None,None,:,None].expand_as(actual_v))
            else:
                for head,coord in [(0,0),(-1,-1)]:
                    assert torch.equal(key[0,head,:,coord].index_select(0,positions),expected) and torch.equal(value[0,head,:,coord].index_select(0,positions),-expected)


def apply(event,requests,buffers,pairs,layout):
    op=event['op'];i=event['id']
    if op=='arrive':
        cache=RequestCache(layout,pairs,event['capacity'],i);cache.append(event['prefill']);requests[i]=cache
    elif op=='depart':del requests[i]
    elif op=='resize':requests[i]=requests[i].resized(event['capacity'])
    elif op=='append':requests[i].append(event['tokens'])
    elif op=='buffer_alloc':buffers[i]=torch.empty(event['bytes'],device=pairs[0][0].device,dtype=torch.uint8)
    elif op=='buffer_free':del buffers[i]
    else:raise ValueError(op)


def current_hash(requests,buffers):
    return state_hash({i:[c.capacity,c.count,c.total] for i,c in requests.items()},
                      {i:t.numel()*t.element_size() for i,t in buffers.items()})


def validate_requests(requests,pairs):
    for cache in requests.values():cache.validate(pairs)


def end_storage_map(requests,buffers,snapshot):
    from verify_distinct_sinks import mapping
    tensors=[]
    for cache in requests.values():
        tensors.extend(t for pair in cache.cache for t in pair)
        tensors.extend(t for pair in cache.memory for t in pair)
    cache_mapping=mapping(tensors,snapshot)
    buffer_mapping=mapping(list(buffers.values()),snapshot)
    return {'cache':cache_mapping,'background':buffer_mapping}


@torch.no_grad()
def replay(root,case):
    from run_prefix_kv import load,ASSETS
    from virtualsink.uptraining.prefix_kv import capture
    trace_file=root/'traces'/(case['trace']+'.json');trace=json.loads(trace_file.read_text())
    folder=root/'results'/case['id'];folder.mkdir()
    torch.use_deterministic_algorithms(True);torch.manual_seed(1729)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=load()
    for p in model.parameters():p.requires_grad_(False)
    with np.load(ASSETS/'data/pythia28-test.npz') as f:tokens=torch.tensor(f['book000'][:4],device='cuda')
    pairs=capture(model,tokens)
    assert len(pairs)==24 and all(tuple(k.shape)==(16,4,64) and tuple(v.shape)==(16,4,64) for k,v in pairs)
    prefix_digest=hashlib.sha256()
    for k,v in pairs:prefix_digest.update(k.cpu().numpy().tobytes());prefix_digest.update(v.cpu().numpy().tobytes())
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    baseline=memory();requests={};buffers={};samples=[];event_times=[];oom=None
    device_free,device_total=torch.cuda.mem_get_info()
    events_by_tick={}
    for event in trace['events']:events_by_tick.setdefault(event['tick'],[]).append(event)
    started=time.perf_counter()
    for tick in range(trace['ticks']):
        if tick==trace['warmup']:torch.cuda.reset_peak_memory_stats()
        try:
            for event in events_by_tick.get(tick,[]):
                torch.cuda.synchronize();begin=time.perf_counter()
                apply(event,requests,buffers,pairs,case['layout']);torch.cuda.synchronize()
                event_times.append({'tick':tick,'op':event['op'],'seconds':time.perf_counter()-begin})
            actual=current_hash(requests,buffers);assert actual==trace['checks'][tick]['state_sha256']
        except RuntimeError as error:
            if 'out of memory' not in str(error).lower():raise
            oom={'tick':tick,'event':event,'error':str(error),'memory':memory()};break
        row={'tick':tick,'state_sha256':actual,'requests':len(requests),**memory(),
             'logical_cache_bytes':trace['checks'][tick]['logical_cache_bytes'],
             'occupied_cache_bytes':trace['checks'][tick]['occupied_cache_bytes'],
             'backing_cache_bytes':trace['checks'][tick]['backing_cache_bytes'],
             'buffer_bytes':trace['checks'][tick]['buffer_bytes']}
        row['device_free_bytes'],row['device_total_bytes']=torch.cuda.mem_get_info()
        samples.append(row)
        if tick in [trace['warmup'],150,225,trace['ticks']-1]:write(folder/('snapshot-'+str(tick)+'.json'),torch.cuda.memory_snapshot())
        if tick%25==0:
            write(folder/'progress.json',{'tick':tick,'budget':trace['ticks'],'seconds':time.perf_counter()-started,'requests':len(requests)})
            print('TRACE_PROGRESS',case['id'],tick,flush=True)
    torch.cuda.synchronize();measured_seconds=time.perf_counter()-started;end=memory()
    end_snapshot=torch.cuda.memory_snapshot();write(folder/'snapshot-end.json',end_snapshot)
    storage_map=end_storage_map(requests,buffers,end_snapshot)
    # Validation may allocate small gather tensors: keep it outside ALL memory
    # measurements so diagnostic work cannot manufacture allocator differences.
    if oom is None:validate_requests(requests,pairs)
    # Do not clear allocator during the replay. Reclamation after drain is a
    # separately labeled diagnostic, outside measured samples.
    requests.clear();buffers.clear();gc.collect();torch.cuda.synchronize();drained=memory()
    torch.cuda.empty_cache();released=memory()
    write(folder/'samples.json',samples);write(folder/'event-latencies.json',event_times)
    result={'case':case,'trace_sha256':hashlib.sha256(trace_file.read_bytes()).hexdigest(),'metadata':metadata(),
            'source_manifest_sha256':hashlib.sha256((root/'source-sha256.json').read_bytes()).hexdigest(),
            'experiment_manifest_sha256':hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
            'fixed_prefix_sha256':prefix_digest.hexdigest(),'fixed_prefix_token_ids':tokens.cpu().tolist(),
            'baseline_device_free_bytes':device_free,'device_total_bytes':device_total,
            'baseline':baseline,'end':end,'samples':len(samples),'completed_trace':oom is None,'oom':oom,
            'end_storage_map':storage_map,
            'content_validation':'passed_final_live_requests' if oom is None else 'skipped_after_recorded_oom',
            'seconds':measured_seconds,'after_drain':drained,'after_empty_cache':released,
            'scope':'Model-resident allocation/retention replay, not full-model serving, token quality or throughput.'}
    write(folder/'complete.json',result);print('TRACE_COMPLETE',case['id'],len(samples),bool(oom),flush=True)


def plan(root):
    cases=[{'id':trace.stem+'--'+layout,'trace':trace.stem,'layout':layout}
           for trace in sorted((root/'traces').glob('*.json')) for layout in LAYOUTS]
    random.Random(2403).shuffle(cases);return cases


def summarize_contrast(trials,left,right,warmup):
    limit=min(len(trials[left]['samples']),len(trials[right]['samples']))
    selected={name:[s for s in trials[name]['samples'][:limit] if s['tick']>=warmup] for name in [left,right]}
    values={}
    for name,measurements in selected.items():
        holes=[s['inactive_split_bytes.all.current'] for s in measurements]
        values[name]={'mean_holes':float(np.mean(holes)) if holes else None,
                      'p95_holes':float(np.percentile(holes,95)) if holes else None,
                      'peak_reserved':max([s['reserved_bytes.all.peak'] for s in measurements] or [0]),
                      'peak_holes':max([s['inactive_split_bytes.all.peak'] for s in measurements] or [0])}
    return {'common_ticks':limit,'common_measured_ticks':len(selected[left]),'metrics':values,
            'right_minus_left_mean_holes_mib':(values[right]['mean_holes']-values[left]['mean_holes'])/2**20 if selected[left] else None}


def report(root):
    rows=[];paired=[]
    for case in plan(root):
        row=json.loads((root/'results'/case['id']/'complete.json').read_text());assert row['case']==case
        assert row['source_manifest_sha256']==hashlib.sha256((root/'source-sha256.json').read_bytes()).hexdigest()
        assert row['experiment_manifest_sha256']==hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()
        rows.append(row)
    for path in sorted((root/'traces').glob('*.json')):
        trace=json.loads(path.read_text());trials={}
        for layout in LAYOUTS:
            row=next(r for r in rows if r['case']['trace']==path.stem and r['case']['layout']==layout)
            assert row['trace_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
            samples=json.loads((root/'results'/row['case']['id']/'samples.json').read_text())
            for sample in samples:assert sample['state_sha256']==trace['checks'][sample['tick']]['state_sha256']
            trials[layout]={'row':row,'samples':samples}
        common=min(len(x['samples']) for x in trials.values());comparison={'trace':path.stem,'profile':trace['profile'],'tier':trace['tier'],'seed':trace['seed'],'common_ticks':common,'total_ticks':trace['ticks'],'layouts':{}}
        for layout,data in trials.items():
            measured=[s for s in data['samples'][:common] if s['tick']>=trace['warmup']]
            values=[s['inactive_split_bytes.all.current'] for s in measured]
            comparison['layouts'][layout]={'oom':data['row']['oom'] is not None,'trace_completed':data['row']['completed_trace'],'matched_samples':len(measured),
                'mean_inactive_split_bytes':float(np.mean(values)) if values else None,'p95_inactive_split_bytes':float(np.percentile(values,95)) if values else None,
                'peak_reserved_bytes_matched_samples':max([s['reserved_bytes.all.current'] for s in measured] or [0]),
                'measured_peak_reserved_bytes_full_trial':data['row']['end']['reserved_bytes.all.peak'],
                'mean_cache_backing_bytes':float(np.mean([s['backing_cache_bytes'] for s in measured])) if measured else None}
        comparison['contrasts']={}
        for left,right in [('packed','separate'),('packed_arena','separate'),('packed','packed_arena')]:
            comparison['contrasts'][left+'--'+right]=summarize_contrast(trials,left,right,trace['warmup'])
        paired.append(comparison)
    aggregates={}
    for contrast in ['packed--separate','packed_arena--separate','packed--packed_arena']:
        groups={'balanced_all':paired}
        groups.update({profile+'/'+tier:[p for p in paired if p['profile']==profile and p['tier']==tier]
                       for profile in ['short_chat','mixed','long_lived'] for tier in ['moderate','high']})
        aggregates[contrast]={}
        for label,group in groups.items():
            selected=[p for p in group if p['contrasts'][contrast]['right_minus_left_mean_holes_mib'] is not None]
            deltas=[p['contrasts'][contrast]['right_minus_left_mean_holes_mib'] for p in selected]
            by_seed={}
            for p in selected:by_seed.setdefault(p['seed'],[]).append(p['contrasts'][contrast]['right_minus_left_mean_holes_mib'])
            seed_values=list(by_seed.values())
            rng=np.random.RandomState(933013);boot=[]
            if seed_values:
                for _ in range(5000):
                    indices=rng.randint(0,len(seed_values),len(seed_values))
                    boot.append(float(np.mean([v for i in indices for v in seed_values[i]])))
            aggregates[contrast][label]={'all_traces':len(group),'estimable_traces':len(selected),
                'non_estimable_trace_ids':[p['trace'] for p in group if p not in selected],
                'mean_paired_hole_delta_mib':float(np.mean(deltas)) if deltas else None,
                'trace_seed_cluster_bootstrap95':np.percentile(boot,[2.5,97.5]).tolist() if boot else None,
                'negative_delta_traces':sum(d < -1/1024 for d in deltas),'positive_delta_traces':sum(d > 1/1024 for d in deltas),
                'ties_within1kib':sum(abs(d)<=1/1024 for d in deltas),
                'scope':'Right-minus-left; synthetic trace seeds, not production population or performance significance.'}
    result={'cases':rows,'paired_traces':paired,'aggregates':aggregates,'all90_cases_recorded':len(rows)==90,
            'scope':'Frozen synthetic traces, identical capacities/lifetimes/allocations each event across methods. OOMs are outcomes, not dropped trials. Common successful tick prefixes support paired comparisons.'}
    write(root/'statistics.json',result)
    (root/'REPORT.md').write_text('# Variable-capacity paired allocation replay complete\n\nSee statistics.json for all90cases/30pairedtraces, profile/tier/seed results, OOMs and matched-prefix metrics. No production serving/quality claim.\n')
    assert len(rows)==90 and len({r['fixed_prefix_sha256'] for r in rows})==1
    print('VARIABLE_TRACE_REPORT_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['all','worker','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--case');a=p.parse_args()
    if a.mode=='report':return report(a.root)
    assert os.environ.get('SLURM_JOB_ID')
    if a.mode=='all':
        for name,digest in json.loads((a.root/'source-sha256.json').read_text()).items():assert hashlib.sha256((a.root/'release'/name).read_bytes()).hexdigest()==digest
        manifest=json.loads((a.root/'manifest.json').read_text())
        for filename,digest in manifest['assets'].items():
            h=hashlib.sha256()
            with open(filename,'rb') as f:
                for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
            assert h.hexdigest()==digest
        for filename,digest in manifest['trace_files'].items():assert hashlib.sha256((a.root/filename).read_bytes()).hexdigest()==digest
        for case in plan(a.root):
            folder=a.root/'results'/case['id']
            if (folder/'complete.json').exists():assert json.loads((folder/'complete.json').read_text())['case']==case;continue
            write(a.root/'active-task.json',case)
            subprocess.run([sys.executable,__file__,'worker','--root',str(a.root),'--case',json.dumps(case)],check=True)
        return report(a.root)
    torch.set_num_threads(4);replay(a.root,json.loads(a.case))


if __name__=='__main__':main()
