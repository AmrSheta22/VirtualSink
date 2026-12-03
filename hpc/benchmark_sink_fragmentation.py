"""Allocator benchmark: production inference and allocation-only layout controls."""
import argparse, gc, hashlib, json, math, os, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def memory():
    s = torch.cuda.memory_stats()
    keys = ['allocated_bytes.all.current', 'allocated_bytes.all.peak',
            'reserved_bytes.all.current', 'reserved_bytes.all.peak',
            'inactive_split_bytes.all.current', 'inactive_split_bytes.all.peak',
            'allocation.all.allocated', 'allocation.all.freed',
            'segment.all.allocated', 'segment.all.freed',
            'num_alloc_retries', 'num_ooms']
    return {key:s.get(key, None) for key in keys}


def snapshot(path):
    raw = torch.cuda.memory_snapshot()
    write(path, raw)
    blocks = [b for segment in raw for b in segment['blocks'] if b['state']=='inactive']
    holes = [b for segment in raw if any(x['state']!='inactive' for x in segment['blocks'])
             for b in segment['blocks'] if b['state']=='inactive']
    return {'inactive_blocks':len(blocks), 'inactive_bytes':sum(b['size'] for b in blocks),
            'largest_inactive_block':max([b['size'] for b in blocks] or [0]),
            'holes_in_partly_active_segments':len(holes),
            'hole_bytes_in_partly_active_segments':sum(b['size'] for b in holes),
            'largest_hole_in_partly_active_segments':max([b['size'] for b in holes] or [0])}


class Cache:
    """Retention-only control, with identical prefix and chronological recent KV.

    Static variants use a ring; no attention or CUDA kernel speed claim follows.
    Dynamic virtual views intentionally retain the underlying append allocation,
    just as production PrefixKVDecoder does.
    """
    def __init__(self, layout, prefix, capacity=1024):
        self.layout, self.capacity = layout, capacity
        self.prefix = tuple(t.clone() for t in prefix)
        self.recent = capacity-4
        self.count = self.offset = 0
        self.current = None
        if layout.startswith('static'):
            shape = list(prefix[0].shape)
            shape[2] = capacity if layout.endswith('physical') else self.recent
            self.buffer = tuple(torch.empty(shape, device=prefix[0].device) for _ in range(2))
            if layout.endswith('physical'):
                for b,p in zip(self.buffer,self.prefix): b[:,:,:4].copy_(p)
                self.prefix = tuple(b[:,:,:4] for b in self.buffer)
        elif layout == 'dynamic_physical':
            self.current = self.prefix

    def append(self, incoming):
        n = incoming[0].shape[2]
        if self.layout.startswith('dynamic'):
            joined = incoming if self.current is None else tuple(torch.cat((a,b),2) for a,b in zip(self.current,incoming))
            if self.layout.endswith('physical'):
                self.current = tuple(torch.cat((t[:,:,:4], t[:,:,-self.recent:]),2) if t.shape[2]>self.capacity else t for t in joined)
                self.prefix = tuple(t[:,:,:4] for t in self.current)
            else:
                self.current = tuple(t[:,:,-self.recent:] for t in joined)
        else:
            start = 4 if self.layout.endswith('physical') else 0
            for dest, src in zip(self.buffer, incoming):
                first = min(n, self.recent-self.offset)
                dest[:,:,start+self.offset:start+self.offset+first].copy_(src[:,:,:first])
                if first<n: dest[:,:,start:start+n-first].copy_(src[:,:,first:])
            self.offset = (self.offset+n)%self.recent
        self.count = min(self.recent,self.count+n)

    def logical(self):
        if self.layout == 'dynamic_physical': return self.current
        if self.layout == 'dynamic_virtual':
            return tuple(torch.cat((p,t),2) for p,t in zip(self.prefix,self.current))
        start = 4 if self.layout.endswith('physical') else 0
        result = []
        for b,p in zip(self.buffer,self.prefix):
            real = b[:,:,start:start+self.recent]
            if self.count < self.recent: real = real[:,:,:self.count]
            elif self.offset: real = torch.cat((real[:,:,self.offset:],real[:,:,:self.offset]),2)
            result.append(torch.cat((p,real),2))
        return tuple(result)


def layout_gate(device):
    torch.manual_seed(72)
    prefix = tuple(torch.randn(1,2,4,8,device=device) for _ in range(2))
    variants = [Cache(name,prefix,capacity=32) for name in ['dynamic_physical','dynamic_virtual','static_physical','static_virtual']]
    expected = prefix
    for n in [1,7,13,2,17,3,9,1]:
        incoming = tuple(torch.randn(1,2,n,8,device=device) for _ in range(2))
        joined = tuple(torch.cat((a,b),2) for a,b in zip(expected,incoming))
        expected = tuple(torch.cat((t[:,:,:4],t[:,:,-28:]),2) if t.shape[2]>32 else t for t in joined)
        for variant in variants:
            variant.append(incoming)
            for a,b in zip(variant.logical(), expected):
                assert torch.equal(a,b), variant.layout
    return {'cache_retention_exact':True, 'variable_chunk_wraparound':True}


def metadata():
    return {'torch':torch.__version__, 'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(), 'host':os.uname().nodename,
            'slurm_job':os.environ.get('SLURM_JOB_ID'),
            'allocator_config':os.environ.get('PYTORCH_CUDA_ALLOC_CONF','<default>'),
            'precision':'float32', 'fresh_process':True}


@torch.no_grad()
def micro(root, variant, workload, repeat):
    gate = layout_gate('cuda')
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    directory = root/'results'/('micro-'+variant+'-'+workload+'-'+str(repeat))
    directory.mkdir()
    torch.manual_seed(1729)
    # Four independent requests, each tensor combines four layers for affordable
    # allocation stress. It is explicitly not full-model serving/batching.
    prefixes = [tuple(torch.randn(4,16,4,64,device='cuda') for _ in range(2)) for _ in range(4)]
    caches = [Cache(variant,prefix) for prefix in prefixes]
    del prefixes
    for index, cache in enumerate(caches):
        size = 1020 if workload=='fixed' else [1,193,511,1017][index]
        # Prefill in <=64 chunks, so both ring layouts see valid appends.
        for start in range(0,size,64):
            incoming=tuple(torch.zeros((4,16,min(64,size-start),64),device='cuda') for _ in range(2))
            cache.append(incoming)
        del incoming
    del cache
    samples = []
    torch.cuda.synchronize();started = time.perf_counter()
    for step in range(768):
        n = 1 if workload=='fixed' else [1,7,31,3,64,17][step%6]
        index = step%4
        # Recycle requests with unequal lifetimes in the variable-size workload.
        if workload=='variable' and step and step%97==0:
            prefix = caches[index].prefix
            caches[index] = Cache(variant,prefix)
            del prefix
        incoming = tuple(torch.full((4,16,n,64), float(step),device='cuda') for _ in range(2))
        caches[index].append(incoming)
        del incoming
        if step%64==0: samples.append({'step':step, **memory()})
    torch.cuda.synchronize();seconds = time.perf_counter()-started
    result = {'kind':'cache_retention_only', 'layout':variant, 'workload':workload,
              'repeat':repeat, 'metadata':metadata(), 'gate':gate, 'steps':768,
              'seconds':seconds,'memory':memory(), 'samples':samples,
              'snapshot':snapshot(directory/'snapshot.json')}
    write(directory/'complete.json',result)
    print('MICRO_COMPLETE',variant,workload,repeat,seconds,flush=True)


@torch.no_grad()
def inference(root, variant, repeat):
    from run_prefix_kv import load, ASSETS
    from virtualsink.uptraining.neox_streaming import NeoXDecoder
    from virtualsink.uptraining.prefix_kv import capture, install, PrefixKVDecoder
    directory = root/'results'/('inference-'+variant+'-'+str(repeat));directory.mkdir()
    with np.load(ASSETS/'data/pythia28-test.npz') as data: tokens = data['book000'][:3077].astype('<i8',copy=True)
    ids = torch.tensor(tokens,device='cuda');model = load()
    for p in model.parameters(): p.requires_grad_(False)
    if variant=='physical':
        decoder = NeoXDecoder(model,capacity=1024,prefix=4,rebase=True)
        for token in ids[:4]:decoder.step(token)
    else:
        pairs = capture(model,ids[:4]);install(model,pairs,1024)
        for p in model.parameters():p.requires_grad_(False)
        del pairs
        decoder = PrefixKVDecoder(model,1024)
    # All initial temporaries released before measurement, but no empty_cache
    # during decoding. This identical one-time cleanup is recorded.
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = memory();samples = [];losses = [];steady = None
    started = time.perf_counter()
    for j in range(3072):
        logits = decoder.step(ids[j+4])
        ce = float(torch.nn.functional.cross_entropy(logits[None],ids[j+5:j+6]))
        assert math.isfinite(ce);losses.append(ce)
        if j+1 in [1,16,64,256,512,1020,1021,1024,1280,1536,2048,2560,3072]:
            torch.cuda.synchronize()
            samples.append({'predictions':j+1,'elapsed_seconds':time.perf_counter()-started,**memory()})
            write(directory/'progress.json',samples[-1]);print('PROGRESS',variant,repeat,j+1,flush=True)
        if j+1==2048:
            torch.cuda.synchronize();steady=(time.perf_counter(),memory())
    torch.cuda.synchronize();elapsed=time.perf_counter()-started
    steady_seconds=time.perf_counter()-steady[0]
    np.save(directory/'losses.npy',np.asarray(losses,dtype='<f8'))
    # Retained cache storage can exceed logical elements when a slice holds a
    # larger append allocation; include actual backing storage and aliasing.
    tensors = [t for pair in decoder.cache for t in pair]
    if variant=='virtual':
        tensors += [t for l in model.gpt_neox.layers for t in (l.attention.virtual_keys,l.attention.virtual_values)]
    storages = {t.storage().data_ptr():t.storage().nbytes() for t in tensors}
    result={'kind':'production_inference','variant':variant,'repeat':repeat,'metadata':metadata(),
            'input_ids_sha256':hashlib.sha256(tokens.tobytes()).hexdigest(),
            'predictions':3072,'prefix':'same first four article token KV, sequential capture',
            'cache_capacity':1024,'transient_capacity':1025,'before':before,'after':memory(),
            'samples':samples,'seconds':elapsed,'steady_1024_seconds':steady_seconds,
            'steady_before':steady[1], 'steady_predictions_per_second':1024/steady_seconds,
            'cache_logical_bytes':sum(t.numel()*t.element_size() for t in tensors),
            'cache_backing_storage_bytes':sum(storages.values()),
            'snapshot':snapshot(directory/'snapshot.json')}
    write(directory/'complete.json',result)
    print('INFERENCE_COMPLETE',variant,repeat,elapsed,flush=True)


def report(root):
    rows = [json.loads(p.read_text()) for p in sorted((root/'results').glob('*/complete.json'))]
    assert len(rows)==30, len(rows)
    gates=[]
    for repeat in range(3):
        a=np.load(root/'results'/('inference-physical-'+str(repeat))/'losses.npy')
        b=np.load(root/'results'/('inference-virtual-'+str(repeat))/'losses.npy')
        error=float(np.max(np.abs(a-b)))
        gates.append({'repeat':repeat,'max_target_ce_difference':error,'passed':error<.003})
    result={'results':rows,'output_parity':gates,'all_output_parity_passed':all(g['passed'] for g in gates),
            'scope':'Production paths differ in attention operations, so timing/allocation differences are implementation-specific. Microbenchmarks isolate retention layout and preallocation but perform no attention. Four shared slots have equal logical KV payload. Reserved minus allocated is cache slack, not by itself fragmentation. No serving capacity/OOM or cross-GPU claim.'}
    write(root/'statistics.json',result)
    if not result['all_output_parity_passed']:
        write(root/'FAILED_PARITY.json',result['output_parity']);raise SystemExit(2)
    lines=['# Virtual KV versus retained-prefix allocator benchmark','',result['scope'],'',
           '|Path|Peak allocated MiB (median)|Peak reserved MiB (median)|Peak inactive split MiB (median)|Steady tokens/s (median)|',
           '|---|---:|---:|---:|---:|']
    for variant in ['physical','virtual']:
        group=[r for r in rows if r['kind']=='production_inference' and r['variant']==variant]
        get=lambda key:statistics.median(r['after'][key] for r in group)/2**20
        lines.append('|{}|{:.3f}|{:.3f}|{:.3f}|{:.3f}|'.format(variant,get('allocated_bytes.all.peak'),get('reserved_bytes.all.peak'),get('inactive_split_bytes.all.peak'),statistics.median(r['steady_predictions_per_second'] for r in group)))
    lines+=['','See statistics.json for all repetitions, growth/steady samples, allocator allocation/free counts, retries/OOMs, snapshot hole distributions and retention-only controls. A small/no fragmentation difference is a valid outcome; no improvement is presumed.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('REPORT_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['all','inference','micro','report']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--variant');p.add_argument('--workload');p.add_argument('--repeat',type=int,default=0);a=p.parse_args()
    if a.mode=='report':return report(a.root)
    assert os.environ.get('SLURM_JOB_ID'), 'GPU benchmark must run under Slurm'
    if a.mode=='all':
        # Every case in a clean process. Alternate inference order by repetition.
        for repeat in range(3):
            for variant in (['physical','virtual'] if repeat%2==0 else ['virtual','physical']):
                subprocess.run([sys.executable,__file__,'inference','--root',str(a.root),'--variant',variant,'--repeat',str(repeat)],check=True)
        for repeat in range(3):
            for workload in ['fixed','variable']:
                variants=['dynamic_physical','dynamic_virtual','static_physical','static_virtual']
                if repeat%2:variants.reverse()
                for variant in variants:
                    subprocess.run([sys.executable,__file__,'micro','--root',str(a.root),'--variant',variant,'--workload',workload,'--repeat',str(repeat)],check=True)
        return report(a.root)
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    if a.mode=='inference':inference(a.root,a.variant,a.repeat)
    else:micro(a.root,a.variant,a.workload,a.repeat)


if __name__=='__main__':main()
