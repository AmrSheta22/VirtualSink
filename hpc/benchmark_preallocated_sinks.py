"""Fresh-process end-to-end comparison of dynamic and static prefix KV."""
import argparse,gc,hashlib,json,math,os,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from benchmark_sink_fragmentation import memory,snapshot,metadata,write,inference

VARIANTS=['physical','virtual','static_physical','static_virtual']


@torch.no_grad()
def static_inference(root,variant,repeat):
    from run_prefix_kv import load,ASSETS
    from virtualsink.uptraining.prefix_kv import capture
    from virtualsink.uptraining.preallocated_prefix_kv import PreallocatedPrefixKVDecoder
    folder=root/'results'/('inference-'+variant+'-'+str(repeat));folder.mkdir()
    with np.load(ASSETS/'data/pythia28-test.npz') as data:tokens=data['book000'][:3077].astype('<i8',copy=True)
    ids=torch.tensor(tokens,device='cuda');model=load()
    for p in model.parameters():p.requires_grad_(False)
    pairs=capture(model,ids[:4]);decoder=PreallocatedPrefixKVDecoder(model,pairs,1024)
    del pairs
    pointers=[t.data_ptr() for pair in decoder.cache for t in pair]
    prefix=[(k[:,:,:4].clone(),v[:,:,:4].clone()) for k,v in decoder.cache]
    # Avoid retaining duplicate GPU prefix tensors in the measurement.
    prefix=[(k.cpu(),v.cpu()) for k,v in prefix]
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    before=memory();samples=[];losses=[];steady=None;started=time.perf_counter()
    for j in range(3072):
        logits=decoder.step(ids[j+4]);ce=float(torch.nn.functional.cross_entropy(logits[None],ids[j+5:j+6]))
        assert math.isfinite(ce);losses.append(ce)
        if j+1 in [1,16,64,256,512,1020,1021,1024,1280,1536,2048,2560,3072]:
            torch.cuda.synchronize();samples.append({'predictions':j+1,'elapsed_seconds':time.perf_counter()-started,**memory()})
            assert pointers==[t.data_ptr() for pair in decoder.cache for t in pair]
            write(folder/'progress.json',samples[-1]);print('PROGRESS',variant,repeat,j+1,flush=True)
        if j+1==2048:
            torch.cuda.synchronize();steady=(time.perf_counter(),memory())
    torch.cuda.synchronize();elapsed=time.perf_counter()-started;steady_seconds=time.perf_counter()-steady[0]
    # Read memory and snapshots BEFORE the CPU prefix verification copies.
    after=memory();snap=snapshot(folder/'snapshot.json')
    for (k,v),(pk,pv) in zip(decoder.cache,prefix):
        assert torch.equal(k[:,:,:4].cpu(),pk) and torch.equal(v[:,:,:4].cpu(),pv)
    np.save(folder/'losses.npy',np.asarray(losses,dtype='<f8'))
    tensors=[t for pair in decoder.cache for t in pair]
    storages={t.storage().data_ptr():t.storage().nbytes() for t in tensors}
    row={'kind':'production_inference','variant':variant,'repeat':repeat,'metadata':metadata(),
         'input_ids_sha256':hashlib.sha256(tokens.tobytes()).hexdigest(),'predictions':3072,
         'cache_capacity':1024,'transient_capacity':1025,'before':before,'after':after,'samples':samples,
         'seconds':elapsed,'steady_1024_seconds':steady_seconds,'steady_before':steady[1],
         'steady_predictions_per_second':1024/steady_seconds,'cache_logical_bytes':decoder.logical_saved_bytes(),
         'cache_backing_storage_bytes':sum(storages.values()),'snapshot':snap,'storage_pointers_unchanged':True,
         'prefix_unchanged':True,'backend':'shared packed raw-KV circular buffer for both static labels; identical math',
         'limitations':'RoPE and attention still create temporaries; only KV cache allocation is removed. Ring ordering changes summation order after wrapping.'}
    write(folder/'complete.json',row);print('COMPLETE',variant,repeat,flush=True)


def report(root):
    manifest=json.loads((root/'manifest.json').read_text());rows=[];gates=[]
    for repeat in range(3):
        reference=np.load(root/'results'/('inference-physical-'+str(repeat))/'losses.npy')
        for variant in VARIANTS:
            folder=root/'results'/('inference-'+variant+'-'+str(repeat))
            row=json.loads((folder/'complete.json').read_text());values=np.load(folder/'losses.npy')
            assert values.shape==(3072,) and np.isfinite(values).all()
            assert row['input_ids_sha256']==manifest['input_ids_sha256']
            error=float(np.max(np.abs(values-reference)))
            gates.append({'variant':variant,'repeat':repeat,'max_target_ce_error':error,'passed':error<.003})
            rows.append(row)
    result={'results':rows,'parity':gates,'passed':all(g['passed'] for g in gates),
            'scope':'Static physical and virtual labels deliberately use the SAME packed ring backend and identical raw prefix KV. This isolates an equal cache-engineering opportunity, not an architectural difference. No training, same3072 targets,3fresh-process repetitions. Native K80 allocator only.'}
    write(root/'statistics.json',result)
    if not result['passed']:
        write(root/'FAILED_PARITY.json',gates);raise SystemExit(2)
    lines=['# End-to-end preallocated KV benchmark','',result['scope'],'',
           '|Decoder|Peak allocated MiB|Peak reserved MiB|Peak inactive split MiB|End inactive split MiB|Steady tok/s|',
           '|---|---:|---:|---:|---:|---:|']
    for variant in VARIANTS:
        group=[r for r in rows if r['variant']==variant]
        vals=[statistics.median(r['after'][key] for r in group)/2**20 for key in ['allocated_bytes.all.peak','reserved_bytes.all.peak','inactive_split_bytes.all.peak','inactive_split_bytes.all.current']]
        lines.append('|{}|{}|{:.3f}|'.format(variant,'|'.join('{:.3f}'.format(x) for x in vals),statistics.median(r['steady_predictions_per_second'] for r in group)))
    lines+=['','Cache storage is static, attention/RoPE temporaries are not. Output gate: every target CE within.003 of dynamic retained-prefix, including eviction and ring wraparound. No thresholds relaxed. Reserved slack is not alone fragmentation. No serving capacity, modern accelerator or general model-family claim.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['all','worker','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--variant');p.add_argument('--repeat',type=int,default=0);a=p.parse_args()
    if a.mode=='report':return report(a.root)
    assert os.environ.get('SLURM_JOB_ID')
    if a.mode=='all':
        expected=json.loads((a.root/'source-sha256.json').read_text())
        for name,digest in expected.items():assert hashlib.sha256((a.root/'release'/name).read_bytes()).hexdigest()==digest
        manifest=json.loads((a.root/'manifest.json').read_text())
        for name,digest in manifest['assets'].items():
            h=hashlib.sha256()
            with open(name,'rb') as f:
                for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
            assert h.hexdigest()==digest
        for repeat in range(3):
            variants=VARIANTS[repeat:]+VARIANTS[:repeat]
            for variant in variants:
                subprocess.run([sys.executable,__file__,'worker','--root',str(a.root),'--variant',variant,'--repeat',str(repeat)],check=True)
        return report(a.root)
    torch.set_num_threads(4)
    if a.variant.startswith('static'):static_inference(a.root,a.variant,a.repeat)
    else:inference(a.root,a.variant,a.repeat)


if __name__=='__main__':main()
