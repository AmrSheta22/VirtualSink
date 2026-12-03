"""Distinct packed prefix versus separate virtual KV with matched-math control."""
import argparse,gc,hashlib,json,math,os,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from benchmark_sink_fragmentation import memory,snapshot,metadata,write,inference

VARIANTS=['physical','virtual','static_physical','static_virtual','packed_split']


@torch.no_grad()
def static_inference(root,variant,repeat):
    from run_prefix_kv import load,ASSETS
    from virtualsink.uptraining.prefix_kv import capture
    from virtualsink.uptraining.preallocated_prefix_kv import PreallocatedPrefixKVDecoder
    from virtualsink.uptraining.distinct_preallocated_kv import SeparateVirtualKVDecoder,PackedSplitAttentionDecoder
    folder=root/'results'/('inference-'+variant+'-'+str(repeat));folder.mkdir()
    with np.load(ASSETS/'data/pythia28-test.npz') as data:tokens=data['book000'][:3077].astype('<i8',copy=True)
    ids=torch.tensor(tokens,device='cuda');model=load()
    for p in model.parameters():p.requires_grad_(False)
    pairs=capture(model,ids[:4])
    cls={'static_physical':PreallocatedPrefixKVDecoder,'static_virtual':SeparateVirtualKVDecoder,'packed_split':PackedSplitAttentionDecoder}[variant]
    decoder=cls(model,pairs,1024)
    del pairs
    tensors=lambda: decoder.all_cache_tensors() if hasattr(decoder,'all_cache_tensors') else [t for pair in decoder.cache for t in pair]
    prefixes=lambda: decoder.prefix_pairs() if hasattr(decoder,'prefix_pairs') else [(k[:,:,:4],v[:,:,:4]) for k,v in decoder.cache]
    pointers=[t.data_ptr() for t in tensors()]
    prefix=[(k.clone(),v.clone()) for k,v in prefixes()]
    # Avoid retaining duplicate GPU prefix tensors in the measurement.
    prefix=[(k.cpu(),v.cpu()) for k,v in prefix]
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    before=memory();samples=[];losses=[];steady=None;started=time.perf_counter()
    for j in range(3072):
        logits=decoder.step(ids[j+4]);ce=float(torch.nn.functional.cross_entropy(logits[None],ids[j+5:j+6]))
        assert math.isfinite(ce);losses.append(ce)
        if j+1 in [1,16,64,256,512,1020,1021,1024,1280,1536,2048,2560,3072]:
            torch.cuda.synchronize();samples.append({'predictions':j+1,'elapsed_seconds':time.perf_counter()-started,**memory()})
            assert pointers==[t.data_ptr() for t in tensors()]
            write(folder/'progress.json',samples[-1]);print('PROGRESS',variant,repeat,j+1,flush=True)
        if j+1==2048:
            torch.cuda.synchronize();steady=(time.perf_counter(),memory())
    torch.cuda.synchronize();elapsed=time.perf_counter()-started;steady_seconds=time.perf_counter()-steady[0]
    # Read memory and snapshots BEFORE the CPU prefix verification copies.
    after=memory();snap=snapshot(folder/'snapshot.json')
    for (k,v),(pk,pv) in zip(prefixes(),prefix):
        assert torch.equal(k.cpu(),pk) and torch.equal(v.cpu(),pv)
    np.save(folder/'losses.npy',np.asarray(losses,dtype='<f8'))
    backing=tensors()
    storages={t.storage().data_ptr():t.storage().nbytes() for t in backing}
    separate=variant=='static_virtual'
    if separate:
        assert len(storages)==4*len(model.gpt_neox.layers)
        for prefix_bank,recent in zip(decoder.memory,decoder.cache):
            for p,r in zip(prefix_bank,recent):assert p.storage().data_ptr()!=r.storage().data_ptr() and p.shape[2]==4 and r.shape[2]==1021
    row={'kind':'production_inference','variant':variant,'repeat':repeat,'metadata':metadata(),
         'input_ids_sha256':hashlib.sha256(tokens.tobytes()).hexdigest(),'predictions':3072,
         'cache_capacity':1024,'transient_capacity':1025,'before':before,'after':after,'samples':samples,
         'seconds':elapsed,'steady_1024_seconds':steady_seconds,'steady_before':steady[1],
         'steady_predictions_per_second':1024/steady_seconds,'cache_logical_bytes':decoder.logical_saved_bytes(),
         'cache_backing_storage_bytes':sum(storages.values()),'snapshot':snap,'storage_pointers_unchanged':True,
         'prefix_unchanged':True,'backend':type(decoder).__name__,'separate_bank_verified':separate,
         'distinct_storage_count':len(storages),'prefix_shapes':[list(k.shape) for k,v in prefixes()],
         'recent_or_packed_shapes':[list(k.shape) for k,v in decoder.cache],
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
            'scope':'Distinct packed retained-prefix and separate virtual-KV banks. Packed-split control matches separate-bank attention arithmetic; compare it with separate virtual to isolate layout. Packed-native versus separate also differs in attention operations. No training, same3072targets,3fresh-process repetitions, oneK80.'}
    write(root/'statistics.json',result)
    if not result['passed']:
        write(root/'FAILED_PARITY.json',gates);raise SystemExit(2)
    lines=['# Distinct preallocated retained-prefix versus separate virtual KV','',result['scope'],'',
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
        reused=a.root/'reused-cases.json'
        if reused.exists():
            for filename,digest in json.loads(reused.read_text())['files'].items():
                assert hashlib.sha256((a.root/filename).read_bytes()).hexdigest()==digest
        for name,digest in manifest['assets'].items():
            h=hashlib.sha256()
            with open(name,'rb') as f:
                for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
            assert h.hexdigest()==digest
        for repeat in range(3):
            variants=VARIANTS[repeat:]+VARIANTS[:repeat]
            for variant in variants:
                folder=a.root/'results'/('inference-'+variant+'-'+str(repeat))
                if (folder/'complete.json').exists():
                    row=json.loads((folder/'complete.json').read_text())
                    values=np.load(folder/'losses.npy')
                    assert values.shape==(3072,) and np.isfinite(values).all()
                    assert row['input_ids_sha256']==manifest['input_ids_sha256']
                    print('VERIFIED_COMPLETE_CASE_REUSED',variant,repeat,flush=True)
                else:
                    subprocess.run([sys.executable,__file__,'worker','--root',str(a.root),'--variant',variant,'--repeat',str(repeat)],check=True)
                ref=np.load(a.root/'results'/'inference-physical-0'/'losses.npy')
                values=np.load(a.root/'results'/('inference-'+variant+'-'+str(repeat))/'losses.npy')
                error=float(np.max(np.abs(values-ref)))
                audit={'variant':variant,'repeat':repeat,'max_target_ce_error':error,'passed':error<.003}
                write(a.root/'latest-parity.json',audit)
                if not audit['passed']:
                    write(a.root/'FAILED_PARITY.json',audit);raise RuntimeError('Unchanged per-targetCE gate failed')
        return report(a.root)
    torch.set_num_threads(4)
    if a.variant in ['static_physical','static_virtual','packed_split']:static_inference(a.root,a.variant,a.repeat)
    else:inference(a.root,a.variant,a.repeat)


if __name__=='__main__':main()
