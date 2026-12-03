"""CPU/NumPy-only independent audit of historical saved evidence."""
import hashlib,json,statistics
from pathlib import Path
import numpy as np


def audit(root,output):
    manifest=json.loads((root/'manifest.json').read_text())
    report=json.loads((root/'statistics.json').read_text())
    variants=['physical','virtual','static_physical','static_virtual','packed_split']
    out={'case_count':0,'cases':{},'medians':{},'boundary':{'segment_bytes':20*2**20,'packed_bank_bytes':1025*16*64*4,'separate_recent_bytes':1021*16*64*4}}
    for repeat in range(3):
        expected=np.load(root/'results'/('inference-physical-'+str(repeat))/'losses.npy')
        for variant in variants:
            name='inference-'+variant+'-'+str(repeat);folder=root/'results'/name
            row=json.loads((folder/'complete.json').read_text());values=np.load(folder/'losses.npy')
            assert values.shape==(3072,) and np.isfinite(values).all()
            assert row['input_ids_sha256']==manifest['input_ids_sha256']
            error=float(np.max(np.abs(values-expected)));assert error<.003
            gate=next(g for g in report['parity'] if g['variant']==variant and g['repeat']==repeat)
            assert gate['max_target_ce_error']==error
            assert abs(row['steady_predictions_per_second']-1024/row['steady_1024_seconds'])<1e-12
            assert row['samples'][-1]['predictions']==3072
            assert all(a['elapsed_seconds']<b['elapsed_seconds'] for a,b in zip(row['samples'],row['samples'][1:]))
            snap=json.loads((folder/'snapshot.json').read_text())
            reserved=sum(s['total_size'] for s in snap)
            allocated=sum(b['size'] for s in snap for b in s['blocks'] if b['state']=='active_allocated')
            holes=sum(b['size'] for s in snap if any(x['state']!='inactive' for x in s['blocks']) for b in s['blocks'] if b['state']=='inactive')
            assert [reserved,allocated,holes]==[row['after'][k] for k in ['reserved_bytes.all.current','allocated_bytes.all.current','inactive_split_bytes.all.current']]
            assert holes==row['snapshot']['hole_bytes_in_partly_active_segments']
            out['cases'][name]={'losses_sha256':hashlib.sha256((folder/'losses.npy').read_bytes()).hexdigest(),'max_target_ce_difference':error,
                                'all_snapshot_counters_match':True,'before_fragmentation_mib':row['before']['inactive_split_bytes.all.current']/2**20,
                                'end_fragmentation_mib':holes/2**20,'throughput':row['steady_predictions_per_second']}
            out['case_count']+=1
    for variant in variants:
        group=[r for r in report['results'] if r['variant']==variant]
        out['medians'][variant]={k:statistics.median(r['after'][k] for r in group) for k in ['allocated_bytes.all.peak','reserved_bytes.all.peak','inactive_split_bytes.all.peak','inactive_split_bytes.all.current']}
        out['medians'][variant]['throughput']=statistics.median(r['steady_predictions_per_second'] for r in group)
    for filename,digest in json.loads((root/'reused-cases.json').read_text())['files'].items():assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==digest
    out['reused_evidence_hashes_match']=True
    out['boundary']['packed_fit']=out['boundary']['segment_bytes']//out['boundary']['packed_bank_bytes']
    out['boundary']['separate_fit']=out['boundary']['segment_bytes']//out['boundary']['separate_recent_bytes']
    output.write_text(json.dumps(out,indent=2)+'\n')
    return out


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    result=audit(root/'artifacts/pythia-distinct-sinks-20261102-r3',root/'artifacts/pythia-distinct-verification-20261102/historical-forensic-verification.json')
    print('ALL15_HISTORICAL_ARRAYS_SNAPSHOT_COUNTERS_TIMING_ARITHMETIC_AND_REUSE_HASHES_VERIFIED',result['case_count'])
