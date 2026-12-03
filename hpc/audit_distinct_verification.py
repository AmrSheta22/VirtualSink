"""Independent CPU reconstruction of all extensive audit evidence."""
import hashlib,json,statistics,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from verify_distinct_sinks import tasks


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root,output):
    stat=json.loads((root/'statistics.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
    plan=tasks();assert len(plan)==93 and len({t['id'] for t in plan})==93
    assert stat['case_count']==stat['required']==93 and not stat['missing']
    rows={r['task']['id']:r for r in stat['results']};assert set(rows)=={t['id'] for t in plan}
    result={'cases':{},'performance_groups':{},'allocation_cases':{},'oracles':{},'counts':{'oracle':0,'allocate':0,'performance':0}}
    for task in plan:
        name=task['id'];folder=root/'results'/name;row=json.loads((folder/'complete.json').read_text())
        assert row==rows[name] and row['task']==task
        kind=task['kind'];result['counts'][kind]+=1
        if kind=='oracle':
            assert row['predictions']==2*(task['capacity']-3)+17
            assert row['original_target_ce_gate_passed']==all(a['max_target_ce_error']<.003 for a in row['audits'].values())
            assert row['additional_strict_full_logit_gate_passed']==all(a['strict_logit_violation_elements']==0 for a in row['audits'].values())
            result['oracles'][str(task['capacity'])]=row;continue
        assert row['metadata']['fresh_process'] and row['metadata']['torch']=='1.12.1+cu113'
        assert row['metadata']['allocator_config']==('<default>' if task['config']=='default' else 'max_split_size_mb:64')
        snap=json.loads((folder/'snapshot.json').read_text());blocks={}
        for seg in snap:
            address=seg['address']
            assert sum(b['size'] for b in seg['blocks'])==seg['total_size']
            for b in seg['blocks']:
                blocks[address]={'segment_address':seg['address'],'segment_bytes':seg['total_size'],**b}
                address+=b['size']
        m=row['memory'] if kind=='allocate' else row['after']
        reserved=sum(s['total_size'] for s in snap)
        allocated=sum(b['size'] for s in snap for b in s['blocks'] if b['state']=='active_allocated')
        holes=sum(b['size'] for s in snap if any(x['state']!='inactive' for x in s['blocks']) for b in s['blocks'] if b['state']=='inactive')
        assert [reserved,allocated,holes]==[m[k] for k in ['reserved_bytes.all.current','allocated_bytes.all.current','inactive_split_bytes.all.current']]
        assert m['num_ooms']==0 and m['num_alloc_retries']==0
        mapping=row['storage_mapping'];raw=internal=blockbytes=0;pointers=set()
        for entry in mapping['storages']:
            pointer=entry['pointer'];assert pointer not in pointers;pointers.add(pointer)
            block=blocks[pointer];assert block['state']=='active_allocated'
            assert entry['allocator_block_bytes']==block['size'] and entry['segment_address']==block['segment_address']
            assert entry['internal_slack_bytes']==block['size']-entry['requested_storage_bytes']>=0
            raw+=entry['requested_storage_bytes'];internal+=entry['internal_slack_bytes'];blockbytes+=entry['allocator_block_bytes']
        assert [raw,internal,blockbytes,len(pointers)]==[mapping['raw_storage_bytes'],mapping['internal_slack_bytes'],mapping['allocator_block_bytes'],mapping['storage_count']]
        assert raw==24*2*16*(task['capacity']+1)*64*4
        expected_count={'packed':48,'separate':96,'memory_first':96,'packed_native':48,'packed_split':48,'packed_arena':1,'separate_arena':2}[task['layout']]
        assert len(pointers)==expected_count
        result['cases'][name]={'snapshot_current_counters_verified':True,'cache_block_mapping_verified':True,'raw_cache_bytes':raw,'cache_internal_slack_bytes':internal,'allocator_config':row['metadata']['allocator_config']}
        if kind=='allocate':result['allocation_cases'][name]=row;continue
        assert row['input_ids_sha256']==manifest['input_ids_sha256']
        values=np.load(folder/'losses.npy');assert values.shape==(3072,) and np.isfinite(values).all() and sha(folder/'losses.npy')==row['losses_sha256']
        assert abs(row['steady_tokens_per_second']-1024/row['steady_seconds'])<1e-12
        assert row['immutable_prefix'] and row['cache_pointers_stable']
        ref_task=next(t for t in plan if t['kind']=='performance' and t['config']==task['config'] and t['capacity']==task['capacity'] and t['repeat']==task['repeat'] and t['layout']=='packed_split')
        ref=np.load(root/'results'/ref_task['id']/'losses.npy');error=float(np.max(np.abs(values-ref)))
        assert error<.003
        recorded=next(g for g in stat['performance_parity'] if g['id']==name);assert recorded['max_ce_difference_vs_packed_split']==error and recorded['passed']
        if task['capacity']==1024:
            label={'packed_native':'static_physical','packed_split':'packed_split','separate':'static_virtual','packed_arena':'packed_split'}[task['layout']]
            # Historical local copy has been independently pinned already.
            historical=Path(__file__).resolve().parents[1]/'artifacts/pythia-distinct-sinks-20261102-r3/results'/('inference-'+label+'-1')/'losses.npy'
            assert sha(historical)==manifest['historical_outputs'][label]['sha256']
            old_error=float(np.max(np.abs(values-np.load(historical))));assert old_error<.003
            result['cases'][name]['historical_max_target_ce_error']=old_error
        result['cases'][name]['max_target_ce_difference_vs_packed_split']=error
    for config in ['max64','default']:
        for capacity in [1020,1024,1028]:
            for layout in ['packed_native','packed_split','separate','packed_arena']:
                group=[r for r in rows.values() if r['task']['kind']=='performance' and r['task']['config']==config and r['task']['capacity']==capacity and r['task']['layout']==layout]
                if not group:continue
                record={'n':len(group),'wall_token_rates':[r['steady_tokens_per_second'] for r in group]}
                for field in ['reserved_bytes.all.peak','allocated_bytes.all.peak','inactive_split_bytes.all.peak','inactive_split_bytes.all.current']:
                    record[field]={'median_mib':statistics.median(r['after'][field] for r in group)/2**20,'values_mib':[r['after'][field]/2**20 for r in group]}
                record['median_rate']=statistics.median(record['wall_token_rates'])
                record['cache_internal_slack_mib']=statistics.median(r['storage_mapping']['internal_slack_bytes'] for r in group)/2**20
                result['performance_groups'][config+'-'+str(capacity)+'-'+layout]=record
    assert result['counts']=={'oracle':3,'allocate':60,'performance':30}
    assert stat['all_original_ce_gates_passed'] and stat['all_historical_reproductions_passed']
    assert not stat['all_additional_full_logit_gates_passed']
    output.write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    base=Path(__file__).resolve().parents[1]/'artifacts/pythia-distinct-verification-20261102'
    result=audit(base/'remote-evidence',base/'independent-verification.json')
    print('INDEPENDENTLY_VERIFIED_ALL93',result['counts'])
