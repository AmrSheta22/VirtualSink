"""Read-only finite-aware requalification of the scaled study, no optimization."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from run_kv_scale import oracle,metadata,training_cases,sha,write,verify_sources


def main(release_root,origin):
    assert os.environ.get('SLURM_JOB_ID')
    verify_sources(release_root);verify_sources(origin);metadata(origin)
    outputs=release_root/'checkpoint-audit';outputs.mkdir(exist_ok=True)
    results={}
    for case in training_cases():
        name=case['label'];folder=origin/'training'/name;destination=outputs/(name+'.json')
        if (folder/'DIVERGED.json').exists():
            result={'case':case,'classification':'recorded_scientific_divergence','original':json.loads((folder/'DIVERGED.json').read_text())}
        else:
            checkpoint=folder/'final.pt';digest=sha(checkpoint)
            if destination.exists():
                saved=json.loads(destination.read_text());assert saved['checkpoint_sha256']==digest and saved['auditor_source_sha256']==sha(release_root/'source-sha256.json');results[name]=saved;continue
            summary=json.loads((folder/'summary.json').read_text());assert digest==summary['final_sha256']
            final=torch.load(checkpoint,map_location='cpu');resume=torch.load(folder/'resume.pt',map_location='cpu')
            assert resume['step']==1024 and final.keys()==resume['memory'].keys()
            assert all(torch.isfinite(v).all() and torch.equal(v,resume['memory'][k]) for k,v in final.items())
            rows=[json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()]
            assert [x['step'] for x in rows]==list(range(1,1025))
            def finite_json(value):
                if isinstance(value,dict):return all(finite_json(v) for v in value.values())
                if isinstance(value,list):return all(finite_json(v) for v in value)
                return np.isfinite(value) if isinstance(value,float) else True
            assert all(finite_json(row) for row in rows)
            del final,resume
            original=json.loads((folder/'oracle.json').read_text())
            measured=oracle(origin,checkpoint)
            assert sha(checkpoint)==digest
            result={'case':case,'checkpoint_sha256':digest,'auditor_source_sha256':sha(release_root/'source-sha256.json'),'original_qualification':original,'finite_aware_qualification':measured,'update_records':len(rows),'final_equals_resume':True,'classification':'audit_only_original_records_unchanged'}
        write(destination,result);results[name]=result;print('AUDITED',name,flush=True)
    write(release_root/'checkpoint-audit-complete.json',{'outcomes':results,'origin':str(origin),'no_optimization':True,'original_records_modified':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release-root',type=Path,required=True);p.add_argument('--origin',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);main(a.release_root,a.origin)
