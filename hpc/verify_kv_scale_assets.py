"""Independent CPU-only asset/checkpoint/chronology audit of completed scale study."""
import argparse,datetime,hashlib,json,os,subprocess
from pathlib import Path
import numpy as np
import torch


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main(origin,output):
    assert os.environ.get('SLURM_JOB_ID')
    m=read(origin/'prepared.json');sel=read(origin/'selection.json');manifest=read(origin/'source-sha256.json')
    for n,h in manifest.items():assert sha(origin/'release'/n)==h,n
    for n,h in m['assets'].items():assert sha(n)==h,n
    assert sha(origin/'initial.pt')==m['initial_sha256']
    assert sel['source_sha256']==sha(origin/'source-sha256.json') and sel['prepared_sha256']==sha(origin/'prepared.json')
    initial=torch.load(origin/'initial.pt',map_location='cpu');expected={}
    for layer,pair in enumerate(initial):
        for name,key in [('keys','key'),('values','value')]:expected[f'gpt_neox.layers.{layer}.attention.virtual_{name}']=pair[key]
    records={}
    for folder in sorted((origin/'training').iterdir()):
        if (folder/'DIVERGED.json').exists():records[folder.name]={'divergence':read(folder/'DIVERGED.json')};continue
        summary=read(folder/'summary.json');ident=read(folder/'identity.json');assert summary['identity']==ident
        final=torch.load(folder/'final.pt',map_location='cpu');resume=torch.load(folder/'resume.pt',map_location='cpu')
        assert final.keys()==expected.keys()==resume['memory'].keys()
        assert resume['identity']==ident and resume['step']==summary['steps']==1024 and summary['input_tokens']==4194304
        assert sha(folder/'final.pt')==summary['final_sha256']
        for n,v in final.items():
            assert v.shape==expected[n].shape and v.dtype==torch.float32 and torch.isfinite(v).all() and torch.equal(v,resume['memory'][n]),n
            if ident['case']['arm']=='values' and n.endswith('virtual_keys'):assert torch.equal(v,expected[n]),n
        order=np.load(folder/'block-order.npy');assert sha(folder/'block-order.npy')==ident['block_order_sha256']
        assert np.array_equal(order,np.random.RandomState(ident['case']['seed']).permutation(np.arange(1,2049)))
        assert ident['initial_sha256']==m['initial_sha256'] and ident['prepared_sha256']==sha(origin/'prepared.json') and ident['source_sha256']==sha(origin/'source-sha256.json')
        selected=sum(v.numel() for n,v in expected.items() if ident['case']['arm']=='joint' or n.endswith('virtual_values'))
        optimizer_count=sum(len(g['params']) for g in resume['optimizer']['param_groups']);assert optimizer_count==(48 if ident['case']['arm']=='joint' else 24)
        records[folder.name]={'checkpoint_sha256':sha(folder/'final.pt'),'final_equals_resume':True,'shapes_finite_dtype':True,'inactive_keys_unchanged':True,'block_order_verified':True,'selected_parameters':selected}
        del final,resume
    selected_time=datetime.datetime.fromisoformat(sel['selected_utc'])
    raw=subprocess.check_output(['sacct','-X','-j','234155','--format=JobID,State,Start,End,ElapsedRaw','--parsable2','--noheader'],text=True)
    jobs=[]
    for line in raw.splitlines():
        cols=line.split('|')
        if not cols[0].startswith('234155_') or '[' in cols[0]:continue
        assert cols[1]=='COMPLETED',line
        start=datetime.datetime.fromisoformat(cols[2]+'+02:00');assert start>selected_time,line
        jobs.append({'job':cols[0],'state':cols[1],'start_cairo':cols[2],'end_cairo':cols[3],'elapsed_seconds':int(cols[4])})
    assert len(jobs)==20
    for b in m['books']['test']+m['books']['dev']:
        ids=np.load(b['path']);assert len(ids)==16385 and sha(b['path'])==b['token_sha256']
    report={'verified_assets':len(m['assets']),'verified_release_files':len(manifest),'checkpoints':records,'selection_utc':sel['selected_utc'],'confirmation_starts_after_selection':True,'confirmation_jobs':jobs,'scope':'CPU-only independent byte/tensor/order/chronology checks; no source/model/environment modifications or model inference.'}
    output.write_text(json.dumps(report,indent=2)+'\n');print('INDEPENDENT_ASSETS_CHECKPOINTS_CHRONOLOGY_PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--origin',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2);main(a.origin,a.output)
