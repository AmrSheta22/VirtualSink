"""Operational continuation only; reuse verified cells, score missing in fresh dirs."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np

def write(path,value):
    t=Path(str(path)+'.tmp');t.write_text(json.dumps(value,indent=2));t.replace(path)

def modules(root):
    sys.path[:0]=[str(root),str(root/'release/hpc'),str(root/'release/src'),str(root/'upstream')]
    import run_qwen_full_kv_transfer as m
    m.verify_sources(root);return m

def prepare(root,parent):
    assert not (root/'continuation-ready.json').exists();m=modules(parent);selection=json.loads((parent/'qwen/selection.json').read_text());m.manifest(parent)
    assert len(selection['policies'])==16
    scores={}
    for arm in ['values','joint']:
        scores[arm]={}
        for rate in [.0001,.001]:
            arrays=[m.checked(parent,'dev',f'{arm}-{m.tag(rate)}-{seed}',index) for seed in m.SEEDS for index in range(4)]
            score=float(np.mean([v[1024:].mean() for v in arrays]));assert abs(score-selection['development_scores'][arm][str(rate)])<1e-12;scores[arm][rate]=score
        best=min(scores[arm].values());chosen=min(r for r,v in scores[arm].items() if v<=best+1e-6);assert chosen==selection['chosen_value_rates'][arm]
    for case in m.cases():
        p=parent/'qwen/training'/case['label'];s=json.loads((p/'summary.json').read_text());q=json.loads((p/'oracle.json').read_text());assert q['independent_cached_oracle_passed'] and s['steps']==1024 and s['backbone_unchanged'] and s['inactive_unchanged'];assert m.sha(p/'final.pt')==s['final_sha256']
    missing=[];reused=[];invalid=[]
    for index,b in enumerate(m.documents(parent,'test')):
        for policy in selection['policies']:
            source=parent/'qwen/results/test'/policy/b['key'];target=root/'qwen/results/test'/policy/b['key'];valid=False
            try:
                m.checked(parent,'test',policy,index);valid=True
            except (FileNotFoundError,AssertionError,ValueError,OSError) as error:
                if source.exists():invalid.append({'source':str(source),'reason':repr(error)})
            if valid:
                target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source,target_is_directory=True);reused.append({'policy':policy,'index':index,'book':b['key'],'source':str(source),'loss_sha256':m.sha(source/'losses.npy')})
            else:missing.append({'policy':policy,'index':index,'book':b['key']})
    assert len(missing)+len(reused)==384
    write(root/'continuation-ready.json',{'parent':str(parent),'reused':reused,'missing':missing,'invalid_old_folders_preserved':invalid,'selection_sha256':m.sha(parent/'qwen/selection.json'),'scores_recomputed_from_dev_only':True,'no_new_training_or_reselection':True});print('CONTINUATION_READY',len(reused),'reused',len(missing),'missing',flush=True)

def worker(root,parent):
    ready=json.loads((root/'continuation-ready.json').read_text());completed=[];start=time.monotonic()
    for cell in ready['missing']:
        m=modules(root)
        assert m.sha(root/'qwen/selection.json')==ready['selection_sha256']
        try:m.checked(root,'test',cell['policy'],cell['index']);completed.append(cell);continue
        except FileNotFoundError:pass
        # Identical original scientific cell command and environment; fresh process.
        command=[sys.executable,str(root/'release/hpc/run_qwen_full_kv_transfer.py'),'cell','--root',str(root),'--phase','test','--policy',cell['policy'],'--index',str(cell['index'])]
        print('MISSING_CELL_START',cell,flush=True);subprocess.run(command,check=True,timeout=36000);m.checked(root,'test',cell['policy'],cell['index']);completed.append(cell)
        write(root/'continuation-progress.json',{'completed_missing_cells':len(completed),'total_missing_cells':len(ready['missing']),'elapsed_seconds':time.monotonic()-start})
    write(root/'continuation-complete.json',{'completed_missing_cells':len(completed),'source_selection_unchanged':True});print('CONTINUATION_COMPLETE',flush=True)

def report(root):
    m=modules(root);selection=json.loads((root/'qwen/selection.json').read_text());missing=[]
    assert m.sha(root/'qwen/selection.json')==json.loads((root/'continuation-ready.json').read_text())['selection_sha256']
    for index,b in enumerate(m.documents(root,'test')):
        for policy in selection['policies']:
            try:m.checked(root,'test',policy,index)
            except (FileNotFoundError,AssertionError,ValueError,OSError) as e:missing.append({'policy':policy,'index':index,'error':repr(e)})
    if missing:write(root/'qwen/INCOMPLETE.json',{'missing':missing});raise SystemExit(2)
    m.report(root)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','worker','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--parent',type=Path);a=p.parse_args();assert os.environ.get('SLURM_JOB_ID');prepare(a.root,a.parent) if a.mode=='prepare' else worker(a.root,a.parent) if a.mode=='worker' else report(a.root)
