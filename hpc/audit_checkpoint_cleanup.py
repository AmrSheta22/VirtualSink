"""Conservative checkpoint pruning, with separately reviewable CPU verification."""
import argparse,gc,hashlib,json,math,os,re,stat,time
from pathlib import Path
BASE=Path('/cluster/users/alex116u1/data')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def safe(path):
    path=Path(path)
    assert path.is_absolute() and path.resolve()==path
    assert path.is_relative_to(BASE)
    assert not any(any(word in p.lower() for word in ['ppr','routing','pagerank']) for p in path.relative_to(BASE).parts)
    assert path.is_file() and not path.is_symlink()
    return path

def signature(path):
    s=path.stat()
    return {'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'mtime_ns':s.st_mtime_ns,'inode':s.st_ino,'links':s.st_nlink}

def verify(root):
    import torch
    torch.set_num_threads(4)
    dependency=root/'dependency-audit.json'
    audit=json.loads((dependency if dependency.exists() else root/'candidate-inventory.json').read_text());folders={}
    for row in audit['candidates']:
        if row.get('protected_by_reference',False) or row.get('active_root_reference',False):continue
        folders.setdefault(row['folder'],[]).append(row)
    out={'created_epoch':time.time(),'delete':[],'retained':[],'skipped':[],'scope':'Only superseded previous/numbered snapshots; both designated best and latest plus highest numbered snapshot preserved. No PPR/routing trees or shared referenced files.'}
    for name,rows in folders.items():
        folder=Path(name);print('VERIFY_FOLDER',name,flush=True)
        try:
            states={};kept=[]
            numbered=[(int(m.group(1)),p) for p in folder.glob('step-*.pt') if (m:=re.fullmatch(r'step-(\d+)\.pt',p.name))]
            latest_number=max(numbered)[1] if numbered else None
            for path in [folder/'best.pt',folder/'last.pt']:
                safe(path);before=signature(path);ck=torch.load(path,map_location='cpu');assert isinstance(ck,dict) and isinstance(ck.get('step'),int) and isinstance(ck.get('model'),dict)
                assert not any(w in json.dumps(ck.get('config',{}),default=str).lower() for w in ['ppr','pagerank','routing'])
                assert ck['model'] and all(not t.is_floating_point() or torch.isfinite(t).all() for t in ck['model'].values() if torch.is_tensor(t))
                states[path.name]={'step':ck['step'],'best':float(ck['best'])};assert math.isfinite(float(ck['best']))
                del ck;gc.collect();sha=digest(path);assert before==signature(path)
                kept.append({'path':str(path),'sha256':sha,**before,**states[path.name]})
            assert states['last.pt']['step']>=max((i for i,p in numbered),default=0)
            assert states['best.pt']['step']<=states['last.pt']['step']
            metrics=[]
            if (folder/'metrics.jsonl').exists():
                for line in (folder/'metrics.jsonl').read_text().splitlines():
                    try:row=json.loads(line)
                    except ValueError:continue
                    for key in ['adapted_initial_validation','validation']:
                        if isinstance(row.get(key),dict) and 'ce' in row[key]:metrics.append((int(row['step']),float(row[key]['ce'])))
            assert metrics,'No validation evidence for designated best checkpoint'
            best=min(v for step,v in metrics)
            assert abs(states['best.pt']['best']-best)<1e-8,(states,best)
            assert any(step==states['best.pt']['step'] and abs(v-best)<1e-8 for step,v in metrics)
            if latest_number:
                safe(latest_number);before=signature(latest_number);sha=digest(latest_number);assert before==signature(latest_number);kept.append({'path':str(latest_number),'sha256':sha,**before,'step':max(i for i,p in numbered)})
            approved=[]
            for row in rows:
                path=safe(row['path']);before=signature(path)
                assert all(before[k]==row[k] for k in ['bytes','mtime_ns','inode','links']) and before['links']==1
                if path.name=='previous.pt':
                    ck=torch.load(path,map_location='cpu');step=int(ck['step']);del ck;gc.collect()
                else:step=int(re.fullmatch(r'step-(\d+)\.pt',path.name).group(1))
                assert step<states['last.pt']['step']
                assert path.name not in ['best.pt','last.pt'] and path!=latest_number
                sha=digest(path);assert before==signature(path)
                approved.append({'path':str(path),'sha256':sha,**before,'step':step,'retained_best':str(folder/'best.pt'),'retained_latest':str(folder/'last.pt')})
            out['delete'].extend(approved);out['retained'].extend(kept)
            print('VERIFIED',name,'best',states['best.pt'],'latest',states['last.pt'],'approved',len(approved),flush=True)
        except Exception as error:
            out['skipped'].append({'folder':name,'reason':repr(error)});print('PRESERVED_AMBIGUOUS',name,repr(error),flush=True)
        tmp=root/'verified-plan.tmp';tmp.write_text(json.dumps(out,indent=2));tmp.replace(root/'verified-plan.json')
    out['reclaimable_allocated_bytes']=sum(x['allocated_bytes'] for x in out['delete']);(root/'verified-plan.json').write_text(json.dumps(out,indent=2));print('READY',len(out['delete']),out['reclaimable_allocated_bytes'],flush=True)

def delete(root):
    plan=json.loads((root/'verified-plan.json').read_text());assert time.time()-plan['created_epoch']<24*3600
    # Read the completed independent dependency audit even if verification began earlier.
    dependencies=json.loads((root/'dependency-audit.json').read_text())
    allowed={x['path'] for x in dependencies['candidates'] if not x['protected_by_reference'] and not x['active_root_reference']}
    plan['delete']=[row for row in plan['delete'] if row['path'] in allowed]
    # Validate all retained checkpoints again before deleting even the first file.
    for row in plan['retained']:
        p=safe(row['path']);assert signature(p)=={k:row[k] for k in ['bytes','allocated_bytes','mtime_ns','inode','links']};assert digest(p)==row['sha256']
    deleted=[]
    for row in plan['delete']:
        p=safe(row['path']);assert signature(p)=={k:row[k] for k in ['bytes','allocated_bytes','mtime_ns','inode','links']}
        assert digest(p)==row['sha256'];assert safe(row['retained_best']).exists() and safe(row['retained_latest']).exists()
        p.unlink();deleted.append(row)
        (root/'deleted-manifest.json').write_text(json.dumps({'deleted':deleted,'allocated_bytes_unlinked':sum(x['allocated_bytes'] for x in deleted)},indent=2));print('DELETED',str(p),flush=True)
    for row in plan['retained']:
        p=safe(row['path']);assert digest(p)==row['sha256']
    (root/'post-delete-verification.json').write_text(json.dumps({'all_retained_sha256_unchanged':True,'deleted_files':len(deleted),'allocated_bytes_unlinked':sum(x['allocated_bytes'] for x in deleted),'ppr_routing_modified':False,'remaining_free_bytes':os.statvfs(BASE).f_bavail*os.statvfs(BASE).f_frsize},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['verify','delete']);p.add_argument('--root',type=Path,required=True);a=p.parse_args();verify(a.root) if a.mode=='verify' else delete(a.root)
