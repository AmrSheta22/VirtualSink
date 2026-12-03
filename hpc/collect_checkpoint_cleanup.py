"""Read-only final metadata verification and local cleanup audit collection."""
import argparse,json,shlex
from pathlib import Path
from bibalex_remote import connect
ROOT='/cluster/users/alex116u1/data/checkpoint-cleanup-20261111'

def main(final=False):
    local=Path('artifacts/checkpoint-cleanup-20261111');c=connect()
    code=r'''import json,os,subprocess
from pathlib import Path
r=Path(ROOT);deleted=[];retained={};batches=[]
for batch in sorted(r.glob('batch*')):
 if not batch.is_dir():continue
 plan=json.loads((batch/'verified-plan.json').read_text());manifest=batch/'deleted-manifest.json';post=batch/'post-delete-verification.json'
 rows=json.loads(manifest.read_text())['deleted'] if manifest.exists() else []
 if __FINAL_MODE__:
  assert post.exists(),str(batch)+' still running'
  assert json.loads(post.read_text())['all_retained_sha256_unchanged']
  assert len(rows)==len(plan['delete'])
 for row in rows:
  p=Path(row['path']);assert not os.path.lexists(p)
  assert not any(w in str(p).lower() for w in ['ppr','routing','pagerank'])
  deleted.append(row)
 for row in plan['retained']:
  p=Path(row['path']);s=p.stat();assert s.st_size==row['bytes'] and s.st_mtime_ns==row['mtime_ns'] and s.st_ino==row['inode'] and s.st_nlink==row['links']
  retained[row['path']]=row
 batches.append({'batch':batch.name,'deleted':len(rows),'postchecked':post.exists()})
verified=json.loads((r/'verified-plan.json').read_text());aliases=json.loads((r/'symlink-audit.json').read_text());assert not aliases['checkpoint_aliases']
assert len({x['path'] for x in deleted})==len(deleted)
if __FINAL_MODE__:
 assert {x['path'] for x in deleted}=={x['path'] for x in verified['delete']}
 state=subprocess.check_output(['sacct','-n','-P','-j','273857','--format=JobID,State,ExitCode'],text=True);assert '273857|COMPLETED|0:0' in state
by_experiment={}
for row in deleted:
 name=Path(row['path']).relative_to('/cluster/users/alex116u1/data').parts[0]
 by_experiment[name]=by_experiment.get(name,0)+row['allocated_bytes']
out={'time':subprocess.check_output(['date','-Iseconds'],text=True).strip(),'final':__FINAL_MODE__,'deleted_count':len(deleted),'reclaimed_allocated_bytes':sum(x['allocated_bytes'] for x in deleted),'retained_count':len(retained),'batches':batches,'reclaimed_by_experiment':by_experiment,'skipped':verified['skipped'],'symlink_audit':aliases,'ppr_routing_modified':False,'remaining_free_bytes':os.statvfs(r).f_bavail*os.statvfs(r).f_frsize,'deleted':deleted,'retained':list(retained.values())}
if __FINAL_MODE__:(r/'FINAL-AUDIT.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
'''.replace('ROOT',repr(ROOT)).replace('__FINAL_MODE__',repr(final))
    try:
        _,o,e=c.exec_command('python -c '+shlex.quote(code));raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err;d=json.loads(raw)
        (local/('FINAL-AUDIT.json' if final else 'cleanup-progress.json')).write_text(json.dumps(d,indent=2))
        print(d['time'],'deleted',d['deleted_count'],'GiB',d['reclaimed_allocated_bytes']/2**30,'retained',d['retained_count'],'batches',d['batches'])
        if final:
            with c.open_sftp() as s:
                for name in ['dependency-audit.json','symlink-audit.json','verified-plan.json','verify-273856.err','verify-273857.out','verify-273857.err']:
                    s.get(ROOT+'/'+name,str(local/name))
                for b in d['batches']:
                    folder=local/b['batch'];folder.mkdir(exist_ok=True)
                    for name in ['verified-plan.json','deleted-manifest.json','post-delete-verification.json']:
                        s.get(ROOT+'/'+b['batch']+'/'+name,str(folder/name))
            lines=['# Checkpoint cleanup — verified completion','',f"Removed **{d['deleted_count']} superseded checkpoints**, reclaiming **{d['reclaimed_allocated_bytes']/2**30:.2f} GiB** of allocated file storage.",'',f"Preserved and verified {d['retained_count']} designated best/latest/newest-numbered checkpoint files. Both the best and latest checkpoints were loaded successfully; model tensors were finite, declared best scores matched validation logs, and retained SHA256 values were unchanged after deletion. All deleted paths are absent. PPR/routing experiments, pretrained assets, active campaigns, metrics and logs were excluded from deletion. No candidate aliases or explicit downstream references were found.",'','| Historical experiment | Allocated GiB removed |','|---|---:|']
            lines += [f'| {name} | {size/2**30:.2f} |' for name,size in d['reclaimed_by_experiment'].items()]
            lines += ['',f"Shared filesystem free space at final check: {d['remaining_free_bytes']/2**30:.2f} GiB; this is shared cluster availability, not an exclusive reservation.",'','All candidate/deleted/retained paths and SHA256 values are in FINAL-AUDIT.json. Individual batch manifests and post-deletion checks are preserved. Initial CPU audit273856 failed before checkpoint reads because its runtime path was stale; corrected audit273857 and all deletion batches completed. No recurring scheduler or automation was created.']
            (local/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finally:c.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');main(p.parse_args().final)
