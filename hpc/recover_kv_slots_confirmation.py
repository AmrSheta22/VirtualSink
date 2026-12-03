"""Preserve a failed node attempt and complete only the two missing books."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect,execute
from deploy_kv_slots import ROOT,ENV,REPO

REC=ROOT+'/allocation/confirmation-recovery-20261113-v2'
AUDIT='''import json,sys,hashlib,math,shutil,datetime
from pathlib import Path
import numpy as np
r=Path(ROOT);rec=Path(REC)
sys.path[:0]=[str(r/'release/hpc'),str(r/'release/src')]
import run_kv_slots as exp
exp.factorial.verify_sources(r)
mode=sys.argv[1];snapshot={};counts={};missing=[]
meta=json.loads((r/'prepared.json').read_text())
for phase in ['dev','test']:
 counts[phase]=0
 for policy in exp.policies():
  for index,b in enumerate(meta['books'][phase]):
   p=r/'results'/phase/policy/b['key']
   if not (p/'complete.json').exists():missing.append((phase,policy,index,b['key']));continue
   exp.checked(r,phase,policy,index);counts[phase]+=1
   for name in ['identity.json','complete.json','losses.npy']:
    f=p/name;snapshot[str(f.relative_to(r))]=exp.base.sha(f)
training={}
for slots in [1,4,8]:
 for seed in [1729,1730]:
  p=r/('slots'+str(slots))/'training'/('mixture-2048-'+str(seed))
  summary=json.loads((p/'summary.json').read_text());oracle=json.loads((p/'oracle.json').read_text())
  assert summary['steps']==2048 and summary['backbone_unchanged'] and summary['final_sha256']==exp.base.sha(p/'final.pt') and oracle['cached_oracle_passed']
  rows=[json.loads(x) for x in (p/'metrics.jsonl').read_text().splitlines()]
  assert [x['step'] for x in rows]==list(range(1,2049))
  assert all(math.isfinite(x['lm_ce']) and math.isfinite(x['gradient_global_preclip']) for x in rows)
  training[f's{slots}-{seed}']={'final_sha256':summary['final_sha256'],'cached_gate':oracle['cached_oracle_passed'],'mixed_pass':oracle['mixed_original_thresholds_passed'],'clipped_steps':sum(x['clipped'] for x in rows)}
if mode=='prepare':
 assert counts=={'dev':120,'test':340},counts
 assert len(missing)==20 and {m[0] for m in missing}=={'test'} and {m[2] for m in missing}=={2,3},missing
 (rec/'prior-INCOMPLETE.json').write_bytes((r/'INCOMPLETE.json').read_bytes())
 record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'counts':counts,'missing':missing,'completed_file_hashes':snapshot,'training':training,'partial_archives':[],'failed_job':'274171','failed_node':'comp015','unchanged_source_sha256':exp.base.sha(r/'source-sha256.json')}
 for phase,policy,index,key in missing:
  p=r/'results'/phase/policy/key
  if p.exists():
   assert p.resolve().is_relative_to((r/'results/test').resolve()) if hasattr(Path(),'is_relative_to') else str(p.resolve()).startswith(str((r/'results/test').resolve())+'/')
   assert not (p/'complete.json').exists()
   dest=rec/'partial'/policy/key;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists()
   shutil.move(str(p),str(dest));record['partial_archives'].append(str(dest))
 (rec/'before.json').write_text(json.dumps(record,indent=2))
 print('RECOVERY_ADMITTED',counts,'missing',len(missing),flush=True)
else:
 assert not missing and counts=={'dev':120,'test':360},(counts,missing)
 before=json.loads((rec/'before.json').read_text())
 assert all(snapshot[name]==digest for name,digest in before['completed_file_hashes'].items())
 statistics=json.loads((r/'statistics.json').read_text())
 for domain in ['books','general','science']:
  docs=[(i,b) for i,b in enumerate(meta['books']['test']) if b['domain']==domain]
  for policy in exp.policies():
   actual=[float(exp.checked(r,'test',policy,i).mean()) for i,b in docs]
   np.testing.assert_allclose(actual,statistics['regions'][domain][policy]['all'],rtol=0,atol=1e-12)
 for slots in [1,8]:
  domain_deltas=[]
  for domain in ['general','science']:
   v=statistics['regions'][domain]
   delta=float(np.mean([np.asarray(v[f's{slots}-{seed}']['all'])-np.asarray(v[f's4-{seed}']['all']) for seed in [1729,1730]]));domain_deltas.append(delta)
   assert abs(delta-statistics['contrasts'][f's{slots}_vs_s4'][domain]['delta_ce'])<1e-12
  assert abs(np.mean(domain_deltas)-statistics['contrasts'][f's{slots}_vs_s4']['balanced_transfer']['delta_ce'])<1e-12
 result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'counts':counts,'all_original_460_cells_unchanged':True,'training':training,'all_absolute_and_primary_contrasts_reconstructed':True,'statistics_sha256':exp.base.sha(r/'statistics.json'),'source_sha256':exp.base.sha(r/'source-sha256.json')}
 (rec/'FINAL-VERIFIED.json').write_text(json.dumps(result,indent=2))
 if (r/'INCOMPLETE.json').exists():(r/'INCOMPLETE.json').rename(rec/'resolved-INCOMPLETE.json')
 print('FINAL_VERIFIED',json.dumps(result),flush=True)
'''.replace('Path(ROOT)',f'Path({ROOT!r})').replace('Path(REC)',f'Path({REC!r})')


def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1]/'confirmation-recovery-20261113-v2';local.mkdir(parents=True,exist_ok=True)
    compile(AUDIT,'audit.py','exec')
    c=connect()
    try:
        assert execute(c,'mkdir '+shlex.quote(REC))==0
        with c.open_sftp() as s:
            with s.open(REC+'/audit.py','w') as f:f.write(AUDIT)
            with s.open(ROOT+'/test.sh') as f:gpu=f.read().decode()
            with s.open(ROOT+'/report.sh') as f:cpu=f.read().decode()
        gpu=gpu.replace('kvslots_test','kvslots_recover20').replace('#SBATCH --time=18:00:00','#SBATCH --time=04:00:00')
        gpu=gpu.replace('comp001,comp004,comp005,comp007,comp008,comp012,comp013,comp014,comp015,comp016','comp001,comp004,comp005,comp007,comp008,comp013,comp015')
        gpu=gpu.replace('export KV_ALLOCATED_GPUS=2','export SLURM_ARRAY_TASK_ID=1\nexport KV_ALLOCATED_GPUS=2')
        # Preparation is a short CPU audit, not a model execution on the login node.
        marker=f'{ENV}/bin/python -u hpc/run_kv_slots.py report --root {ROOT}'
        assert marker in cpu
        prep=cpu.replace('kvslots_report','kvslots_recovery_audit').replace(marker,f'{ENV}/bin/python -u {REC}/audit.py prepare')
        cpu=cpu.replace('kvslots_report','kvslots_final_audit')+f'\n{ENV}/bin/python -u {REC}/audit.py finish\n'
        jobs={}
        for name,body,dependency in [('prepare',prep,None),('missing20',gpu,'prepare'),('report',cpu,'missing20')]:
            with c.open_sftp() as s:
                with s.open(REC+'/'+name+'.sh','w') as f:f.write(body)
            (local/(name+'.sh')).write_text(body)
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={REC}/{name}-%j.out --error={REC}/{name}-%j.err '
            if dependency:cmd+='--dependency=afterok:'+jobs[dependency]+' '
            _,o,e=c.exec_command(cmd+REC+'/'+name+'.sh');job=o.read().decode().strip();error=e.read().decode();assert o.channel.recv_exit_status()==0,error
            jobs[name]=job
            with c.open_sftp() as s:
                with s.open(REC+'/jobs.json','w') as f:f.write(json.dumps(jobs))
            (local/'jobs.json').write_text(json.dumps(jobs,indent=2));print(name,job,'Final result ETA ~3 hours after GPU allocation',flush=True)
        (local/'audit.py').write_text(AUDIT)
    finally:c.close()


if __name__=='__main__':main()
