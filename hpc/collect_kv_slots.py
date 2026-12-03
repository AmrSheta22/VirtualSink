"""Read-only, compact observations for the submitted slot-count campaign."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect
from deploy_kv_slots import ROOT,ENV,REPO


def main():
    remote='''import json,subprocess,datetime
from pathlib import Path
r=Path(ROOT);jobs=dict(x.split() for x in (r/'jobs.tsv').read_text().splitlines())
recoveries=sorted((r/'allocation').glob('confirmation-recovery-*/jobs.json'),key=lambda p:p.stat().st_mtime)
if recoveries:
 for name,job in json.loads(recoveries[-1].read_text()).items():jobs['recovery-'+name]=job
result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'jobs':jobs,'prepared':(r/'prepared.json').exists(),'slots':{},'logs':{}}
result['evaluation_counts']={phase:len(list((r/'results'/phase).glob('*/*/complete.json'))) for phase in ['dev','test']}
result['queue']=subprocess.check_output(['squeue','-j',','.join(jobs.values()),'-o','%.18i %.28j %.12T %.10M %.18N'],text=True)
result['accounting']=subprocess.check_output(['sacct','-n','-P','-j',','.join(jobs.values()),'--format=JobIDRaw,JobName,State,ExitCode,ElapsedRaw,NodeList'],text=True)
for slots in [1,4,8]:
 p=r/('slots'+str(slots));row={}
 for name in ['initializer.json','validation.json']:
  if (p/name).exists():row[name]=json.loads((p/name).read_text())
 row['training']={}
 for seed in [1729,1730]:
  t=p/'training'/('mixture-2048-'+str(seed));f=t/'metrics.jsonl';lines=f.read_text().splitlines() if f.exists() else []
  row['training'][str(seed)]={'records':len(lines),'last':json.loads(lines[-1]) if lines else None,'qualified':(t/'summary.json').exists()}
 result['slots'][str(slots)]=row
for name,job in jobs.items():
 if name not in ['prepare','gate1','gate4','gate8','pair1','pair4','pair8'] and not name.startswith('recovery-'):continue
 logroot=recoveries[-1].parent if name.startswith('recovery-') else r/'logs'
 for f in logroot.glob('*-'+job+'*.out'):
  result['logs'][f.name]='\\n'.join(f.read_text().splitlines()[-7:])
 for f in logroot.glob('*-'+job+'*.err'):
  result['logs'][f.name]='\\n'.join(f.read_text().splitlines()[-12:])
print(json.dumps(result))
'''.replace('ROOT',repr(ROOT))
    c=connect()
    try:
        _,o,e=c.exec_command(ENV+'/bin/python -c '+shlex.quote(remote));raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err
        result=json.loads(raw);local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True)
        (local/'latest-status.json').write_text(json.dumps(result,indent=2))
        print(result['queue'])
        print(json.dumps({k:v for k,v in result.items() if k in ['prepared','slots','logs','evaluation_counts']},indent=2))
    finally:c.close()


if __name__=='__main__':main()
