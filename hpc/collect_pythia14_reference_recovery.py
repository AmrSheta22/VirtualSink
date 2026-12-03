"""Read current reference-math recovery without confusing it with old attempts."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect
from deploy_pythia14_reference_recovery import ROOT,ENV,REPO


def main():
    code='''import json,subprocess,datetime,time
from pathlib import Path
r=Path(ROOT);jobs=dict(x.split() for x in (r/'jobs.tsv').read_text().splitlines())
result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root':str(r),'jobs':jobs,
 'cells':{phase:len(list((r/'results'/phase).glob('*/*/complete.json'))) for phase in ['dev','test']},'checkpoints':{},'logs':{},'budgets':{}}
result['queue']=subprocess.check_output(['squeue','-j',','.join(jobs.values()),'-o','%.18i %.28j %.10T %.12M %.25R'],text=True)
result['accounting']=subprocess.check_output(['sacct','-n','-P','-j',','.join(jobs.values()),'--format=JobIDRaw,State,ElapsedRaw,NodeList'],text=True)
for p in sorted((r/'training').iterdir()):
 if not p.is_dir():continue
 result['checkpoints'][p.name]={f:json.loads((p/f).read_text()) for f in ['oracle.json'] if (p/f).exists()}
 result['checkpoints'][p.name]['qualified']=(p/'summary.json').exists()
for name in ['validation.json','all-checkpoints-qualified.json','FINAL-VERIFIED.json','INCOMPLETE.json','dev-BUDGET_EXHAUSTED.json','test-BUDGET_EXHAUSTED.json']:
 p=r/name
 if p.exists():
  value=json.loads(p.read_text());result[name]={k:v for k,v in value.items() if k not in ['training','transition_1020_1024','model_size_interactions','missing']}
  if 'missing' in value:result[name]['missing_count']=len(value['missing'])
for phase in ['dev','test']:
 rows=[json.loads(p.read_text()) for p in (r/'allocation/budgets'/phase).glob('*.json')]
 result['budgets'][phase]={'gpu_hours_so_far':sum(max(x['gpu_seconds'],(time.time()-x['started_epoch'])*x['gpus']) if x['state']=='RUNNING' else x['gpu_seconds'] for x in rows)/3600,'allocations':len(rows)}
for p in sorted((r/'logs').glob('*.out')):
 if p.stat().st_size:result['logs'][p.name]='\\n'.join(p.read_text().splitlines()[-4:])
for p in sorted((r/'logs').glob('*.err')):
 if p.stat().st_size:result['logs'][p.name]=p.read_text()[-2200:]
print(json.dumps(result))
'''.replace('Path(ROOT)',f'Path({ROOT!r})')
    c=connect()
    try:
        _,o,e=c.exec_command(ENV+'/bin/python -c '+shlex.quote(code));raw=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,error
        result=json.loads(raw);local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True)
        (local/'latest-status.json').write_text(json.dumps(result,indent=2));print(result['queue'])
        print(json.dumps({k:v for k,v in result.items() if k not in ['queue','accounting','jobs','root']},indent=2))
    finally:c.close()


if __name__=='__main__':main()
