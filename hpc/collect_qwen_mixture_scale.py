"""Compact progress, paired GPU proof and downloaded final artifacts."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect
from deploy_qwen_mixture_scale import REPO,ENV
ROOT='/cluster/users/alex116u1/data/qwen-kv-mixture-scale-20261124-v3'

def main():
    c=connect();local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True)
    code=f'''import json,datetime,time
from pathlib import Path
r=Path({ROOT!r});out={{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root':str(r),'prepared':(r/'prepared.json').exists(),'selection':(r/'selection.json').exists(),'verified':(r/'FINAL-VERIFIED.json').exists(),'sizes':{{}},'budgets_gpu_hours':{{}}}}
for size in ['05','15']:
 a=r/('size'+size);cases=[]
 for p in sorted((a/'qwen/training').glob('*')):
  if not p.is_dir():continue
  rows=(p/'metrics.jsonl').read_text().splitlines() if (p/'metrics.jsonl').exists() else [];last={{}}
  for line in reversed(rows):
   try:last=json.loads(line);break
   except ValueError:continue
  cases.append({{'case':p.name,'step':last.get('step',0),'elapsed_seconds':last.get('elapsed_seconds'),'qualified':(p/'summary.json').exists(),'diverged':(p/'DIVERGED.json').exists()}})
 gate=a/'qwen/full-length-gate.json';out['sizes'][size]={{'gate':json.loads(gate.read_text()) if gate.exists() else None,'training':cases,'cells':{{phase:len(list((a/'qwen/results'/phase).glob('*/*/complete.json'))) for phase in ['dev','test']}}}}
for phase in ['train','dev','test']:
 rows=[json.loads(p.read_text()) for p in (r/'allocation/budgets'/phase).glob('*.json')];out['budgets_gpu_hours'][phase]=sum(max(x['gpu_seconds'],max(0,time.time()-x['started_epoch'])*x['gpus']) if x['state']=='RUNNING' else x['gpu_seconds'] for x in rows)/3600
proofs=[json.loads(p.read_text()) for p in (r/'allocation/observations').glob('*.json')];out['gpu_assignments']=[{{k:x.get(k) for k in ['label','host','gpu_uuid','job_id','step_id']}} for x in proofs]
print(json.dumps(out,indent=2))
'''
    try:
        _,o,e=c.exec_command(ENV+'/bin/python -c '+shlex.quote(code));raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err;(local/'latest-status.json').write_text(raw);print(raw)
        _,o,e=c.exec_command("squeue -u alex116u1 -o '%.18i %.18j %.10T %.10M %R'");print(o.read().decode())
        with c.open_sftp() as s:
            for name in ['prepared.json','selection.json','statistics.json','FINAL-VERIFIED.json']:
                temp=local/(name+'.download')
                try:s.get(ROOT+'/'+name,str(temp));json.loads(temp.read_text());temp.replace(local/name)
                except FileNotFoundError:
                    if temp.exists():temp.unlink()
            for size in ['05','15']:
                for name in ['validation.json','full-length-gate.json']:
                    temp=local/(size+'-'+name+'.download')
                    try:s.get(ROOT+'/size'+size+'/qwen/'+name,str(temp));json.loads(temp.read_text());temp.replace(local/(size+'-'+name))
                    except FileNotFoundError:
                        if temp.exists():temp.unlink()
        if json.loads(raw)['verified']:
            from plot_qwen_mixture_scale import plot
            plot(local)
    finally:c.close()

if __name__=='__main__':main()
