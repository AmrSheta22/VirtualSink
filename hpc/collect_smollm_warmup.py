"""Read both stages without altering the frozen experiment."""
import json,shlex
from bibalex_remote import connect
from deploy_smollm_warmup import ROOT,EXT,ENV,REPO
def main():
    c=connect()
    try:
        for root in [ROOT,EXT]:
            code=f'''import json
from pathlib import Path
r=Path({root!r});out={{'root':str(r),'prepared':(r/'prepared.json').exists(),'runs':[],'gpu_proofs':[],'logs':[],'cells':len(list(r.glob('size*/qwen/results/*/*/*/complete.json'))),'models':[]}}
for p in sorted(r.glob('models/*/*')):out['models'].append({{'file':str(p.relative_to(r)),'bytes':p.stat().st_size}})
for p in sorted(r.glob('size*/qwen/training/*')):
 rows=(p/'metrics.jsonl').read_text().splitlines() if (p/'metrics.jsonl').exists() else []
 out['runs'].append({{'case':p.name,'last':json.loads(rows[-1]) if rows else None,'qualified':(p/'summary.json').exists(),'diverged':(p/'DIVERGED.json').exists()}})
for p in (r/'allocation/observations').glob('*.json'):out['gpu_proofs'].append(json.loads(p.read_text()))
for p in sorted((r/'logs').glob('*')):
 if p.suffix in ['.out','.err']:
  lines=p.read_text().splitlines();out['logs'].append({{'name':p.name,'tail':lines[-10:]}})
print(json.dumps(out,indent=2))
'''
            _,o,e=c.exec_command(ENV+'/bin/python -c '+shlex.quote(code));raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err;out=json.loads(raw)
            local=REPO/'artifacts'/root.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True);(local/'status.json').write_text(raw)
            print(root,'prepared',out['prepared'],'cells',out['cells']);print('RUNS',json.dumps(out['runs']))
            for log in out['logs']:
                if log['tail']:print(log['name'],'\n'+'\n'.join(log['tail']))
            with c.open_sftp() as s:
                for name in ['prepared.json','statistics.json','FINAL-VERIFIED.json']:
                    tmp=local/(name+'.download')
                    try:s.get(root+'/'+name,str(tmp));tmp.replace(local/name)
                    except FileNotFoundError:tmp.unlink(missing_ok=True)
        _,o,e=c.exec_command("squeue -u alex116u1 -o '%i %j %T %M %N %R'");print(o.read().decode())
    finally:c.close()
if __name__=='__main__':main()
