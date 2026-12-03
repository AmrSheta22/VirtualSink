"""Read compact continuation status and fetch completed evidence."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect
from deploy_qwen_continuation import ROOT,ENV,REPO
def main():
    c=connect()
    try:
        code=f'''import json
from pathlib import Path
r=Path({ROOT!r});out={{'prepared':(r/'prepared.json').exists(),'runs':[],'gpu_proofs':[],'logs':[]}}
for p in sorted(r.glob('size*/qwen/training/*')):
 rows=(p/'metrics.jsonl').read_text().splitlines() if (p/'metrics.jsonl').exists() else []
 out['runs'].append({{'case':p.name,'last':json.loads(rows[-1]) if rows else None,'initial':json.loads((p/'initial.json').read_text()) if (p/'initial.json').exists() else None,'qualified':(p/'summary.json').exists(),'diverged':(p/'DIVERGED.json').exists(),'development_cells':len(list(p.glob('development/*/*/complete.json')))}})
for p in (r/'allocation/observations').glob('*.json'):out['gpu_proofs'].append(json.loads(p.read_text()))
for p in sorted((r/'logs').glob('*')):
 if p.suffix in ['.out','.err']:
  lines=p.read_text().splitlines();out['logs'].append({{'name':p.name,'tail':lines[-6:]}})
print(json.dumps(out,indent=2))
'''
        _,o,e=c.exec_command(ENV+'/bin/python -c '+shlex.quote(code));raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err
        print(raw);local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True);(local/'status.json').write_text(raw)
        with c.open_sftp() as s:
            for name in ['prepared.json','statistics.json','FINAL-VERIFIED.json']:
                tmp=local/(name+'.download')
                try:s.get(ROOT+'/'+name,str(tmp));tmp.replace(local/name)
                except FileNotFoundError:tmp.unlink(missing_ok=True)
        _,o,e=c.exec_command("squeue -u alex116u1 -o '%i %j %T %M %N %R'");print(o.read().decode())
    finally:c.close()
if __name__=='__main__':main()
