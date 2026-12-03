"""Collect compact progress without reading confirmation outcomes before sealing."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect
from deploy_weighted_mixture_optimization import ROOT,REPO,ENV


def main():
    global ROOT
    pointer=REPO/'artifacts/latest-weighted-mixture-root.txt'
    if pointer.exists():ROOT=pointer.read_text().strip()
    c=connect();local=REPO/'artifacts'/ROOT.rsplit('/',1)[1]
    try:
        code=f'''import json,datetime
from pathlib import Path
r=Path({ROOT!r});out={{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root':str(r),'prepared':(r/'prepared.json').exists(),'gate':(r/'validation.json').exists(),'selection_sealed':(r/'selection.json').exists(),'final_verified':(r/'FINAL-VERIFIED.json').exists(),'training':[],'cells':{{}}}}
for p in sorted((r/'training').glob('*')):
 if not p.is_dir():continue
 rows=(p/'metrics.jsonl').read_text().splitlines() if (p/'metrics.jsonl').exists() else []
 last=json.loads(rows[-1]) if rows else {{}}
 out['training'].append({{'case':p.name,'step':last.get('step',0),'elapsed_seconds':last.get('elapsed_seconds'),'qualified':(p/'summary.json').exists(),'diverged':(p/'DIVERGED.json').exists()}})
for phase in ['dev','test']:out['cells'][phase]=len(list((r/'results'/phase).glob('*/*/complete.json')))
print(json.dumps(out,indent=2))
'''
        _,o,e=c.exec_command(ENV+'/bin/python -c '+shlex.quote(code));raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err
        (local/'latest-status.json').write_text(raw);print(raw)
        _,o,e=c.exec_command("squeue -u alex116u1 -o '%.18i %.18j %.10T %.10M %R'");print(o.read().decode())
        with c.open_sftp() as s:
            for name in ['prepared.json','validation.json','selection.json','statistics.json','FINAL-VERIFIED.json']:
                temporary=local/(name+'.download')
                try:
                    s.get(ROOT+'/'+name,str(temporary));json.loads(temporary.read_text());temporary.replace(local/name)
                except FileNotFoundError:
                    if temporary.exists():temporary.unlink()
                    if (local/name).exists() and (local/name).stat().st_size==0:(local/name).unlink()
        if json.loads(raw)['final_verified']:
            from plot_weighted_mixture_optimization import plot
            plot(local)
    finally:c.close()


if __name__=='__main__':main()
