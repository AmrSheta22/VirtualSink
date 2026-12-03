"""Read-only progress/result collection for the long-distance routing screen."""
import argparse
import json

from deploy_ppr_distance import LOCAL,REMOTE
from deploy_temporal_ppr import mohesr_connect,execute


def main():
    p=argparse.ArgumentParser();p.add_argument('--scores',action='store_true');a=p.parse_args()
    jobs=dict(line.split() for line in (LOCAL/'jobs.tsv').read_text().splitlines())
    c=mohesr_connect()
    try:
        execute(c,'squeue -u alex005; sacct -j '+','.join(jobs.values())+' --format=JobID,State,ExitCode,Elapsed -n',True)
        with c.open_sftp() as s:
            def fetch(name):
                try:
                    with s.open(REMOTE+'/'+name,'rb') as handle:raw=handle.read()
                except FileNotFoundError:return None
                local=LOCAL/name;local.parent.mkdir(parents=True,exist_ok=True)
                temporary=local.with_suffix(local.suffix+'.download');temporary.write_bytes(raw);temporary.replace(local)
                return raw
            for name in ['dataset-identity.json','gate.json','qualification-progress.json','qualification.json',
                         'REPORT.json','REPORT.md','INCOMPLETE.json']:
                raw=fetch(name)
                if raw is not None and name in ['gate.json','qualification-progress.json']:
                    print(name+' '+raw.decode(),flush=True)
            for entry in s.listdir(REMOTE+'/logs'):
                raw=fetch('logs/'+entry)
                if raw is not None:
                    tail=raw.decode().splitlines()[-12:]
                    if tail:print(entry+'\n'+'\n'.join(tail),flush=True)
            status=[]
            for policy in s.listdir(REMOTE+'/results'):
                for name in ['complete.json','FAILED.json','progress.json']:
                    raw=fetch('results/'+policy+'/'+name)
                    if raw is not None:
                        row=json.loads(raw);status.append(dict(policy=policy,status=name,rows=row.get('rows'),error=row.get('message')))
                        break
                if a.scores:fetch('results/'+policy+'/scores.jsonl')
            fetch('dataset.json') if a.scores else None
            (LOCAL/'latest-status.json').write_text(json.dumps(status,indent=2)+'\n')
            print(json.dumps(status,indent=2),flush=True)
    finally:c.close()


if __name__=='__main__':main()
