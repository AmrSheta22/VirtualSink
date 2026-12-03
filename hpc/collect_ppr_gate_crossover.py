"""Collect atomic diagnostic results without creating placeholders for missing files."""
import json
from pathlib import Path

from deploy_temporal_ppr import mohesr_connect, execute
from deploy_ppr_gate_crossover import LOCAL, REMOTE


def main():
    job=(LOCAL/'jobs.tsv').read_text().split()[1]
    c=mohesr_connect()
    try:
        execute(c,f'sacct -j {job} --format=JobID,State,ExitCode,Elapsed -n',True)
        with c.open_sftp() as s:
            def fetch(name):
                try:
                    with s.open(REMOTE+'/'+name,'rb') as handle: data=handle.read()
                except FileNotFoundError:return None
                target=LOCAL/name;target.parent.mkdir(parents=True,exist_ok=True)
                temporary=target.with_suffix(target.suffix+'.download')
                temporary.write_bytes(data);temporary.replace(target)
                return data
            for name in [f'logs/evaluate-{job}.out',f'logs/evaluate-{job}.err','REPORT.json','REPORT.md','INCOMPLETE.json']:
                data=fetch(name)
                if data is not None and name.endswith(('.out','.err')):
                    print(name+'\n'+'\n'.join(data.decode().splitlines()[-16:]),flush=True)
            rows=[]
            for case in s.listdir(REMOTE+'/results'):
                records={}
                for name in ['identity.json','original.json','bias_disabled.json','complete.json','FAILED.json']:
                    raw=fetch('results/'+case+'/'+name)
                    if raw is not None:records[name]=json.loads(raw)
                if 'complete.json' in records:
                    rows.append(dict(case=case,status='complete',deltas=records['complete.json']['deltas']))
                elif 'FAILED.json' in records:
                    rows.append(dict(case=case,status='failed',error=records['FAILED.json']))
                else:rows.append(dict(case=case,status='in_progress'))
            summary=dict(complete=sum(x['status']=='complete' for x in rows),
                         failed=[x for x in rows if x['status']=='failed'],
                         active=[x['case'] for x in rows if x['status']=='in_progress'])
            print(json.dumps(summary,indent=2),flush=True)
            (LOCAL/'latest-status.json').write_text(json.dumps(dict(summary=summary,cases=rows),indent=2)+'\n')
    finally:c.close()


if __name__=='__main__':main()
