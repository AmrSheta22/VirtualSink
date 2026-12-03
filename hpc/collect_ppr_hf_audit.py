"""Read-only collection of the independent reference audit."""
import hashlib
import json

from deploy_ppr_hf_audit import LOCAL,REMOTE,connect,capture


def collect():
    jobs=dict(line.split() for line in (LOCAL/'jobs.tsv').read_text().splitlines());job=jobs['audit']
    c=connect();c.get_transport().set_keepalive(15)
    try:
        output=capture(c,f'squeue -j {job} -o "%.20i %.12T %.12M %.30R"; sacct -j {job} --format=JobID,State,ExitCode,Elapsed -n; tail -n 20 {REMOTE}/logs/audit-{job}.out; tail -n 25 {REMOTE}/logs/audit-{job}.err')
        print(output);(LOCAL/'latest-scheduler-status.txt').write_text(output)
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            def fetch(name):
                try:s.stat(REMOTE+'/'+name)
                except FileNotFoundError:return None
                path=LOCAL/name;path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.download')
                s.get(REMOTE+'/'+name,str(tmp),prefetch=True,max_concurrent_prefetch_requests=32);tmp.replace(path);return path
            for name in ['environment.json','weight-identity.json','ordinary-hf-bridge.json','results/progress.json',
                         'results/FAILED.json','results/complete.json','REPORT.json','REPORT.md']:
                path=fetch(name)
                if path and name not in ('environment.json','weight-identity.json'):print(name,path.read_text()[:2200])
            done=LOCAL/'results/complete.json'
            if done.exists():
                path=fetch('results/comparisons.jsonl')
                if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(done.read_text())['comparisons_sha256']:
                    raise ValueError('downloaded comparisons mismatch')
            if done.exists() or (LOCAL/'results/FAILED.json').exists():
                for suffix in ('out','err'):fetch(f'logs/audit-{job}.{suffix}')
    finally:c.close()


if __name__=='__main__':collect()
