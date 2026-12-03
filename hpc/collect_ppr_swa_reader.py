"""Read-only status and evidence collection for the fixed-sink SWA study."""
import argparse
import hashlib
import json
from deploy_ppr_swa_reader import LOCAL,REMOTE,connect,capture


def collect(partial=False):
    job=dict(line.split() for line in (LOCAL/'jobs.tsv').read_text().splitlines())['reader']
    c=connect();c.get_transport().set_keepalive(15)
    try:
        status=capture(c,f'''squeue -j {job} -o "%.20i %.12T %.12M %.30R" || true
sacct -j {job} --format=JobID,State,ExitCode,Elapsed -n
if [ -f {REMOTE}/logs/reader-{job}.out ]; then tail -n 20 {REMOTE}/logs/reader-{job}.out; fi
if [ -f {REMOTE}/logs/reader-{job}.err ]; then tail -n 30 {REMOTE}/logs/reader-{job}.err; fi
''')
        print(status);(LOCAL/'latest-scheduler-status.txt').write_text(status)
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            def fetch(name):
                try:s.stat(REMOTE+'/'+name)
                except FileNotFoundError:return None
                target=LOCAL/name;target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_suffix('.download')
                s.get(REMOTE+'/'+name,str(temporary),prefetch=True,max_concurrent_prefetch_requests=32)
                temporary.replace(target);return target
            for name in ('environment.json','model-identity.json','results/cache-gate.json','results/progress.json',
                         'results/FAILED.json','results/complete.json','REPORT.json','REPORT.md'):
                path=fetch(name)
                if path and name.startswith(('results/','REPORT.')):print(name,path.read_text()[:1600])
            done=LOCAL/'results/complete.json'
            if done.exists() or partial:
                path=fetch('results/scores.jsonl')
                if done.exists() and hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(done.read_text())['scores_sha256']:
                    raise ValueError('downloaded scores differ')
            if done.exists() or (LOCAL/'results/FAILED.json').exists():
                for suffix in ('out','err'):fetch(f'logs/reader-{job}.{suffix}')
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');args=p.parse_args();collect(args.partial)
