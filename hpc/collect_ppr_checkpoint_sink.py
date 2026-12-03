"""Read-only MOHESR collection; never submits additional experiments."""
import hashlib
import json
from deploy_ppr_checkpoint_sink import LOCAL,REMOTE,connect,capture


def collect():
    job=dict(line.split() for line in (LOCAL/'jobs.tsv').read_text().splitlines())['factorial']
    c=connect();c.get_transport().set_keepalive(15)
    try:
        status=capture(c,f'''squeue -j {job} -o "%.20i %.12T %.12M %.30R"
sacct -j {job} --format=JobID,State,ExitCode,Elapsed -n
if [ -f {REMOTE}/logs/factorial-{job}.out ]; then tail -n 20 {REMOTE}/logs/factorial-{job}.out; fi
if [ -f {REMOTE}/logs/factorial-{job}.err ]; then tail -n 25 {REMOTE}/logs/factorial-{job}.err; fi
''')
        print(status);(LOCAL/'latest-scheduler-status.txt').write_text(status)
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            def fetch(name):
                try:s.stat(REMOTE+'/'+name)
                except FileNotFoundError:return None
                path=LOCAL/name;path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.download')
                s.get(REMOTE+'/'+name,str(tmp),prefetch=True,max_concurrent_prefetch_requests=32);tmp.replace(path);return path
            for name in ('environment.json','checkpoint-differences.json','weight-identities.json','results/progress.json',
                         'results/FAILED.json','results/complete.json','REPORT.json','REPORT.md'):
                path=fetch(name)
                if path and name not in ('environment.json','checkpoint-differences.json','weight-identities.json'):
                    print(name,path.read_text()[:2000])
            done=LOCAL/'results/complete.json'
            if done.exists():
                path=fetch('results/scores.jsonl')
                if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(done.read_text())['scores_sha256']:
                    raise ValueError('downloaded factorial scores differ')
            if done.exists() or (LOCAL/'results/FAILED.json').exists():
                for suffix in ('out','err'):fetch(f'logs/factorial-{job}.{suffix}')
    finally:c.close()


if __name__=='__main__':collect()
