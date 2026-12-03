"""Read-only collection, preserving trace hashes and archived releases."""
import argparse
import hashlib
import json
from deploy_ppr_sink_mechanism import LOCAL,REMOTE,connect,capture


def collect(partial=False,traces=False):
    job=dict(l.split() for l in (LOCAL/'jobs.tsv').read_text().splitlines())['measurement'];c=connect()
    c.get_transport().set_keepalive(15)
    try:
        status=capture(c,f'''squeue -j {job} -o "%.20i %.12T %.12M %.30R"
sacct -j {job} --format=JobID,State,ExitCode,Elapsed -n
if [ -f {REMOTE}/logs/measure-{job}.out ]; then tail -n 20 {REMOTE}/logs/measure-{job}.out; fi
if [ -f {REMOTE}/logs/measure-{job}.err ]; then tail -n 30 {REMOTE}/logs/measure-{job}.err; fi
''')
        print(status);(LOCAL/'latest-scheduler-status.txt').write_text(status)
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            def fetch(n):
                try:s.stat(REMOTE+'/'+n)
                except FileNotFoundError:return None
                path=LOCAL/n;path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.download')
                s.get(REMOTE+'/'+n,str(tmp),prefetch=True,max_concurrent_prefetch_requests=32);tmp.replace(path);return path
            for n in ('environment.json','model-identity.json','results/progress.json','results/FAILED.json','results/complete.json',
                      'REPORT.json','REPORT.md','LAYER-HEAD-MEASUREMENTS.csv'):
                path=fetch(n)
                if path and n.startswith(('results/','REPORT.')):print(n,path.read_text()[:1800])
            done=LOCAL/'results/complete.json';scores=None
            if done.exists() or partial:scores=fetch('results/scores.jsonl')
            if done.exists() and hashlib.sha256(scores.read_bytes()).hexdigest()!=json.loads(done.read_text())['scores_sha256']:
                raise ValueError('downloaded scores differ')
            if scores and traces:
                for row in map(json.loads,scores.read_text().splitlines()):
                    path=fetch(row['trace_file'])
                    if hashlib.sha256(path.read_bytes()).hexdigest()!=row['trace_sha256']:raise ValueError('downloaded trace differs')
            if done.exists() or (LOCAL/'results/FAILED.json').exists():
                for suffix in ('out','err'):fetch(f'logs/measure-{job}.{suffix}')
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');p.add_argument('--traces',action='store_true');args=p.parse_args();collect(args.partial,args.traces)
