"""Read-only Bibalex scheduler/log/outcome collection."""
import json
import hashlib
from deploy_ppr_swa_reader_bibalex import LOCAL,REMOTE,connect,command


def collect():
    job=dict(line.split() for line in (LOCAL/'jobs.tsv').read_text().splitlines())['reader'];c=connect()
    try:
        status=command(c,f'''squeue -j {job} -o "%.12i %.12T %.12M %.25R"
sacct -j {job} --format=JobID,State,ExitCode,Elapsed -n
if [ -f {REMOTE}/logs/reader-{job}.out ]; then tail -n 22 {REMOTE}/logs/reader-{job}.out; fi
if [ -f {REMOTE}/logs/reader-{job}.err ]; then tail -n 25 {REMOTE}/logs/reader-{job}.err; fi
''')
        print(status);(LOCAL/'latest-scheduler-status.txt').write_text(status)
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            def fetch(name):
                try:s.stat(REMOTE+'/'+name)
                except FileNotFoundError:return None
                path=LOCAL/name;path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.download')
                s.get(REMOTE+'/'+name,str(tmp),prefetch=True,max_concurrent_prefetch_requests=32);tmp.replace(path);return path
            for name in ('cpu-reference.json','cpu-reference.npz','port-gate.json','PORT-FAILED.json','environment.json',
                         'model-identity.json','results/cache-gate.json','results/progress.json','results/FAILED.json',
                         'results/complete.json','REPORT.md','REPORT.json','gpu-packages.txt'):
                path=fetch(name)
                if path and name.endswith('.json'):print(name,path.read_text()[:1300])
            done=LOCAL/'results/complete.json'
            if done.exists():
                path=fetch('results/scores.jsonl')
                if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(done.read_text())['scores_sha256']:raise ValueError('scores changed')
            for suffix in ('out','err'):fetch(f'logs/reader-{job}.{suffix}')
    finally:c.close()


if __name__=='__main__':collect()
