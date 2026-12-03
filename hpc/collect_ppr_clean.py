"""Read-only Stage-A collection. Never submits jobs or opens confirmation."""
import argparse
import hashlib
import json
from pathlib import Path

from deploy_landmark_rank_probe import connect
from deploy_ppr_clean import capture

ROOT=Path(__file__).resolve().parents[1]


def collect(name):
    if name not in ('ppr-clean-rebuild-20261106-v2','ppr-clean-rebuild-20261106-v3',
                    'ppr-clean-readout-20261106-r1'):
        raise ValueError('unknown versioned Stage A release')
    local=ROOT/'artifacts'/name;remote='/nfs/slurm/alex005/VirtualSink/experiments/'+name
    jobs=dict(line.split() for line in (local/'jobs.tsv').read_text().splitlines())
    c=connect();c.get_transport().set_keepalive(15)
    try:
        job=jobs['qualification']
        joblist=','.join(jobs.values())
        status=capture(c,f'squeue -j {joblist} -o "%.20i %.12T %.12M %.30R"; sacct -j {joblist} --format=JobID,State,ExitCode,Elapsed -n; tail -n 15 {remote}/logs/qualify-{job}.out; tail -n 20 {remote}/logs/qualify-{job}.err')
        (local/'latest-scheduler-status.txt').write_text(status);print(status)
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            def fetch(name):
                try:s.stat(remote+'/'+name)
                except FileNotFoundError:return None
                destination=local/name;destination.parent.mkdir(parents=True,exist_ok=True)
                temporary=destination.with_suffix('.download')
                s.get(remote+'/'+name,str(temporary),prefetch=True,max_concurrent_prefetch_requests=32)
                temporary.replace(destination);return destination
            for name in ('cache-gate.json','progress.json','FAILED.json','complete.json'):
                path=fetch('qualification/'+name)
                if path:print(name,path.read_text()[:1500])
            complete=local/'qualification/complete.json'
            if complete.exists():
                path=fetch('qualification/scores.jsonl');expected=json.loads(complete.read_text())['scores_sha256']
                if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('downloaded scores differ')
            if complete.exists() or (local/'qualification/FAILED.json').exists():
                for suffix in ('out','err'):fetch(f'logs/qualify-{job}.{suffix}')
            stopped=fetch('SCIENTIFIC-STOP.json')
            if stopped:print('SCIENTIFIC_STOP',stopped.read_text())
            for name in ('cache-gate.json','progress.json','FAILED.json','complete.json'):
                path=fetch('replication/'+name)
                if path:print('replication/'+name,path.read_text()[:1500])
            complete=local/'replication/complete.json'
            if complete.exists():
                path=fetch('replication/scores.jsonl')
                if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(complete.read_text())['scores_sha256']:
                    raise ValueError('replication scores differ')
    finally:c.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='ppr-clean-rebuild-20261106-v3')
    collect(parser.parse_args().name)
