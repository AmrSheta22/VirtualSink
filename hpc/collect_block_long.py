"""Read-only compact gate/training/full-article progress collection."""
import argparse
import json
from pathlib import Path

from bibalex_remote import connect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--scores', action='store_true')
    args = parser.parse_args()
    name = f'block-memory-long-qwen05-20261026-r{args.attempt}'
    local = Path(__file__).resolve().parents[1] / 'artifacts' / name
    remote = '/cluster/users/alex116u1/data/' + name
    jobs = dict(line.split('\t') for line in (local / 'jobs.tsv').read_text().splitlines())
    if not all(value.isdigit() for value in jobs.values()):
        raise ValueError('invalid job IDs')
    client = connect()
    try:
        _, out, _ = client.exec_command('sacct -j ' + ','.join(jobs.values()) + ' -P -n -o JobID,State,Elapsed,ExitCode')
        report = dict(jobs=jobs, accounting=out.read().decode().splitlines(), logs={}, progress={}, evaluations={})
        with client.open_sftp() as sftp:
            def get(filename):
                target = local / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    temporary = target.with_suffix(target.suffix + '.download')
                    sftp.get(remote + '/' + filename, str(temporary))
                    temporary.replace(target)
                    return target
                except FileNotFoundError:
                    return None
            for label, job in jobs.items():
                tails = {}
                for suffix in ('out', 'err'):
                    filename = f'logs/{label}-{job}.{suffix}'
                    path = get(filename)
                    if path:
                        tails[suffix] = path.read_text().splitlines()[-6:]
                if any(tails.values()):
                    report['logs'][label] = tails
            path = get('gate.json')
            if path:
                report['gate'] = json.loads(path.read_text())
            for arm in ('block', 'null', 'fifo'):
                progress = {}
                for filename in ('metrics.jsonl', 'complete.json', 'paused.json', 'transfer.json'):
                    path = get(f'runs/{arm}/{filename}')
                    if path:
                        if filename.endswith('jsonl'):
                            rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{')]
                            progress['latest'] = rows[-3:]
                        else:
                            progress[filename] = json.loads(path.read_text())
                report['progress'][arm] = progress
            for policy in ('block', 'no_memory', 'zero_values', 'virtual_disabled', 'null', 'fifo'):
                path = get(f'eval/{policy}/result.json')
                if path:
                    report['evaluations'][policy] = json.loads(path.read_text())
                if args.scores:
                    get(f'eval/{policy}/scores.jsonl')
        (local / 'observation.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        client.close()


if __name__ == '__main__':
    main()
