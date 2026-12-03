"""Collect small progress files; optionally retrieve complete per-token diagnostics."""
import argparse
import json
from pathlib import Path

from bibalex_remote import connect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--scores', action='store_true')
    args = parser.parse_args()
    name = f'block-memory-init-qwen05-20261024-r{args.attempt}'
    local = Path(__file__).resolve().parents[1] / 'artifacts' / name
    remote = '/cluster/users/alex116u1/data/' + name
    jobs = dict(line.split('\t') for line in (local / 'jobs.tsv').read_text().splitlines())
    if not all(value.isdigit() for value in jobs.values()):
        raise ValueError('invalid job IDs')
    client = connect()
    try:
        _, out, _ = client.exec_command('sacct -j ' + ','.join(jobs.values()) + ' -P -n -o JobID,State,Elapsed,ExitCode')
        result = dict(jobs=jobs, accounting=out.read().decode().splitlines(), outputs={})
        with client.open_sftp() as sftp:
            for arm, job in jobs.items():
                names = [f'logs/{arm}-{job}.out', f'logs/{arm}-{job}.err']
                names += [f'{arm}/block/{filename}' for filename in (
                    'train.jsonl', 'initial-profile.json', 'final-profile.json', 'result.json')]
                if args.scores:
                    names.append(f'{arm}/block/scores.jsonl')
                summary = {}
                for filename in names:
                    target = local / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        sftp.get(remote + '/' + filename, str(target))
                    except FileNotFoundError:
                        continue
                    if filename.endswith(('.out', '.err')):
                        summary[filename] = target.read_text().splitlines()[-7:]
                    elif filename.endswith('train.jsonl'):
                        rows = [json.loads(line) for line in target.read_text().splitlines()]
                        summary['training'] = [{k: v for k, v in r.items() if k != 'mean_role_mass_by_layer_head'} for r in rows[-2:]]
                    elif filename.endswith('profile.json'):
                        data = json.loads(target.read_text())
                        heads = [h for layer in data['mean_role_mass_by_layer_head'] for h in layer]
                        summary[Path(filename).name] = dict(tokens=data['tokens'],
                            mean_role_mass=[sum(h[i] for h in heads) / len(heads) for i in range(4)])
                    elif filename.endswith('result.json'):
                        summary['result'] = json.loads(target.read_text())
                result['outputs'][arm] = summary
        (local / 'observation.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    finally:
        client.close()


if __name__ == '__main__':
    main()
