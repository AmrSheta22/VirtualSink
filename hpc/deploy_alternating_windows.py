"""Freeze, submit, inspect and conditionally advance the Bibalex experiment.

No Git publication or modification of existing releases. Only this experiment's
jobs are submitted. All numerical/data work runs in Slurm.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex
import sys
import tarfile
import time

from bibalex_remote import connect, execute

REPO = Path(__file__).resolve().parents[1]
NAME = 'alternating-windows-20261027'
LOCAL = REPO / 'artifacts' / NAME
REMOTE = '/cluster/users/alex116u1/data/' + NAME
RUNTIME = '/cluster/users/alex116u1/data/qwen15-sink-ablations-20261011-r2/release/hpc/hpc_runtime.sh'
BASE_LOCAL = LOCAL
REUSE = None
ATTEMPT = 1


def save_state(value):
    old = json.loads((LOCAL / 'state.json').read_text()) if (LOCAL / 'state.json').exists() else {}
    old.update(value)
    old['updated_unix'] = time.time()
    (LOCAL / 'state.json').write_text(json.dumps(old, indent=2)+'\n')


def script(name, command, gpu=False, hours='01:00:00'):
    directives = ('#SBATCH --partition=gpu\n#SBATCH --gres=gpu:1\n'
                  '#SBATCH --exclude=comp001,comp004,comp005,comp013,comp014,comp015,comp016\n' if gpu else
                  '#SBATCH --partition=cpu\n#SBATCH --exclude=comp090\n')
    return f'''#!/bin/bash
#SBATCH --job-name=aw_{name}
#SBATCH --account=g.alex116
{directives}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time={hours}
#SBATCH --signal=USR1@600
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/src
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
status 'RUNNING aw_{name}'
{command}
'''


def deploy(client):
    LOCAL.mkdir(parents=True, exist_ok=True)
    if (LOCAL / 'state.json').exists():
        raise RuntimeError('Already deployed: use status or advance; inspect remote jobs before retrying')
    files = {p.relative_to(REPO).as_posix(): p.read_bytes() for p in (REPO / 'src').rglob('*.py')}
    for name in ['hpc/run_alternating_windows.py', 'tests/test_alternating_windows.py',
                 'tests/test_alternating_gate.py', 'hpc/deploy_alternating_windows.py',
                 'docs/alternating-windows-bibalex.md']:
        files[name] = (REPO / name).read_bytes()
    with client.open_sftp() as sftp:
        with sftp.open(RUNTIME, 'rb') as source:
            files['hpc/hpc_runtime.sh'] = source.read()
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
    (LOCAL / 'source-sha256.json').write_text(json.dumps(hashes, indent=2)+'\n')
    with tarfile.open(LOCAL / 'release.tar.gz', 'w:gz') as archive:
        for name, value in files.items():
            info = tarfile.TarInfo(name); info.size = len(value)
            archive.addfile(info, io.BytesIO(value))
    prefix = f'python -u hpc/run_alternating_windows.py '
    suffix = f' --root {REMOTE}'
    scripts = {
        'prepare.sh': script('prepare', prefix+'prepare'+suffix, hours='02:00:00'),
        'gate.sh': script('gate', 'python -m pytest -q tests/test_alternating_windows.py tests/test_alternating_gate.py\n'+prefix+'gate'+suffix, True, '02:00:00'),
        'pilot.sh': script('pilot', prefix+'train'+suffix+' --stage pilot', True, '12:00:00'),
        'decide.sh': script('decide', prefix+'decide'+suffix),
        'large.sh': script('large', prefix+'train'+suffix+' --stage large', True, '2-00:00:00'),
        'evaluate.sh': script('eval', prefix+'evaluate'+suffix, True, '12:00:00'),
        'report.sh': script('report', prefix+'report'+suffix),
    }
    for name in ['prepare.sh', 'gate.sh', 'decide.sh', 'evaluate.sh', 'report.sh']:
        scripts[name] = scripts[name].replace('#SBATCH --signal=USR1@600\n', '')
    q = shlex.quote(REMOTE)
    if execute(client, f'test ! -e {q} && mkdir -p {q}/release {q}/logs {q}/pilot {q}/large {q}/evaluation'):
        raise RuntimeError('Remote root already exists: inspect it; do not submit twice')
    if REUSE:
        previous = shlex.quote(REUSE)
        if execute(client, f'test -f {previous}/data-manifest.json && ln -s {previous}/data {q}/data && ln -s {previous}/model {q}/model && cp {previous}/data-manifest.json {q}/data-manifest.json'):
            raise RuntimeError('Could not reuse verified preparation')
    save_state(dict(remote=REMOTE, phase='uploading', automation='monitor-bibalex-alternating-window-experiment'))
    with client.open_sftp() as sftp:
        for name in ['release.tar.gz', 'source-sha256.json']:
            sftp.put(str(LOCAL / name), REMOTE + '/' + name)
        for name, value in scripts.items():
            (LOCAL / name).write_bytes(value.encode())
            sftp.put(str(LOCAL / name), REMOTE + '/' + name)
    command = f'''set -e
cd {REMOTE}
tar -xzf release.tar.gz -C release
for script in *.sh; do bash -n "$script"; done
test ! -e jobs.tsv
prepare=$(sbatch --parsable --output=logs/prepare-%j.out --error=logs/prepare-%j.err prepare.sh)
printf 'prepare\t%s\n' "$prepare" > jobs.tsv
gate=$(sbatch --parsable --dependency="afterok:$prepare" --kill-on-invalid-dep=yes --output=logs/gate-%j.out --error=logs/gate-%j.err gate.sh)
printf 'gate\t%s\n' "$gate" >> jobs.tsv
pilot=$(sbatch --parsable --array=0-2%2 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/pilot-%A_%a.out --error=logs/pilot-%A_%a.err pilot.sh)
printf 'pilot\t%s\n' "$pilot" >> jobs.tsv
decision=$(sbatch --parsable --dependency="afterok:$pilot" --kill-on-invalid-dep=yes --output=logs/decide-%j.out --error=logs/decide-%j.err decide.sh)
printf 'decision\t%s\n' "$decision" >> jobs.tsv
cat jobs.tsv
'''
    if execute(client, command):
        save_state(dict(phase='submission_requires_inspection'))
        raise RuntimeError('Inspect remote jobs.tsv for partial submission')
    save_state(dict(phase='pilot_submitted'))
    if ATTEMPT != 1:
        path = BASE_LOCAL / 'state.json'
        previous = json.loads(path.read_text())
        previous.update(active_attempt=ATTEMPT, active_state_path=str(LOCAL / 'state.json'), active_remote=REMOTE)
        path.write_text(json.dumps(previous, indent=2)+'\n')


def advance(client):
    with client.open_sftp() as sftp:
        with sftp.open(REMOTE + '/pilot-decision.json') as source:
            decision = json.loads(source.read())
    if not decision['advance']:
        raise RuntimeError('Pilot did not pass: ' + str(decision['reasons']))
    # Atomic directory lock prevents duplicate monitor/manual advancement.
    command = f'''set -e
cd {REMOTE}
test -f pilot-decision.json
mkdir advance.lock
large=$(sbatch --parsable --array=0-11%2 --output=logs/large-%A_%a.out --error=logs/large-%A_%a.err large.sh)
printf 'large\t%s\n' "$large" >> jobs.tsv
evaluation=$(sbatch --parsable --array=0-12%2 --dependency="afterok:$large" --kill-on-invalid-dep=yes --output=logs/eval-%A_%a.out --error=logs/eval-%A_%a.err evaluate.sh)
printf 'evaluation\t%s\n' "$evaluation" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterok:$evaluation" --kill-on-invalid-dep=yes --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\t%s\n' "$report" >> jobs.tsv
cat jobs.tsv
'''
    if execute(client, command):
        raise RuntimeError('Inspect advance.lock and jobs.tsv for partial submission; never blindly retry')
    save_state(dict(phase='large_submitted', pilot_gate=decision))


def status(client):
    execute(client, f'''cd {REMOTE}
cat jobs.tsv
squeue -u alex116u1 -o "%.18i %.25j %.10T %.12M %.25R"
for file in logs/*.out logs/*.err; do [ ! -e "$file" ] || {{ echo "$file"; tail -n 4 "$file"; }}; done
''')
    with client.open_sftp() as sftp:
        for name in ['jobs.tsv', 'data-manifest.json', 'correctness.json', 'pilot-decision.json', 'report.json']:
            temporary = LOCAL / (name + '.download')
            try:
                sftp.stat(REMOTE+'/'+name)
                sftp.get(REMOTE+'/'+name, str(temporary))
                temporary.replace(LOCAL/name)
            except FileNotFoundError:
                if temporary.exists():
                    temporary.unlink()
    if (LOCAL / 'jobs.tsv').exists():
        jobs = dict(line.split('\t') for line in (LOCAL / 'jobs.tsv').read_text().splitlines())
        save_state(dict(jobs=jobs))
    for name in ['pilot-decision.json', 'report.json']:
        if (LOCAL/name).exists() and (LOCAL/name).stat().st_size:
            print(name, (LOCAL/name).read_text(), flush=True)


def main():
    global NAME, LOCAL, REMOTE, REUSE, ATTEMPT
    sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['start', 'status', 'advance'])
    active = json.loads((BASE_LOCAL/'state.json').read_text()).get('active_attempt', 1) if (BASE_LOCAL/'state.json').exists() else 1
    p.add_argument('--attempt', type=int, default=active)
    p.add_argument('--reuse-prepared', default=None)
    args = p.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    ATTEMPT, REUSE = args.attempt, args.reuse_prepared
    if ATTEMPT > 1:
        NAME += '-r' + str(ATTEMPT)
        LOCAL = REPO / 'artifacts' / NAME
        REMOTE = '/cluster/users/alex116u1/data/' + NAME
    client = connect()
    try:
        if args.mode == 'start':
            deploy(client)
        elif args.mode == 'advance':
            advance(client)
        status(client)
    finally:
        client.close()


if __name__ == '__main__':
    main()
