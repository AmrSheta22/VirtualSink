"""Freeze an isolated two-cluster pilot; never overwrite a submitted release.

Actions: freeze, bibalex, mohesr-kernel, mohesr-trials, collect.
Model/data transfer streams between authenticated SFTP connections; credentials
and full model weights are never copied into the local release or archive.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import shlex
import tarfile

from bibalex_remote import connect as bibalex_connect
from deploy_mohesr_full512 import connect as connect_host
from deploy_mohesr_full512 import command as mohesr_command

REPO = Path(__file__).resolve().parents[1]
NAME = 'temporal-ppr-block-routing-20261104-r2'
LOCAL = REPO/'artifacts'/NAME
BIB = '/cluster/users/alex116u1/data/'+NAME
MOH = '/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
DATA = '/cluster/users/alex116u1/data/phase3-k80-20260909/data/qwen05'
ENV = '/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
MOH_ENV = '/nfs/slurm/alex005/VirtualSink/venv-modern'
ASSET_ORIGIN = '/cluster/users/alex116u1/data/temporal-ppr-block-routing-20261104-r1'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def execute(client, script, mohesr=False):
    if mohesr: return mohesr_command(client, script)
    _, out, _ = client.exec_command('bash -c '+shlex.quote(script))
    out.channel.set_combine_stderr(True)
    result = out.read().decode()
    print(result, end='', flush=True)
    if out.channel.recv_exit_status(): raise RuntimeError('Bibalex command failed')
    return result


def mohesr_connect():
    import time
    for attempt in range(3):
        try:
            return connect_host('hpclogin.mohesr.gov.eg', 'alex005', 'private_mohesr',
                'known_hosts_mohesr', (REPO/'server_access/password_mohesr.txt').read_text().strip())
        except TimeoutError:
            if attempt == 2: raise
            print('Transient MOHESR TCP timeout; retrying transport only', flush=True)
            time.sleep(5)


def freeze():
    import sys
    sys.path.insert(0, str(REPO/'src'))
    from virtualsink.attention.temporal_ppr import RouterConfig
    if (LOCAL/'plan.json').exists(): raise RuntimeError('immutable local release already exists')
    LOCAL.mkdir(parents=True, exist_ok=True)
    base = RouterConfig()
    from dataclasses import replace
    methods = {
        'frozen_swa': replace(base, method='swa'),
        'frozen_budget_swa': replace(base, method='swa', window=192),
        'semantic_topk': replace(base, method='semantic'),
        'ppr_static_k8': replace(base, semantic_mix=0.),
        'ppr_semantic_k4': replace(base, steps=4),
        'ppr_semantic_k8': base,
        'ppr_semantic_k8_raw': replace(base, gate='raw'),
        'ppr_semantic_k8_ungated': replace(base, gate='none'),
    }
    seeds = [1729, 2718, 3141]; cases = []; orders = {}
    for seed in seeds:
        order = list(range(512)); random.Random(seed).shuffle(order)
        orders[str(seed)] = order[:24]
        for name, cfg in methods.items():
            router = asdict(cfg); router.pop('backend')
            cases.append(dict(id=f'{name}-seed{seed}', method=name, seed=seed, router=router))
    random.Random(20261104).shuffle(cases)
    plan = dict(model='Qwen/Qwen2.5-0.5B', model_revision='060db6499f32faf8b98477b0a26969ef7d8b9987',
        seeds=seeds, methods=list(methods), cases=cases, training_order=orders,
        seq_len=512, steps=24, accumulation=1, lr=2e-5, chunk_size=32,
        validation_blocks=4, test_blocks=8, concurrency=4,
        scope='24-update implementation pilot on reused pinned WikiText reset blocks; no long-context retrieval, streaming, production speedup or general quality claim. Compare paired seeds within a hardware/backend only.',
        budgets='128 local real tokens + up to 2*32 remote tokens + 4 frozen KV; budget SWA=192 real +4. All historical token KV remains resident.',
        sink_coordinates='identical frozen prefix scores in all arms, saturation at original W=128; canonical training-prefix capture on MOHESR, exact bytes transferred to Bibalex',
        routing='first-token query per block, completed mean raw key landmarks, shared KV-head routes; sparse support local+dyadic, semantic weights do not add arbitrary ANN edges',
        gates='normalized over all eligible reachable remote blocks; persist at evaluation unless explicit ungated ablation')
    write(LOCAL/'plan.json', plan)
    names = sorted(p.relative_to(REPO).as_posix() for p in (REPO/'src').rglob('*.py'))
    names += ['tests/test_temporal_ppr.py', 'tests/test_temporal_ppr_reporting.py', 'tests/test_diffusion_frozen_prefix.py',
              'tests/test_frozen_window_sinks.py', 'hpc/run_temporal_ppr.py',
              'hpc/deploy_temporal_ppr.py', 'hpc/hpc_runtime.sh', 'pyproject.toml',
              'docs/temporal-ppr-block-routing-20261104.md']
    hashes = {n: hashlib.sha256((REPO/n).read_bytes()).hexdigest() for n in names}
    write(LOCAL/'source-sha256.json', hashes)
    with tarfile.open(LOCAL/'release.tar.gz', 'w:gz') as archive:
        for name in names: archive.add(REPO/name, arcname=name)
    print('FROZEN', LOCAL, 'cases', len(cases), flush=True)


def stage(client, root, mohesr=False):
    execute(client, f'set -eu; test ! -e {root}; mkdir -p {root}/release {root}/logs {root}/results {root}/assets/model {root}/assets/data', mohesr)
    with client.open_sftp() as sftp:
        for name in ['release.tar.gz', 'plan.json', 'source-sha256.json']:
            sftp.put(str(LOCAL/name), root+'/'+name)
    execute(client, f'cd {root}; tar -xzf release.tar.gz -C release', mohesr)


def script(root, name, backend, body, mohesr=False, hours='02:00:00', array=None):
    if mohesr and name == 'trial':
        # MOHESR limits submitted tasks. Four workers still execute all 24
        # frozen cases in separate Python processes, without changing budgets.
        body = ('for ((case_index=SLURM_ARRAY_TASK_ID; case_index<24; case_index+=4)); do\n'
                +body.replace('--index "$SLURM_ARRAY_TASK_ID"', '--index "$case_index"')+'\ndone')
    directives = ('''#SBATCH --partition=main
#SBATCH --gres=gpu:1
''' if mohesr else '''#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016
''')
    env = MOH_ENV if mohesr else ENV
    content = f'''#!/bin/bash
#SBATCH --job-name=tppr_{name}
{directives}#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time={hours}
#SBATCH --no-requeue
set -euo pipefail
cd {root}/release
export VIRTUALSINK_ENV={env}
source hpc/hpc_runtime.sh
export PYTHONPATH={root}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
{body}
'''
    return content


def upload_text(client, root, name, text):
    (LOCAL/name).write_bytes(text.encode())
    with client.open_sftp() as sftp: sftp.put(str(LOCAL/name), root+'/'+name)


def bibalex():
    client = bibalex_connect()
    try:
        if (LOCAL/'frozen-prefix.pt').exists() and (LOCAL/'mohesr-gate-triton.json').exists():
            canonical_gate = json.loads((LOCAL/'mohesr-gate-triton.json').read_text())
            prefix = (LOCAL/'frozen-prefix.pt').read_bytes()
            if not canonical_gate['passed'] or hashlib.sha256(prefix).hexdigest() != canonical_gate['prefix_file_sha256']:
                raise ValueError('local canonical prefix identity mismatch')
        else:
            canonical = mohesr_connect()
            try:
                with canonical.open_sftp() as sftp:
                    canonical_gate = json.loads(sftp.open(MOH+'/gate-triton.json').read())
                    if not canonical_gate['passed']: raise RuntimeError('canonical MOHESR gate not passed')
                    with sftp.open(MOH+'/frozen-prefix.pt', 'rb') as handle: prefix = handle.read()
            finally: canonical.close()
        stage(client, BIB)
        with client.open_sftp() as sftp:
            with sftp.open(BIB+'/frozen-prefix.pt', 'wb') as handle: handle.write(prefix)
            manifest = json.loads(sftp.open(DATA+'/manifest.json').read())
            if manifest['revision'] != json.loads((LOCAL/'plan.json').read_text())['model_revision']:
                raise ValueError('checkpoint revision mismatch')
            model = manifest['model_path']
            model_files = [n for n in sftp.listdir(model) if n=='config.json' or n.endswith('.safetensors') or n=='model.safetensors.index.json']
        links = [(DATA+'/'+s['file'], BIB+'/assets/data/'+s['file']) for s in manifest['splits'].values()]
        links += [(model+'/'+n, BIB+'/assets/model/'+n) for n in model_files]
        execute(client, 'set -eu\n'+'\n'.join('ln -s '+shlex.quote(a)+' '+shlex.quote(b) for a, b in links))
        hashcode = "import hashlib,json,pathlib; r=pathlib.Path("+repr(BIB)+"); p=r/'assets'; files=sorted(x for x in p.rglob('*') if x.is_file()); (r/'assets-sha256.json').write_text(json.dumps({str(x.relative_to(p)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files},indent=2)+'\\n')"
        execute(client, ENV+'/bin/python -c '+shlex.quote(hashcode))
        with client.open_sftp() as sftp: sftp.get(BIB+'/assets-sha256.json', str(LOCAL/'assets-sha256.json'))
        gate = script(BIB, 'gate', 'reference', f'python -u -m pytest -q tests/test_temporal_ppr.py tests/test_temporal_ppr_reporting.py tests/test_diffusion_frozen_prefix.py tests/test_frozen_window_sinks.py\npython -u hpc/run_temporal_ppr.py prepare --root {BIB} --backend reference', hours='00:45:00')
        trial = script(BIB, 'trial', 'reference', f'python -u hpc/run_temporal_ppr.py trial --root {BIB} --backend reference --index "$SLURM_ARRAY_TASK_ID"')
        upload_text(client, BIB, 'bibalex-gate.sh', gate); upload_text(client, BIB, 'bibalex-trial.sh', trial)
        submit(client, BIB, 'bibalex-gate.sh', 'bibalex-trial.sh')
    finally: client.close()


def submit(client, root, gate_script, trial_script, mohesr=False):
    trial_array = '0-3%4' if mohesr else '0-23%4'
    commands = f'''set -euo pipefail
cd {root}
bash -n {gate_script} {trial_script}
gate=$(sbatch --parsable --output=logs/gate-%j.out --error=logs/gate-%j.err {gate_script})
printf 'gate\\t%s\\n' "$gate" >> jobs.tsv
trials=$(sbatch --parsable --array={trial_array} --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/trial-%A_%a.out --error=logs/trial-%A_%a.err {trial_script})
printf 'trials\\t%s\\n' "$trials" >> jobs.tsv
cat jobs.tsv
'''
    execute(client, commands, mohesr)
    with client.open_sftp() as sftp: sftp.get(root+'/jobs.tsv', str(LOCAL/('mohesr-jobs.tsv' if mohesr else 'bibalex-jobs.tsv')))


def schedule_report(client, root, backend, array_id, mohesr=False):
    """A dependent CPU report checks all cases; incomplete arrays fail visibly."""
    text = script(root, 'report', backend,
        f'python -u hpc/run_temporal_ppr.py report --root {root} --backend {backend}',
        mohesr, '00:15:00')
    text = text.replace('#SBATCH --gres=gpu:1\n', '').replace('#SBATCH --mem=24G', '#SBATCH --mem=8G')
    upload_text(client, root, backend+'-report.sh', text)
    execute(client, f'''set -euo pipefail
cd {root}
report=$(sbatch --parsable --dependency=afterany:{array_id} --output=logs/report-%j.out --error=logs/report-%j.err {backend}-report.sh)
printf 'report\\t%s\\n' "$report" >> jobs.tsv
cat jobs.tsv
''', mohesr)


def mohesr_kernel():
    c = mohesr_connect()
    try:
        stage(c, MOH, True)
        content = script(MOH, 'kernel_gate', 'triton', 'python -u -m pytest -q tests/test_temporal_ppr.py', True, '00:30:00')
        upload_text(c, MOH, 'mohesr-kernel.sh', content)
        execute(c, f'cd {MOH}; job=$(sbatch --parsable --output=logs/kernel-%j.out --error=logs/kernel-%j.err mohesr-kernel.sh); printf "kernel_gate\\t%s\\n" "$job" > jobs.tsv; cat jobs.tsv', True)
    finally: c.close()


def mohesr_trials():
    target = mohesr_connect()
    target.get_transport().set_keepalive(15)
    origin = bibalex_connect()
    try:
        with origin.open_sftp() as src, target.open_sftp() as dst:
            # Use the already-pinned r1 assets; r1 queued Bibalex jobs were
            # intentionally cancelled when the cluster became busy. Its files
            # and successful kernel gate remain preserved, never overwritten.
            manifest = json.loads(src.open(ASSET_ORIGIN+'/assets-sha256.json').read())
            for name, digest in manifest.items():
                destination = MOH+'/assets/'+name
                try:
                    dst.stat(destination)
                    raise RuntimeError('refuse to overwrite asset '+name)
                except FileNotFoundError: pass
                size = src.stat(ASSET_ORIGIN+'/assets/'+name).st_size
                transferred = 0; hasher = hashlib.sha256()
                print('TRANSFER_START', name, size, flush=True)
                with src.open(ASSET_ORIGIN+'/assets/'+name, 'rb') as read, dst.open(destination, 'wb') as write_handle:
                    read.prefetch(size, max_concurrent_requests=64)
                    write_handle.set_pipelined(True)
                    while True:
                        chunk = read.read(8*1024*1024)
                        if not chunk: break
                        write_handle.write(chunk); hasher.update(chunk); transferred += len(chunk)
                        if transferred%(128*1024*1024)==0: print('TRANSFER_PROGRESS', name, transferred, flush=True)
                if transferred != size or hasher.hexdigest() != digest: raise ValueError('transfer source mismatch')
                print('TRANSFER_COMPLETE', name, transferred, flush=True)
            for name in ('assets-sha256.json',):
                with src.open(ASSET_ORIGIN+'/'+name, 'rb') as read, dst.open(MOH+'/'+name, 'wb') as write_handle:
                    write_handle.write(read.read())
        gate = script(MOH, 'gate', 'triton', f'python -u -m pytest -q tests/test_temporal_ppr.py\npython -u hpc/run_temporal_ppr.py prepare --root {MOH} --backend triton', True, '00:45:00')
        trial = script(MOH, 'trial', 'triton', f'python -u hpc/run_temporal_ppr.py trial --root {MOH} --backend triton --index "$SLURM_ARRAY_TASK_ID"', True)
        upload_text(target, MOH, 'mohesr-gate.sh', gate); upload_text(target, MOH, 'mohesr-trial.sh', trial)
        submit(target, MOH, 'mohesr-gate.sh', 'mohesr-trial.sh', True)
    finally: origin.close(); target.close()


def collect():
    for name, connect, root in [('bibalex', bibalex_connect, BIB), ('mohesr', mohesr_connect, MOH)]:
        c = connect()
        try:
            with c.open_sftp() as sftp:
                def walk(remote, local):
                    local.mkdir(parents=True, exist_ok=True)
                    for entry in sftp.listdir_attr(remote):
                        import stat
                        if stat.S_ISDIR(entry.st_mode):
                            if entry.filename in ('results', 'logs') or remote != root:
                                walk(remote+'/'+entry.filename, local/entry.filename)
                        elif entry.filename.endswith(('.json', '.jsonl', '.md', '.tsv', '.out', '.err')):
                            sftp.get(remote+'/'+entry.filename, str(local/entry.filename))
                walk(root, LOCAL/name)
        finally: c.close()


def inspect():
    c = mohesr_connect()
    try:
        execute(c, f'squeue -u alex005; tail -n 80 {MOH}/logs/gate-*.out {MOH}/logs/gate-*.err {MOH}/logs/trial-*.out {MOH}/logs/trial-*.err', True)
        with c.open_sftp() as s:
            for name in ['jobs.tsv', 'gate-triton.json', 'transfer-recovery.json']:
                try: s.get(MOH+'/'+name, str(LOCAL/('mohesr-'+name)))
                except FileNotFoundError: pass
            if (LOCAL/'mohesr-gate-triton.json').exists():
                gate = json.loads((LOCAL/'mohesr-gate-triton.json').read_text())
                if gate['passed']: s.get(MOH+'/frozen-prefix.pt', str(LOCAL/'frozen-prefix.pt'))
            progress = []
            for case in s.listdir(MOH+'/results'):
                for attempt in s.listdir(MOH+'/results/'+case):
                    folder = MOH+'/results/'+case+'/'+attempt
                    for result in ['complete.json', 'FAILED.json', 'progress.json']:
                        try:
                            row = json.loads(s.open(folder+'/'+result).read())
                            progress.append(dict(case=case, status=result,
                                step=row.get('step', row.get('steps')), ce=row.get('ce'), error=row.get('message')))
                            break
                        except FileNotFoundError: pass
            print(json.dumps(progress, indent=2), flush=True)
            write(LOCAL/'mohesr-progress.json', progress)
    finally: c.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['freeze', 'bibalex', 'mohesr-kernel', 'mohesr-trials', 'collect', 'inspect'])
    a = p.parse_args()
    {'freeze': freeze, 'bibalex': bibalex, 'mohesr-kernel': mohesr_kernel,
     'mohesr-trials': mohesr_trials, 'collect': collect, 'inspect': inspect}[a.action]()
