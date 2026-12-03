"""Submit exactly two fresh initialization pilots: memory role bias -4 and -2."""
import argparse
import hashlib
import io
import json
import shlex
import tarfile
from pathlib import Path

from bibalex_remote import connect, execute

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'artifacts/block-memory-qwen05-20261018-r1'
DATA = '/cluster/users/alex116u1/data/qwen05-long-uptraining-20261014-r1/data'
RUNTIME = '/cluster/users/alex116u1/data/qwen15-sink-ablations-20261011-r2/release/hpc/hpc_runtime.sh'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    name = f'block-memory-init-qwen05-20261024-r{args.attempt}'
    local = ROOT / 'artifacts' / name
    remote = '/cluster/users/alex116u1/data/' + name
    old = json.loads((REFERENCE / 'source-sha256.json').read_text())
    architecture_files = ['block_memory.py', 'native.py', 'qwen.py', 'recurrent_sink.py',
                          'train_recurrent.py', 'recurrent_data.py', 'data.py']
    for filename in architecture_files:
        filename = 'src/virtualsink/uptraining/' + filename
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != old[filename]:
            raise ValueError('cannot reuse prior architecture gate for changed backend: ' + filename)
    gate = (REFERENCE / 'gate.json').read_bytes()
    if json.loads(gate)['status'] != 'passed' or json.loads(gate)['job'] != '217401':
        raise ValueError('verified prior GPU gate required')
    local.mkdir(exist_ok=False)
    paths = list((ROOT / 'src').rglob('*.py')) + [ROOT / n for n in [
        'hpc/run_block_memory.py', 'hpc/run_block_initialization.py',
        'hpc/collect_block_initialization.py', 'hpc/deploy_block_initialization.py',
        'tests/test_block_initialization.py', 'tests/test_block_memory.py', 'tests/test_recurrent_sink.py']]
    files = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(paths)}
    client = connect()
    try:
        with client.open_sftp() as sftp:
            with sftp.open(RUNTIME, 'rb') as source:
                files['hpc/hpc_runtime.sh'] = source.read()
            with sftp.open(DATA + '/manifest.json', 'rb') as source:
                data_manifest = source.read()
            if hashlib.sha256(data_manifest).hexdigest() != json.loads((REFERENCE / 'plan.json').read_text())['data_manifest_sha256']:
                raise ValueError('corpus changed since the reference pilot')
            (local / 'data-manifest.json').write_bytes(data_manifest)
            (local / 'gate.json').write_bytes(gate)
            hashes = {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
            (local / 'source-sha256.json').write_text(json.dumps(hashes, indent=2))
            with tarfile.open(local / 'release.tar.gz', 'w:gz') as archive:
                for filename, content in files.items():
                    entry = tarfile.TarInfo(filename); entry.size = len(content)
                    archive.addfile(entry, io.BytesIO(content))
            plan = dict(name=name, remote=remote, data=DATA,
                data_manifest_sha256=hashlib.sha256(data_manifest).hexdigest(),
                prior_gate_sha256=hashlib.sha256(gate).hexdigest(), prior_gate_job='217401',
                architecture_files_unchanged=architecture_files,
                reference='block-memory-qwen05-20261018-r1',
                model='Qwen/Qwen2.5-0.5B', revision='060db6499f32faf8b98477b0a26969ef7d8b9987',
                arms=dict(bias4=-4., bias2=-2.), no_new_minus8_training=True,
                seed=1729, steps=128, capacity=128, block_size=128, segment=256, unroll=2,
                mode='memory only; pretrained backbone frozen', learning_rate=.01,
                null_bias=-8., null_weight=0., fresh_pretrained_each_arm=True,
                initial_probe='first 512 train-document tokens, no updates, fresh state',
                final_probe='same 512 train tokens, no updates, fresh state',
                diagnostics='per-layer/head role attention; snapshot physical and pooled K/V RMS; initial/final biases',
                validation='one longest full article, no model selection',
                test='two longest full articles, all original content/role/FIFO interventions',
                walltime_hours=12, checkpoint='fixed final step, save every16 updates',
                limitations=['one seed, small frozen-backbone pilot', '512-token TBPTT horizon',
                    'growing memory bank; physical cache matches but total state differs',
                    'reference test articles previously inspected; exploratory comparison'])
            (local / 'plan.json').write_text(json.dumps(plan, indent=2))
            scripts = {}
            for label, bias in plan['arms'].items():
                script = f'''#!/bin/bash
#SBATCH --job-name=block_init_{label}
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp013,comp016
#SBATCH --nodelist=comp002
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
set -euo pipefail
cd {remote}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={remote}/release/src
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
status 'RUNNING block-memory initialization {bias}'
python -m pytest -q tests/test_block_initialization.py tests/test_block_memory.py tests/test_recurrent_sink.py
python -u hpc/run_block_initialization.py --root {remote} --memory-bias {bias}
'''
                scripts[label + '.sh'] = script
                (local / (label + '.sh')).write_bytes(script.encode('utf-8'))
            q = shlex.quote(remote)
            if execute(client, f'set -e; test ! -e {q}; mkdir -p {q}/release {q}/logs'):
                raise RuntimeError('remote isolation failed')
            for filename in ['release.tar.gz', 'source-sha256.json', 'plan.json', 'gate.json', *scripts]:
                sftp.put(str(local / filename), remote + '/' + filename)
            if execute(client, f'set -e; tar -xzf {q}/release.tar.gz -C {q}/release; bash -n {q}/bias4.sh; bash -n {q}/bias2.sh'):
                raise RuntimeError('shell validation failed')
            command = f'''set -e
cd {remote}
test ! -e jobs.tsv
for arm in bias4 bias2; do
job=$(sbatch --parsable --output="logs/$arm-%j.out" --error="logs/$arm-%j.err" "$arm.sh")
printf '%s\\t%s\\n' "$arm" "$job" >> jobs.tsv
done
cat jobs.tsv
'''
            if execute(client, command):
                raise RuntimeError('submission failed; inspect remote jobs.tsv before retrying')
            sftp.get(remote + '/jobs.tsv', str(local / 'jobs.tsv'))
    finally:
        client.close()


if __name__ == '__main__':
    main()
