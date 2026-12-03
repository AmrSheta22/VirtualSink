"""Freeze and submit matched long block/null/FIFO Qwen uptraining and full evaluation."""
import argparse
import hashlib
import io
import json
import shlex
import tarfile
from pathlib import Path

from bibalex_remote import connect, execute
from virtualsink.uptraining.block_long import COMMON

ROOT = Path(__file__).resolve().parents[1]
DATA = '/cluster/users/alex116u1/data/qwen05-long-uptraining-20261014-r1/data'
RUNTIME = '/cluster/users/alex116u1/data/qwen15-sink-ablations-20261011-r2/release/hpc/hpc_runtime.sh'


def expected_budget(manifest):
    lengths = [r['tokens'] - 1 for r in manifest['splits']['train']['articles']]
    document, offset, tokens, maximum = 0, 0, 0, 0
    for _ in range(COMMON['steps']):
        for _ in range(COMMON['unroll_segments']):
            if document >= len(lengths):
                raise ValueError('insufficient nonrepeated training corpus')
            count = min(COMMON['segment'], lengths[document] - offset)
            offset += count
            tokens += count
            maximum = max(maximum, offset)
            if offset == lengths[document]:
                document, offset = document + 1, 0
    return dict(input_tokens=tokens, cursor=[document, offset], maximum_context=maximum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    name = f'block-memory-long-qwen05-20261026-r{args.attempt}'
    local = ROOT / 'artifacts' / name
    remote = '/cluster/users/alex116u1/data/' + name
    local.mkdir(exist_ok=False)
    extras = ['hpc/deploy_block_long.py', 'hpc/gate_block_long.py', 'hpc/eval_block_long.py',
        'hpc/collect_block_long.py', 'hpc/run_block_memory.py', 'tests/test_block_long.py',
        'tests/test_block_memory.py', 'tests/test_block_initialization.py',
        'tests/test_recurrent_sink.py', 'tests/test_recurrent_training.py']
    paths = list((ROOT / 'src').rglob('*.py')) + [ROOT / name for name in extras]
    files = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(paths)}
    client = connect()
    try:
        with client.open_sftp() as sftp:
            with sftp.open(DATA + '/manifest.json', 'rb') as source:
                data_manifest = source.read()
            manifest = json.loads(data_manifest)
            if (manifest['model'], manifest['revision']) != ('Qwen/Qwen2.5-0.5B', '060db6499f32faf8b98477b0a26969ef7d8b9987'):
                raise ValueError('unexpected pretrained backbone')
            with sftp.open(RUNTIME, 'rb') as source:
                files['hpc/hpc_runtime.sh'] = source.read()
            hashes = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
            (local / 'source-sha256.json').write_text(json.dumps(hashes, indent=2))
            (local / 'data-manifest.json').write_bytes(data_manifest)
            plan = dict(name=name, remote=remote, data=DATA, common=COMMON,
                data_manifest_sha256=hashlib.sha256(data_manifest).hexdigest(), source_sha256=hashes,
                expected_budget=expected_budget(manifest), arms=['block', 'null', 'fifo'],
                gate='two full512-token updates: memory warmup then full backbone; actual model/optimizer/two-stream checkpoint reload',
                training='fresh pretrained for every arm; two ordinary causal CE passes with separate carried states; weight1 each',
                selection='best post-eviction CE on first eligible validation article, first2048 predictions, every256 updates',
                final_evaluation='all57 test plus all57 validation articles in full, longest first, no4K cap',
                policies=['block', 'no_memory', 'zero_values', 'virtual_disabled', 'null', 'fifo'],
                slices_per_arm=2, training_hours_per_slice=160, slurm_training_hours=168,
                differences_from_lstm=['explicit block summaries instead of LSTM', 'memory bias -4, null bias -8, no calibration',
                    'no full-block teacher arm; match ordinary two-pass training', 'new trained null-only control',
                    'growing memory bank, unequal total state budgets', 'full-article final evaluation from the outset'],
                limitations=['one seed', 'articles previously inspected in earlier studies',
                    '512-token gradient horizon despite long carried state', 'two slices only; incomplete is not success'])
            (local / 'plan.json').write_text(json.dumps(plan, indent=2))
            with tarfile.open(local / 'release.tar.gz', 'w:gz') as archive:
                for name, content in files.items():
                    info = tarfile.TarInfo(name); info.size = len(content)
                    archive.addfile(info, io.BytesIO(content))
            def script(job, hours, node, command, memory='32G'):
                return f'''#!/bin/bash
#SBATCH --job-name={job}
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodelist={node}
#SBATCH --exclude=comp013,comp016
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem={memory}
#SBATCH --time={hours}
#SBATCH --signal=USR1@600
set -euo pipefail
cd {remote}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={remote}/release/src
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
status 'RUNNING {job}'
{command}
'''
            scripts = {'gate.sh': script('block_long_gate', '01:00:00', 'comp002',
                'python -m pytest -q tests/test_block_long.py tests/test_block_memory.py tests/test_block_initialization.py tests/test_recurrent_sink.py\n' +
                f'python -u hpc/gate_block_long.py --root {remote}', '48G')}
            nodes = dict(block='comp002', null='comp003', fifo='comp002')
            for arm, node in nodes.items():
                scripts['train-' + arm + '.sh'] = script('block_long_' + arm, '7-00:00:00', node,
                    f'python -u -m virtualsink.uptraining.block_long --root {remote} --arm {arm} --max-hours 160')
            for policy in plan['policies']:
                arm = policy if policy in ('null', 'fifo') else 'block'
                scripts['eval-' + policy + '.sh'] = script('block_eval_' + policy, '2-00:00:00', nodes[arm],
                    f'python -u hpc/eval_block_long.py --root {remote} --policy {policy}')
            # Evaluators finish well before their48-hour limit; do not send training
            # pause signals to inference-only scripts.
            for filename in scripts:
                if filename.startswith('eval-'):
                    scripts[filename] = scripts[filename].replace('#SBATCH --signal=USR1@600\n', '')
                (local / filename).write_bytes(scripts[filename].encode('utf-8'))
            q = shlex.quote(remote)
            if execute(client, f'set -e; test ! -e {q}; mkdir -p {q}/release {q}/logs {q}/runs {q}/eval'):
                raise RuntimeError('isolation failed')
            for filename in ('release.tar.gz', 'source-sha256.json', 'plan.json', *scripts):
                sftp.put(str(local / filename), remote + '/' + filename)
            if execute(client, f'set -e; tar -xzf {q}/release.tar.gz -C {q}/release; for script in {q}/*.sh; do bash -n "$script"; done'):
                raise RuntimeError('batch syntax validation failed')
            command = f'''set -e
cd {remote}
test ! -e jobs.tsv
gate=$(sbatch --parsable --output=logs/gate-%j.out --error=logs/gate-%j.err gate.sh)
printf 'gate\\t%s\\n' "$gate" > jobs.tsv
for arm in block null fifo; do
first=$(sbatch --parsable --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output="logs/$arm-0-%j.out" --error="logs/$arm-0-%j.err" "train-$arm.sh")
printf '%s-0\\t%s\\n' "$arm" "$first" >> jobs.tsv
last=$(sbatch --parsable --dependency="afterok:$first" --kill-on-invalid-dep=yes --output="logs/$arm-1-%j.out" --error="logs/$arm-1-%j.err" "train-$arm.sh")
printf '%s-1\\t%s\\n' "$arm" "$last" >> jobs.tsv
case "$arm" in
block) policies='block no_memory zero_values virtual_disabled';;
null) policies='null';;
fifo) policies='fifo';;
esac
for policy in $policies; do
job=$(sbatch --parsable --dependency="afterok:$last" --kill-on-invalid-dep=yes --output="logs/eval-$policy-%j.out" --error="logs/eval-$policy-%j.err" "eval-$policy.sh")
printf 'eval-%s\\t%s\\n' "$policy" "$job" >> jobs.tsv
done
done
cat jobs.tsv
'''
            if execute(client, command):
                raise RuntimeError('partial submission: inspect remote jobs.tsv before retrying')
            sftp.get(remote + '/jobs.tsv', str(local / 'jobs.tsv'))
    finally:
        client.close()


if __name__ == '__main__':
    main()
