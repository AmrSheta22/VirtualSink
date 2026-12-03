"""New scientific amendment; immutable archives, one gated Stage-A continuation."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import tarfile

from deploy_landmark_rank_probe import connect
from deploy_ppr_clean import capture

ROOT=Path(__file__).resolve().parents[1]
NAME='ppr-clean-readout-20261106-r1'
LOCAL=ROOT/'artifacts'/NAME
BASE='/nfs/slurm/alex005/VirtualSink/experiments/'
REMOTE=BASE+NAME
ORIGINAL=BASE+'ppr-long-distance-20261105-r1'
SOURCE=BASE+'temporal-ppr-block-routing-20261104-r2'
PARENT=BASE+'ppr-clean-rebuild-20261106-v3'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
FILES=['hpc/ppr_clean_benchmark.py','hpc/ppr_clean_router.py','hpc/ppr_clean_model.py',
       'hpc/ppr_clean_analysis.py','hpc/ppr_answer_readout.py','hpc/run_ppr_clean.py',
       'hpc/analyze_ppr_clean.py','hpc/deploy_ppr_readout.py',
       'tests/test_ppr_clean.py','tests/test_ppr_clean_analysis.py','tests/test_ppr_readout.py',
       'docs/ppr-clean-rebuild-20261106.md','docs/ppr-readout-repair-20261106.md']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def batch(name,limit,body):
    return f'''#!/bin/bash
#SBATCH --job-name=ppr_readout_{name}
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time={limit}
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={ORIGINAL}/release/hpc:{SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PPR_CLEAN_TOKENIZER={REMOTE}/tokenizer.json
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
{body}
'''


def freeze():
    if (LOCAL/'protocol.json').exists():raise RuntimeError('already frozen; use a new release')
    from tokenizers import Tokenizer
    from ppr_clean_benchmark import build_dataset
    parent=ROOT/'artifacts/ppr-clean-rebuild-20261106-v3'
    previous=json.loads((parent/'protocol.json').read_text())
    stop=json.loads((parent/'SCIENTIFIC-STOP.json').read_text())
    if not stop['stopped'] or not json.loads((parent/'qualification/complete.json').read_text())['complete']:
        raise ValueError('previous study must remain stopped')
    LOCAL.mkdir(exist_ok=False)
    token_path=parent/'tokenizer.json';tokenizer=Tokenizer.from_file(str(token_path))
    data=build_dataset(lambda s:tokenizer.encode(s,add_special_tokens=False).ids,readout='qa-v2',seed_start=870000)
    data['format']='ppr-clean-factorial-qa-v2'
    (LOCAL/'development.json').write_text(json.dumps(data,indent=2)+'\n')
    (LOCAL/'tokenizer.json').write_bytes(token_path.read_bytes())
    parent_names=['protocol.json','development.json','source-sha256.json','release.tar.gz',
                  'qualification/complete.json','qualification/scores.jsonl','SCIENTIFIC-STOP.json']
    plan=dict(version=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),timezone='Africa/Cairo',
        scientific_protocol_sha256=sha(ROOT/'docs/ppr-readout-repair-20261106.md'),
        inherited_protocol_sha256=sha(ROOT/'docs/ppr-clean-rebuild-20261106.md'),
        parent_root=PARENT,parent_hashes={n:sha(parent/n) for n in parent_names},
        original_root=ORIGINAL,dependency_hashes=previous['dependency_hashes'],
        tokenizer_sha256=sha(token_path),development_sha256=sha(LOCAL/'development.json'),
        independent_development_backgrounds=12,prompts_per_direct_policy=384,qualification_rows=96,
        development_seed_start=870000,answer_readout='whole-answer-v2',generation_tokens=16,leading_blank_lines=2,
        strict_generated_accuracy_always_reported=True,
        competence='each family: near-full>=.75 AND max(far-full,whole-question-oracle)>=.75',
        qualification_policies=['full_attention','whole_question_oracle','near_copy','near_full_attention'],
        direct_policies=previous['direct_policies'],training_seeds=[1729],
        stage_a_gpu_hours=12,prior_campaign_gpu_seconds=1007,qualification_job_hours=2,replication_job_hours=9,
        stage_b_gpu_hours=12,stage_c_gpu_hours=48,total_gpu_hours=72,maximum_execution_recoveries=1,
        gate_policy='none',local_tokens=128,remote_blocks_per_kv_group=2,block_tokens=32,
        parameter_sha256=previous['parameter_sha256'],prefix_sha256=previous['prefix_sha256'],
        primary='PPR minus strongest development-selected direct normalized whole-answer generated accuracy',
        minimum_useful_generated_accuracy_gain=.05,confirmation_seed_start=970000,
        confirmation_family_counts=[43,43,42],confirmation_status='UNGENERATED, UNEVALUATED, no launch path',
        scope='Prospective development amendment after failed task/readout screen. Original failure retained; no PPR attribution or serving claim.')
    (LOCAL/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    (LOCAL/'source-sha256.json').write_text(json.dumps({n:sha(ROOT/n) for n in FILES},indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
        for n in FILES:archive.add(ROOT/n,arcname=n)
    scripts={
        'qualify.sh':batch('competence','02:00:00',
            'python -u -m pytest -q tests/test_ppr_clean.py tests/test_ppr_clean_analysis.py tests/test_ppr_readout.py\n'
            +f'python -u hpc/run_ppr_clean.py qualify --root {REMOTE}'),
        'direct.sh':batch('direct','09:00:00',f'''python -u - <<'PY'
import json,subprocess,sys
from pathlib import Path
root=Path('{REMOTE}');done=json.loads((root/'qualification/complete.json').read_text())
assert done['complete'] and done['rows']==96
if not done['competence_screen_passed']:
    (root/'SCIENTIFIC-STOP.json').write_text(json.dumps({{'stopped':True,'reason':'Prospective amended competence failed; no policy comparisons or confirmation.',
        'original_failed_screen_preserved':True,'confirmation_opened':False}},indent=2)+'\\n')
    print('SCIENTIFIC_STOP task/readout gate',flush=True)
else:
    subprocess.run([sys.executable,'-u','hpc/run_ppr_clean.py','replicate','--root',str(root)],check=True)
PY''')}
    for n,body in scripts.items():(LOCAL/n).write_bytes(body.encode())
    (LOCAL/'scripts-sha256.json').write_text(json.dumps({n:sha(LOCAL/n) for n in scripts},indent=2)+'\n')
    print('READOUT_FROZEN',NAME,'backgrounds=12 prompts=384 competence_rows=96',flush=True)


def submit():
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('already submitted')
    plan=json.loads((LOCAL/'protocol.json').read_text())
    expected={ORIGINAL+'/'+n:h for n,h in plan['dependency_hashes'].items()}
    expected.update({PARENT+'/'+n:h for n,h in plan['parent_hashes'].items()})
    c=connect();c.get_transport().set_keepalive(15)
    try:
        result=capture(c,'sha256sum -- '+' '.join(shlex.quote(p) for p in expected))
        actual={line.split(None,1)[1]:line.split(None,1)[0] for line in result.splitlines()}
        if actual!=expected:raise ValueError('pinned dependency/parent hashes differ')
        capture(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs')
        with c.open_sftp() as s:
            for n in ['protocol.json','source-sha256.json','scripts-sha256.json','development.json','tokenizer.json','release.tar.gz','qualify.sh','direct.sh']:
                s.put(str(LOCAL/n),REMOTE+'/'+n)
        output=capture(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n qualify.sh direct.sh
qual=$(sbatch --parsable --output=logs/qualify-%j.out --error=logs/qualify-%j.err qualify.sh)
printf 'qualification\\t%s\\n' "$qual" > jobs.tsv
direct=$(sbatch --parsable --dependency="afterok:$qual" --kill-on-invalid-dep=yes --output=logs/direct-%j.out --error=logs/direct-%j.err direct.sh)
printf 'replication\\t%s\\n' "$direct" >> jobs.tsv
cat jobs.tsv
''')
        (LOCAL/'jobs.tsv').write_text(output);print('READOUT_SUBMITTED\n'+output,flush=True)
    finally:c.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--submit',action='store_true');args=parser.parse_args()
    if not (LOCAL/'protocol.json').exists():freeze()
    if args.submit:submit()
