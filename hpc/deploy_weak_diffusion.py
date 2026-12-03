"""Freeze diagnostics and12 controlled weak-diffusion trials on Bibalex."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shlex
import tarfile

from bibalex_remote import connect,execute
from weak_diffusion_probe import build_probe,content_hash

REPO=Path(__file__).resolve().parents[1]
NAME='swa-weak-diffusion-20261105-r1'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/cluster/users/alex116u1/data/'+NAME
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
DATA='/cluster/users/alex116u1/data/phase3-k80-20260909/data/qwen05'
CANONICAL=REPO/'artifacts/swa-diffusion-warmstart-20261104-r1/evidence/bibalex'


def plan(probe):
    layers=list(range(24));every4=list(range(3,24,4))
    methods={
        'frozen_swa':dict(hops=1,capacity=128,alpha=.1,eta=0.,diffusion_layers=[]),
        'frozen_wide_swa':dict(hops=1,capacity=251,alpha=.1,eta=0.,diffusion_layers=[]),
        'weak_all':dict(hops=2,capacity=128,alpha=.9,eta=.1,diffusion_layers=layers),
        'weak_every4':dict(hops=2,capacity=128,alpha=.9,eta=.1,diffusion_layers=every4),
    }
    cases=[];orders={}
    for seed in [1729,2718,3141]:
        order=list(range(2,8194));random.Random(seed).shuffle(order);orders[str(seed)]=order[:1024]
        group=[dict(id=f'{method}-seed{seed}',method=method,seed=seed,sink='frozen',
            mode='anchored_ppr',sink_position_capacity=128,**cfg) for method,cfg in methods.items()]
        random.Random(seed+20261105).shuffle(group);cases.extend(group)
    canonical=json.loads((CANONICAL/'identity.json').read_text())
    return dict(model='Qwen/Qwen2.5-0.5B',methods=list(methods),cases=cases,seeds=[1729,2718,3141],
        steps=512,seq_len=512,accumulation=2,chunk_size=32,capacity=128,lr=2e-5,
        validation_blocks=16,test_blocks=64,validation_indices=list(range(16)),test_indices=list(range(80,144)),
        validation_steps=[32,64,128,256,384,512],training_order=orders,input_tokens_per_trial=524288,
        data_dir=DATA,diagnostic_validation_indices=[0,1],diagnostic_eta_grid=[.05,.1,.25],
        canonical_prefix_file_sha256=canonical['prefix_file_sha256'],
        canonical_prefix_tensor_sha256=canonical['prefix_tensor_sha256'],
        probe_content_sha256=content_hash(probe),probe_tokenizer_sha256=hashlib.sha256((LOCAL/'tokenizer.json').read_bytes()).hexdigest(),
        fixed_configuration='eta0.1 selected BEFORE diagnostics; no outcome-driven tuning; alpha0.9,mix1 means0.9PV+0.1P2V',
        optimizer='AdamW LR2e-5 warmup32/cosine512,weight_decay0.01,clip1',
        sink='same four canonical nonzero training-prefix KV; coordinates0..3 and virtual-query saturation127 FIXED across every arm, including wide',
        precision='fp32',mode='attention-only all projections in ALL layers for EVERY arm',auxiliary='none',concurrency=4,
        checkpoint='every128 optimizer updates; exact identity recovery into fresh attempt',
        test_policy='new blocks80..143, disjoint from pilot0..15 and warm-start16..79, same previously inspected corpus',
        retrieval='Frozen counterfactual color probe:512tokens,distances64/120/160/240/320,two backgrounds,eight colors,near-copy and missing-fact controls. No training on benchmark; near accuracy>=.75 required for capability interpretation.',
        diagnostics='pretrained baseline inputs,conditional P2 mass outside W,value geometry,2-validation-block single-layer losses; descriptive,not proof of mechanism',
        scope='512-update reset-block weak-diffusion comparison plus qualified synthetic next-token retrieval; no streaming or isolated kernel-speed claim',
        remote_root=REMOTE)


def freeze():
    LOCAL.mkdir(parents=True,exist_ok=True)
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('release already submitted; choose a new revision')
    if not (LOCAL/'tokenizer.json').exists():
        identity=json.loads((CANONICAL/'identity.json').read_text())
        c=connect()
        try:
            with c.open_sftp() as s:s.get(identity['manifest']['model_path']+'/tokenizer.json',str(LOCAL/'tokenizer.json'))
        finally:c.close()
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(LOCAL/'tokenizer.json'))
    probe=build_probe(lambda text:tokenizer.encode(text,add_special_tokens=False).ids)
    (LOCAL/'probe.json').write_text(json.dumps(probe,indent=2)+'\n')
    (LOCAL/'plan.json').write_text(json.dumps(plan(probe),indent=2)+'\n')
    (LOCAL/'canonical-prefix.pt').write_bytes((CANONICAL/'frozen-prefix.pt').read_bytes())
    names=['src/virtualsink/__init__.py','src/virtualsink/uptraining/__init__.py']
    names+=['src/virtualsink/attention/'+n+'.py' for n in ['__init__','query_sink','baselines']]
    names+=['src/virtualsink/uptraining/'+n+'.py' for n in ['data','native','qwen','train','value_diffusion',
        'diffusion_diagnostics','frozen_prefix','frozen_window_sinks','alternating_windows','evaluate_sinks']]
    names+=['tests/'+n+'.py' for n in ['test_weak_diffusion','test_diffusion_schedule','test_value_diffusion',
        'test_diffusion_frozen_prefix','test_swa_uptraining','test_native_uptraining','test_frozen_window_sinks']]
    names+=['hpc/'+n for n in ['run_value_diffusion.py','run_diffusion_warmstart.py','run_weak_diffusion.py',
        'weak_diffusion_probe.py','deploy_weak_diffusion.py','hpc_runtime.sh']]
    hashes={n:hashlib.sha256((REPO/n).read_bytes()).hexdigest() for n in names}
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as tar:
        for name in names:tar.add(REPO/name,arcname=name)
    return probe


def main():
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');a=p.parse_args()
    probe=freeze();print('FROZEN_PLAN',LOCAL,'probe_groups',len(probe['groups']),flush=True)
    gpu='''#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --no-requeue
'''
    setup=f'''set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
'''
    gate=f'''#!/bin/bash
#SBATCH --job-name=weak_diffusion_gate
{gpu}#SBATCH --time=00:30:00
{setup}
python -u -m pytest -q tests/test_weak_diffusion.py tests/test_diffusion_schedule.py tests/test_value_diffusion.py tests/test_diffusion_frozen_prefix.py tests/test_swa_uptraining.py tests/test_native_uptraining.py tests/test_frozen_window_sinks.py
python -u hpc/run_weak_diffusion.py prepare --root {REMOTE}
'''
    trial=f'''#!/bin/bash
#SBATCH --job-name=weak_diffusion_trial
{gpu}#SBATCH --time=02:00:00
{setup}
python -u hpc/run_weak_diffusion.py trial --root {REMOTE} --index "$SLURM_ARRAY_TASK_ID"
'''
    for name,text in [('gate.sh',gate),('trial.sh',trial)]:(LOCAL/name).write_bytes(text.encode())
    if not a.submit:return
    c=connect()
    try:
        if execute(c,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results'):
            raise RuntimeError('remote root exists or cannot be created')
        with c.open_sftp() as s:
            for name in ['release.tar.gz','plan.json','source-sha256.json','canonical-prefix.pt','probe.json','gate.sh','trial.sh']:
                s.put(str(LOCAL/name),REMOTE+'/'+name)
        script=f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n gate.sh trial.sh release/hpc/hpc_runtime.sh
gate=$(sbatch --parsable --output=logs/gate-%j.out --error=logs/gate-%j.err gate.sh)
printf 'gate\\t%s\\n' "$gate" > jobs.tsv
trials=$(sbatch --parsable --array=0-11%4 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/trial-%A_%a.out --error=logs/trial-%A_%a.err trial.sh)
printf 'trials\\t%s\\n' "$trials" >> jobs.tsv
cat jobs.tsv
'''
        if execute(c,'bash -c '+shlex.quote(script)):raise RuntimeError('submission failed; inspect authoritative jobs.tsv')
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
    finally:c.close()


if __name__=='__main__':main()
