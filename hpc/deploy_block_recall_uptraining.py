"""Submit isolated matrix-memory recall uptraining and held-out recall evaluation."""
import io,json,tarfile,hashlib,shlex
from pathlib import Path
from bibalex_remote import connect,execute
ROOT=Path(__file__).resolve().parents[1]
NAME='block-memory-recall-uptraining-qwen05-20261031-r1'
TRAINING='/cluster/users/alex116u1/data/block-memory-long-qwen05-20261026-r1'
REMOTE='/cluster/users/alex116u1/data/'+NAME
from virtualsink.uptraining.block_recall_uptraining import ARMS,CFG
def main():
 local=ROOT/'artifacts'/NAME;local.mkdir(exist_ok=False)
 with tarfile.open(ROOT/'artifacts/block-memory-long-qwen05-20261026-r1/release.tar.gz') as archive:
  files={m.name:archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
 for name in ('hpc/eval_block_recall_uptraining.py','hpc/deploy_block_recall_uptraining.py','src/virtualsink/uptraining/long_retrieval.py','tests/test_long_retrieval.py','tests/test_block_retrieval.py','src/virtualsink/uptraining/transformed_block_memory.py','src/virtualsink/uptraining/block_recall_uptraining.py','hpc/eval_block_recall_uptraining.py','tests/test_transformed_block_memory.py'):
  files[name]=(ROOT/name).read_bytes()
 hashes={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
 with tarfile.open(local/'release.tar.gz','w:gz') as a:
  for n,v in files.items():
   i=tarfile.TarInfo(n);i.size=len(v);a.addfile(i,io.BytesIO(v))
 plan=dict(training_root=TRAINING,arms=ARMS,config=CFG,source_sha256=hashes,
   objective='mean ordinary LM CE + answer-only full-vocabulary CE; LM-only arms answer weight0',
   prefill='no-grad then detached before differentiable query; distant credit reaches read transforms and reader, not original pooling writes',
   initialization='completed2048 validation-selected parent checkpoints; all four matrix/plain arms share block parent; null/FIFO own matched parents',
   heldout='fresh seed20261101 keys300..899; train keys1000..8999; one training seed',
   evaluation='balanced64 cases per gap, near/missing controls, all gaps through16K; matrix_disabled paired intervention')
 (local/'plan.json').write_text(json.dumps(plan,indent=2))
 common=f"set -euo pipefail\ncd {REMOTE}/release\nsource hpc/hpc_runtime.sh\nexport PYTHONPATH={REMOTE}/release/src\nexport OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false\n"
 prep='#!/bin/bash\n#SBATCH --account=g.alex116\n#SBATCH --partition=cpu\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=8G\n#SBATCH --time=00:20:00\n'+common+f'python -m pytest -q tests/test_long_retrieval.py tests/test_block_retrieval.py tests/test_transformed_block_memory.py\npython -u hpc/eval_block_recall_uptraining.py --root {REMOTE} --training-root {TRAINING} --prepare\n'
 (local/'prepare.sh').write_bytes(prep.encode())
 for arm in ('gate',*ARMS,*('eval-'+x for x in (*ARMS,'matrix_disabled'))):
  script='#!/bin/bash\n#SBATCH --account=g.alex116\n#SBATCH --partition=gpu\n#SBATCH --gres=gpu:1\n#SBATCH --exclude=comp013,comp016\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=24G\n#SBATCH --time=48:00:00\n'+common
  if arm.startswith('eval-'):
   script+=f'python -u hpc/eval_block_recall_uptraining.py --root {REMOTE} --training-root {TRAINING} --arm {arm[5:]}\n'
  else:
   selected='matrix_recall' if arm=='gate' else arm
   script+=f"python -u -m virtualsink.uptraining.block_recall_uptraining --root {REMOTE} --training {TRAINING} --arm {selected} "+('--gate' if arm=='gate' else '')+'\n'
  node='comp002' if arm=='gate' or len(arm)%2==0 else 'comp003'
  script=script.replace('#SBATCH --partition=gpu\n','#SBATCH --partition=gpu\n#SBATCH --nodelist='+node+'\n')
  (local/(arm+'.sh')).write_bytes(script.encode())
 c=connect()
 try:
  if execute(c,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release {REMOTE}/logs'):raise RuntimeError('remote exists')
  with c.open_sftp() as s:
   for name in ('release.tar.gz','plan.json','prepare.sh',*(a+'.sh' for a in ('gate',*ARMS,*('eval-'+x for x in (*ARMS,'matrix_disabled'))))):s.put(str(local/name),REMOTE+'/'+name)
   if execute(c,f'tar -xzf {REMOTE}/release.tar.gz -C {REMOTE}/release'):raise RuntimeError('extract failed')
   jobs={}
   for arm in ('prepare','gate',*ARMS,*('eval-'+x for x in (*ARMS,'matrix_disabled'))):
    parent='prepare' if arm=='gate' else ('matrix_recall' if arm=='eval-matrix_disabled' else arm[5:] if arm.startswith('eval-') else 'gate')
    dep='' if arm=='prepare' else '--dependency=afterok:'+jobs[parent]+' --kill-on-invalid-dep=yes '
    _,out,err=c.exec_command(f'cd {REMOTE} && sbatch --parsable '+dep+f'--job-name=block-recall-{arm} --output=logs/{arm}-%j.out --error=logs/{arm}-%j.err {arm}.sh')
    job=out.read().decode().strip();error=err.read().decode()
    if not job.isdigit():raise RuntimeError(error)
    jobs[arm]=job
    with s.open(REMOTE+'/jobs.tsv','w') as f:f.write(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
    (local/'jobs.tsv').write_text(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
    print(arm,job,flush=True)
 finally:c.close()
if __name__=='__main__':main()
