"""Submit isolated inference-only delayed recall for trained block/null/FIFO."""
import io,json,tarfile,hashlib,shlex
from pathlib import Path
from bibalex_remote import connect,execute
ROOT=Path(__file__).resolve().parents[1]
NAME='block-memory-retrieval-qwen05-20261030-r1'
TRAINING='/cluster/users/alex116u1/data/block-memory-long-qwen05-20261026-r1'
REMOTE='/cluster/users/alex116u1/data/'+NAME
ARMS=('block','no_memory','zero_values','virtual_disabled','null','fifo')
def main():
 local=ROOT/'artifacts'/NAME;local.mkdir(exist_ok=False)
 with tarfile.open(ROOT/'artifacts/block-memory-long-qwen05-20261026-r1/release.tar.gz') as archive:
  files={m.name:archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
 for name in ('hpc/eval_block_retrieval.py','hpc/deploy_block_retrieval.py','src/virtualsink/uptraining/long_retrieval.py','tests/test_long_retrieval.py','tests/test_block_retrieval.py'):
  files[name]=(ROOT/name).read_bytes()
 hashes={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
 with tarfile.open(local/'release.tar.gz','w:gz') as a:
  for n,v in files.items():
   i=tarfile.TarInfo(n);i.size=len(v);a.addfile(i,io.BytesIO(v))
 plan=dict(training_root=TRAINING,arms=ARMS,inference_only=True,checkpoint='validation-selected best.pt after completed2048 training; identity verified',batch=8,gaps=[0,64,128,256,512,1024,2048,4096,8192,16384],blocks=8,counterfactual_values=8,cases_per_gap=64,controls=['missing_answer','repeat_fact_near_query'],primary='balanced eight-way accuracy; chance12.5%',secondary=['unrestricted exact token accuracy','choice NLL','vocabulary NLL'],limitations=['one training seed','8 independent key/background blocks','synthetic Q/A format requires near-query control success'],source_sha256=hashes)
 (local/'plan.json').write_text(json.dumps(plan,indent=2))
 common=f"set -euo pipefail\ncd {REMOTE}/release\nsource hpc/hpc_runtime.sh\nexport PYTHONPATH={REMOTE}/release/src\nexport OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false\n"
 prep='#!/bin/bash\n#SBATCH --account=g.alex116\n#SBATCH --partition=cpu\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=8G\n#SBATCH --time=00:20:00\n'+common+f'python -m pytest -q tests/test_long_retrieval.py tests/test_block_retrieval.py\npython -u hpc/eval_block_retrieval.py --root {REMOTE} --training-root {TRAINING} --prepare\n'
 (local/'prepare.sh').write_bytes(prep.encode())
 for arm in ARMS:
  script='#!/bin/bash\n#SBATCH --account=g.alex116\n#SBATCH --partition=gpu\n#SBATCH --gres=gpu:1\n#SBATCH --exclude=comp013,comp016\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=24G\n#SBATCH --time=24:00:00\n'+common+f"status 'RUNNING delayed recall {arm}'\npython -u hpc/eval_block_retrieval.py --root {REMOTE} --training-root {TRAINING} --arm {arm}\n"
  (local/(arm+'.sh')).write_bytes(script.encode())
 c=connect()
 try:
  if execute(c,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release {REMOTE}/logs'):raise RuntimeError('remote exists')
  with c.open_sftp() as s:
   for name in ('release.tar.gz','plan.json','prepare.sh',*(a+'.sh' for a in ARMS)):s.put(str(local/name),REMOTE+'/'+name)
   if execute(c,f'tar -xzf {REMOTE}/release.tar.gz -C {REMOTE}/release'):raise RuntimeError('extract failed')
   jobs={}
   for arm in ('prepare',*ARMS):
    dep='' if arm=='prepare' else '--dependency=afterok:'+jobs['prepare']+' --kill-on-invalid-dep=yes '
    _,out,err=c.exec_command(f'cd {REMOTE} && sbatch --parsable '+dep+f'--job-name=block-recall-{arm} --output=logs/{arm}-%j.out --error=logs/{arm}-%j.err {arm}.sh')
    job=out.read().decode().strip();error=err.read().decode()
    if not job.isdigit():raise RuntimeError(error)
    jobs[arm]=job
    with s.open(REMOTE+'/jobs.tsv','w') as f:f.write(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
    (local/'jobs.tsv').write_text(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
    print(arm,job,flush=True)
 finally:c.close()
if __name__=='__main__':main()
