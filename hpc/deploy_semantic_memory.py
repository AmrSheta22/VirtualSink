"""Submit isolated matrix-memory recall uptraining and held-out recall evaluation."""
import io,json,tarfile,hashlib,shlex
from pathlib import Path
from bibalex_remote import connect,execute
ROOT=Path(__file__).resolve().parents[1]
NAME='semantic-memory-qwen05-20261031-r1'
TRAINING='/cluster/users/alex116u1/data/block-memory-long-qwen05-20261026-r1'
REMOTE='/cluster/users/alex116u1/data/'+NAME
from virtualsink.uptraining.semantic_training import CONFIG
ARMS=('learned','mean')
EVALS=('eval-learned','eval-mean','joint-eval-learned','joint-eval-mean')
def main():
 local=ROOT/'artifacts'/NAME;local.mkdir(exist_ok=False)
 with tarfile.open(ROOT/'artifacts/block-memory-long-qwen05-20261026-r1/release.tar.gz') as archive:
  files={m.name:archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
 for name in ('hpc/deploy_semantic_memory.py','src/virtualsink/uptraining/semantic_memory.py','src/virtualsink/uptraining/semantic_training.py','src/virtualsink/uptraining/semantic_facts.py','tests/test_semantic_memory.py'):
  files[name]=(ROOT/name).read_bytes()
 hashes={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
 with tarfile.open(local/'release.tar.gz','w:gz') as a:
  for n,v in files.items():
   i=tarfile.TarInfo(n);i.size=len(v);a.addfile(i,io.BytesIO(v))
 plan=dict(training_root=TRAINING,arms=ARMS,config=CONFIG,source_sha256=hashes,
   objective='answer-only full-vocabulary CE + canonical fact reconstruction; source and physical cache absent during decoding',
   features='frozen independent128-token block features; learnable writer receives decoder gradients; question-independent writing',
   stages='128 fact-writing,128 paraphrase,128 streaming; optional128 joint only if validation accuracy>=.5 and advantage over no-memory>=.1',
   initialization='parent completed2048 block best; new learned writer vs fixed uniform pooling, matched3slots/head/layer/block',
   splits='disjoint128 train,64 validation,64 test person names; heldout source/question paraphrases; paired fact swaps',
   evaluation='primary frozen384 checkpoint; optional separate joint512; full-source and disabled controls;16 heldout documents x2counterfactuals x3questions x5stream lengths',
   retention='0,3,15,63,127 distractor documents; exact token ages not assumed to be128 each; all written slots retained',
   limitations=['one seed','controlled synthetic semantic facts, not broad real-document QA','independent block encoding','growing memory, unequal total-state budget vs no-memory','small24-question validation gate is preliminary'],
   exclusions='comp005,comp007,comp008,comp013,comp016')
 (local/'plan.json').write_text(json.dumps(plan,indent=2))
 common=f"set -euo pipefail\ncd {REMOTE}/release\nsource hpc/hpc_runtime.sh\nexport PYTHONPATH={REMOTE}/release/src\nexport OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false\n"
 prep='#!/bin/bash\n#SBATCH --account=g.alex116\n#SBATCH --partition=cpu\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=8G\n#SBATCH --time=00:20:00\n'+common+f'python -m pytest -q tests/test_semantic_memory.py tests/test_block_memory.py\n'
 (local/'prepare.sh').write_bytes(prep.encode())
 for arm in ('gate',*ARMS,*EVALS):
  script='#!/bin/bash\n#SBATCH --account=g.alex116\n#SBATCH --partition=gpu\n#SBATCH --gres=gpu:1\n#SBATCH --exclude=comp005,comp007,comp008,comp013,comp016\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=24G\n#SBATCH --time=48:00:00\n'+common
  if arm.startswith('eval-') or arm.startswith('joint-eval-'):
   selected=arm.split('eval-')[1]
   option='--eval-joint' if arm.startswith('joint-') else '--evaluate'
  else:
   selected='learned' if arm=='gate' else arm
   option='--gate' if arm=='gate' else ''
  script+=f"python -u -m virtualsink.uptraining.semantic_training --root {REMOTE} --training {TRAINING} --arm {selected} {option}\n"
  (local/(arm+'.sh')).write_bytes(script.encode())
 c=connect()
 try:
  if execute(c,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release {REMOTE}/logs'):raise RuntimeError('remote exists')
  with c.open_sftp() as s:
   for name in ('release.tar.gz','plan.json','prepare.sh',*(a+'.sh' for a in ('gate',*ARMS,*EVALS))):s.put(str(local/name),REMOTE+'/'+name)
   if execute(c,f'tar -xzf {REMOTE}/release.tar.gz -C {REMOTE}/release'):raise RuntimeError('extract failed')
   jobs={}
   for arm in ('prepare','gate',*ARMS,*EVALS):
    parent='prepare' if arm=='gate' else (arm.split('eval-')[1] if 'eval-' in arm else 'gate')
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
