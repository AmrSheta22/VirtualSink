"""Repair sequential frozen control only, retaining original validated training."""
import hashlib,json,shlex,tarfile
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME='pythia-prefix-kv-20261025-control-repair'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/cluster/users/alex116u1/data/'+NAME
ORIGINAL='/cluster/users/alex116u1/data/pythia-prefix-kv-20261018-r4'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'

def main():
 sources=['hpc/prepare_prefix_kv_control.py','hpc/run_prefix_kv.py','tests/test_prefix_kv.py','src/virtualsink/__init__.py',
  'src/virtualsink/uptraining/__init__.py','src/virtualsink/uptraining/prefix_kv.py',
  'src/virtualsink/uptraining/neox_streaming.py','src/virtualsink/attention/__init__.py',
  'src/virtualsink/attention/query_sink.py','src/virtualsink/attention/baselines.py']
 hashes={}
 for name in sources:
  dest=LOCAL/'release'/name;dest.parent.mkdir(parents=True,exist_ok=True)
  dest.write_bytes((REPO/name).read_bytes().replace(b'\r\n',b'\n'))
  hashes[name]=hashlib.sha256(dest.read_bytes()).hexdigest()
 (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2))
 with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
  for name in sources:archive.add(LOCAL/'release'/name,arcname=name)
 common=f"""set -euo pipefail
cd {REMOTE}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/hpc:{REMOTE}/release/src:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
"""
 gpu="""#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp004,comp005,comp013,comp014,comp015,comp016
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
"""
 cpu="""#SBATCH --account=g.alex116
#SBATCH --partition=cpu
#SBATCH --exclude=comp090
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
"""
 call='python -u hpc/run_prefix_kv.py '
 scripts={
 'validate.sh':'#!/bin/bash\n#SBATCH --job-name=seq_kv_gate\n#SBATCH --time=02:00:00\n'+gpu+common+'python -m pytest -q tests/test_prefix_kv.py\n'+f'python -u hpc/prepare_prefix_kv_control.py --root {REMOTE}\n',
 'evaluate.sh':'#!/bin/bash\n#SBATCH --job-name=seq_kv_eval\n#SBATCH --time=24:00:00\n'+gpu+common+call+f'evaluate --root {REMOTE}\n',
 'report.sh':'#!/bin/bash\n#SBATCH --job-name=seq_kv_report\n'+cpu+common+call+f'report --root {REMOTE}\n'}
 scripts['submit.sh']=f"""#!/bin/bash
set -euo pipefail
cd {REMOTE}
test ! -e jobs.tsv
for f in validate.sh evaluate.sh report.sh; do bash -n "$f"; done
gate=$(sbatch --parsable --nodelist=comp003 --output=logs/gate-%j.out --error=logs/gate-%j.err validate.sh)
printf 'validation\t%s\n' "$gate" > jobs.tsv
eval=$(sbatch --parsable --array=3 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/eval-%A_%a.out --error=logs/eval-%A_%a.err evaluate.sh)
printf 'evaluation\t%s\n' "$eval" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$eval" --kill-on-invalid-dep=yes --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\t%s\n' "$report" >> jobs.tsv
cat jobs.tsv
"""
 verify=f"""import hashlib,json
from pathlib import Path
old=Path({ORIGINAL!r});new=Path({REMOTE!r})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,value in json.loads((new/'source-sha256.json').read_text()).items():assert sha(new/'release'/name)==value
old_sources=json.loads((old/'source-sha256.json').read_text())
baseline='src/virtualsink/uptraining/neox_streaming.py'
assert sha(old/'release'/baseline)==old_sources[baseline]
assert (new/'release'/baseline).read_bytes()==(old/'release'/baseline).read_bytes().replace(b'\\r\\n',b'\\n')
identity=json.loads((old/'identity.json').read_text());assert sha(old/'initial.pt')==identity['initial_sha256']
reused={{}}
for policy in ['fifo','natural','fixed','trained','zero_value']:
 folder=old/'results'/policy
 complete=json.loads((folder/'complete.json').read_text());assert complete['predictions']==400000
 original_identity=json.loads((folder/'identity.json').read_text());assert original_identity['identity_sha256']==sha(old/'identity.json')
 reused[policy]={{'source':str(folder),'original_identity_path':str(old/'identity.json'),'original_identity_sha256':sha(old/'identity.json'),'sha256':{{name:sha(folder/name) for name in ['identity.json','complete.json','losses.npy']}}}}
 (new/'results'/policy).symlink_to(folder,target_is_directory=True)
(new/'reused-results.json').write_text(json.dumps(reused,indent=2))
training=json.loads((old/'training-summary.json').read_text());assert sha(old/'final.pt')==training['final_sha256']
for name in ['final.pt','training-summary.json','trained-validation.json']:(new/name).symlink_to(old/name)
meta={{'original_root':str(old),'original_matched_frozen_sha256':sha(old/'results/frozen/losses.npy'),'trained_checkpoint_initial_sha256':identity['initial_sha256'],'final_sha256':training['final_sha256'],'scope':'Correct frozen representation control only; original validated training and zero-value ablation retained. Original matched frozen is reported separately.','failed_retraining_attempt':'/cluster/users/alex116u1/data/pythia-prefix-kv-20261025-sequential: validation218081 failed parallel target CE.0014228821 >.001; no training began.'}}
(new/'control-repair.json').write_text(json.dumps(meta,indent=2))
print('FROZEN_SOURCES_AND_UNCHANGED_BASELINE_IDENTITIES_VERIFIED')
"""
 c=connect()
 try:
  assert execute(c,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release/hpc {REMOTE}/logs {REMOTE}/results')==0
  with c.open_sftp() as s:
   for name in ['release.tar.gz','source-sha256.json']:s.put(str(LOCAL/name),REMOTE+'/'+name)
   for name,content in scripts.items():
    (LOCAL/name).write_bytes(content.encode());s.put(str(LOCAL/name),REMOTE+'/'+name)
  assert execute(c,f'tar -xzf {REMOTE}/release.tar.gz -C {REMOTE}/release && cp {ORIGINAL}/release/hpc/hpc_runtime.sh {REMOTE}/release/hpc/')==0
  assert execute(c,'/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python -c '+shlex.quote(verify))==0
  assert execute(c,'bash '+REMOTE+'/submit.sh')==0
  with c.open_sftp() as s:
   for name in ['jobs.tsv','reused-results.json','control-repair.json']:s.get(REMOTE+'/'+name,str(LOCAL/name))
 finally:c.close()

if __name__=='__main__':main()
