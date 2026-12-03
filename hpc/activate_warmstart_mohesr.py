"""Move only complete, still-pending seed groups after MOHESR GPU gates pass."""
import hashlib
import json
from pathlib import Path
import shlex

from bibalex_remote import connect as bibalex_connect
from deploy_mohesr_full512 import connect,command
from stage_warmstart_mohesr import REPO,LOCAL,BIB,MOH


def bib_command(client,script):
    _,out,_=client.exec_command(script);out.channel.set_combine_stderr(True)
    result=out.read().decode();code=out.channel.recv_exit_status()
    if code:raise RuntimeError(f'Bibalex command failed ({code}): {result}')
    return result


def main():
    local=LOCAL/'mohesr';assignment_path=local/'assignment.json'
    if assignment_path.exists():raise RuntimeError('assignment already frozen; inspect it instead of migrating twice')
    c=connect('hpclogin.mohesr.gov.eg','alex005','private_mohesr','known_hosts_mohesr',
        (REPO/'server_access/password_mohesr.txt').read_text().strip())
    b=None
    try:
        with c.open_sftp() as s:
            with s.open(MOH+'/identity.json') as f:identity=json.load(f)
            s.get(MOH+'/identity.json',str(local/'identity.json'))
        canonical=json.loads((local/'canonical-identity.json').read_text())
        assert identity['gate']['passed'] and identity['warmstart_gate']['mix0_bitwise_equal']
        assert identity['prefix_tensor_sha256']==canonical['prefix_tensor_sha256']
        assert identity['prefix_file_sha256']==canonical['prefix_file_sha256']
        plan=json.loads((LOCAL/'plan.json').read_text());other=json.loads((local/'plan.json').read_text())
        scientific={k:v for k,v in plan.items() if k not in ['data_dir','remote_root']}
        assert scientific=={k:v for k,v in other.items() if k not in ['data_dir','remote_root']}
        b=bibalex_connect()
        snapshot=bib_command(b,"squeue -r -h -j 230473 -o '%i|%T'")
        states=dict(line.split('|') for line in snapshot.splitlines())
        intent_path=local/'migration-intent.json'
        indices=[]
        if intent_path.exists():
            intent=json.loads(intent_path.read_text())
            indices=intent['indices']
            assert all(f'230473_{i}|PENDING\n' in intent['pending_snapshot'] for i in indices)
            assert all(f'230473_{i}' not in states for i in indices),'a migrated case still exists in queue'
            snapshot=intent['pending_snapshot']
        else:
            for seed in [2718,3141]:
                group=[i for i,cse in enumerate(plan['cases']) if cse['seed']==seed]
                if len(group)==4 and all(states.get(f'230473_{i}')=='PENDING' for i in group):indices.extend(group)
        if not indices:raise RuntimeError('no complete unstarted seed group remains; do not duplicate work')
        targets=' '.join(f'230473_{i}' for i in indices)
        if not intent_path.exists():
            intent_path.write_text(json.dumps(dict(indices=indices,targets=targets,pending_snapshot=snapshot),indent=2)+'\n')
            # State restriction prevents cancelling an allocation that starts after the snapshot.
            bib_command(b,'scancel --state=PENDING '+targets)
        after=bib_command(b,"squeue -r -h -j 230473 -o '%i|%T'")
        after_states=dict(line.split('|') for line in after.splitlines())
        assert all(f'230473_{i}' not in after_states for i in indices),after
        # Pending tasks may disappear without per-index sacct rows. Require both
        # absence from the queue and absence of ANY application result folder.
        for i in indices:
            bib_command(b,'test ! -e '+BIB+'/results/'+plan['cases'][i]['id'])
        evidence=bib_command(b,'sacct -n -P -j 230473 --format=JobID,State')
        evidence+='\nPOST_CANCEL_QUEUE\n'+after+'\nAll moved case result directories absent.\n'
        assignment=dict(original_bibalex_root=BIB,mohesr_root=MOH,indices=indices,
            moved_cases=[plan['cases'][i] for i in indices],pending_snapshot=snapshot,cancellation_evidence=evidence,
            scientific_plan_sha256=hashlib.sha256(json.dumps(scientific,sort_keys=True).encode()).hexdigest(),
            canonical_prefix_sha256=canonical['prefix_tensor_sha256'],
            scope='Capacity migration only, full matched seed groups; no duplicate trials. Compare paired effects within each cluster; hardware timings separate.')
        assignment_path.write_text(json.dumps(assignment,indent=2)+'\n')
        with c.open_sftp() as s:s.put(str(assignment_path),MOH+'/assignment.json')
        with b.open_sftp() as s:s.put(str(assignment_path),BIB+'/mohesr-assignment.json')
        # Four allocations; each runs one case of each moved seed in fresh processes.
        cases='\n'.join(str(worker)+') indices="'+' '.join(str(i) for i in indices[worker::4])+'" ;;'
                        for worker in range(4))
        worker=f'''#!/bin/bash
#SBATCH --job-name=warmstart_moh_trials
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -euo pipefail
cd {MOH}/release
export VIRTUALSINK_ENV=/nfs/slurm/alex005/VirtualSink/venv-modern
source hpc/hpc_runtime.sh
export PYTHONPATH={MOH}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
case "$SLURM_ARRAY_TASK_ID" in
{cases}
*) exit 2 ;;
esac
for index in $indices; do
  python -u hpc/run_diffusion_warmstart.py trial --root {MOH} --index "$index"
done
'''
        (local/'workers.sh').write_bytes(worker.encode())
        with c.open_sftp() as s:s.put(str(local/'workers.sh'),MOH+'/workers.sh')
        result=command(c,'bash -c '+shlex.quote(f'''set -euo pipefail
cd {MOH}
bash -n workers.sh
workers=$(sbatch --parsable --array=0-3%4 --output=logs/worker-%A_%a.out --error=logs/worker-%A_%a.err workers.sh)
printf 'workers\\t%s\\n' "$workers" >> jobs.tsv
cat jobs.tsv
'''))
        (local/'jobs.tsv').write_text(result)
    finally:
        if b:b.close()
        c.close()


if __name__=='__main__':main()
