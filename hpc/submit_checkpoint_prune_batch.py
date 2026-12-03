"""Submit only independently verified, not-yet-assigned checkpoint deletions."""
import argparse,json
from pathlib import Path
from bibalex_remote import connect
ROOT='/cluster/users/alex116u1/data/checkpoint-cleanup-20261111'
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'

def main(label):
    assert label.startswith('batch') and label[5:].isdigit()
    batch=ROOT+'/'+label;c=connect()
    try:
        with c.open_sftp() as s:
            with s.open(ROOT+'/verified-plan.json') as f:plan=json.loads(f.read().decode())
            assigned=set()
            for name in s.listdir(ROOT):
                if name.startswith('batch'):
                    try:
                        with s.open(ROOT+'/'+name+'/verified-plan.json') as f:prior=json.loads(f.read().decode())
                        assigned.update(x['path'] for x in prior['delete'])
                    except IOError:pass
            with s.open(ROOT+'/dependency-audit.json') as f:dependencies=f.read()
            audit=json.loads(dependencies.decode());allowed={x['path'] for x in audit['candidates'] if not x['protected_by_reference'] and not x['active_root_reference']}
            selected=[x for x in plan['delete'] if x['path'] not in assigned and x['path'] in allowed]
            if not selected:print('No new verified candidates');return
            folders={x['path'].rsplit('/',1)[0] for x in selected};plan['delete']=selected;plan['retained']=[x for x in plan['retained'] if x['path'].rsplit('/',1)[0] in folders]
            s.mkdir(batch)
            with s.open(batch+'/verified-plan.json','w') as f:f.write(json.dumps(plan,indent=2))
            with s.open(batch+'/dependency-audit.json','wb') as f:f.write(dependencies)
            body=f'''#!/bin/bash
#SBATCH --job-name=checkpoint-prune-{label}
#SBATCH --account=g.alex116
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --nodelist=comp076
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
set -euo pipefail
export VIRTUALSINK_ENV={ENV}
source /cluster/users/alex116u1/data/pythia14-kv-diversity-volume-20261111-v1/release/hpc/hpc_runtime.sh
{ENV}/bin/python -u {ROOT}/audit_checkpoint_cleanup.py delete --root {batch}
'''
            with s.open(batch+'/delete.sh','w') as f:f.write(body)
        _,o,e=c.exec_command(f'sbatch --parsable --output={batch}/delete-%j.out --error={batch}/delete-%j.err {batch}/delete.sh');j=o.read().decode().strip();error=e.read().decode();assert o.channel.recv_exit_status()==0,error
        local=Path('artifacts/checkpoint-cleanup-20261111')/label;local.mkdir(exist_ok=True);(local/'jobs.txt').write_text(j);(local/'verified-plan.json').write_text(json.dumps(plan,indent=2))
        print(label,j,'files',len(selected),'GiB',sum(x['allocated_bytes'] for x in selected)/2**30)
    finally:c.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label');main(p.parse_args().label)
