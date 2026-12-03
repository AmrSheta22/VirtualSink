"""Relocate the two CUDA-failed read-only checks; retain healthy qualification."""
import json,shlex
from bibalex_remote import connect,execute
from deploy_pythia14_reference_recovery import ROOT,ENV,REPO


def main():
    rec=ROOT+'/allocation/node-recovery-20261116-v1';local=REPO/'artifacts'/ROOT.rsplit('/',1)[1]/'node-recovery-v1';local.mkdir(parents=True,exist_ok=True)
    c=connect()
    try:
        script=f'''from pathlib import Path
import json,subprocess
r=Path({ROOT!r});p=Path({rec!r});assert not p.exists();p.mkdir()
errors={{name:(r/'logs'/name).read_text() for name in ['qualify-0-279887.err','qualify-1-279887.err']}}
assert all('CUDA error: unknown error' in value for value in errors.values())
record={{'failed_node':'comp016','failed_array_child':'279881_0','errors':errors,'scientific_settings_unchanged':True,'new_gate_reserved_gpu_hours':2.75,'original_total_gate_cap_gpu_hours':4,'prior_gate_seconds':1242}}
assert 2.75+1242/3600<4
(p/'failure.json').write_text(json.dumps(record,indent=2))
subprocess.run(['scancel','--full','279881_0'],check=True)
'''
        assert execute(c,'python -c '+shlex.quote(script))==0
        with c.open_sftp() as s:
            with s.open(ROOT+'/qualify.sh') as f:body=f.read().decode()
        body=body.replace('kv14ref_qualify','kv14ref_qual_retry')
        body=body.replace('comp001,comp004,comp005,comp007,comp008,comp013,comp015','comp001,comp004,comp005,comp007,comp008,comp013,comp015,comp016')
        body=body.replace('set -euo pipefail','set -euo pipefail\nexport SLURM_ARRAY_TASK_ID=0')
        with c.open_sftp() as s:
            with s.open(rec+'/qualify.sh','w') as f:f.write(body)
        _,o,e=c.exec_command(f'sbatch --parsable --output={rec}/qualify-%j.out --error={rec}/qualify-%j.err {rec}/qualify.sh')
        job=o.read().decode().strip();err=e.read().decode();assert o.channel.recv_exit_status()==0,err
        assert execute(c,'scontrol update JobId=279882 Dependency=afterok:279880:'+job+',afterany:279881')==0
        with c.open_sftp() as s:
            with s.open(ROOT+'/jobs.tsv','a') as f:f.write('qualify_retry1\t'+job+'\n')
            with s.open(rec+'/jobs.json','w') as f:f.write(json.dumps({'qualify_retry1':job}))
        (local/'jobs.json').write_text(json.dumps({'qualify_retry1':job},indent=2))
        print('Replacement qualification',job,'ETA 5-10 minutes; final study still estimated late17November/early18November Cairo',flush=True)
    finally:c.close()


if __name__=='__main__':main()
