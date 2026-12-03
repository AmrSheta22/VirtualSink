"""One-job Slurm output transport to login-local disk; no keys or model work."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def receive(job,directory):
    stage=f'/tmp/virtualsink-ppr-{job}';directory.mkdir(exist_ok=True)
    target=directory/f'evidence-{job}.tar.gz';temporary=target.with_suffix('.partial')
    base=['/usr/bin/srun',f'--jobid={job}','--overlap','--export=NONE','--chdir=/','-n1','-c1']
    wait=f'PATH=/usr/bin:/bin; while [ ! -f {stage}/done ]; do sleep 2; done; cat {stage}/evidence.tar.gz'
    print('WAITING_FOR_NODE_EVIDENCE',job,flush=True)
    with temporary.open('wb') as stream:
        subprocess.run(base+['/bin/bash','-c',wait],stdout=stream,check=True,timeout=10200)
    expected=subprocess.check_output(base+['/bin/cat',stage+'/evidence.sha256'],text=True).split()[0]
    actual=sha(temporary)
    if actual!=expected:raise ValueError('node-to-login evidence checksum mismatch')
    temporary.replace(target)
    status=subprocess.check_output(base+['/bin/cat',stage+'/worker-exit'],text=True).strip()
    record=dict(complete=True,job=job,path=str(target),bytes=target.stat().st_size,sha256=actual,
        worker_exit=int(status),returned_epoch=time.time(),transport='Slurm stdout to login-local /tmp; no BeeGFS')
    manifest=directory/f'returned-{job}.json';tmp=manifest.with_suffix('.partial')
    tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(manifest)
    subprocess.run(base+['/usr/bin/touch',stage+'/collected'],check=True)
    print('NODE_EVIDENCE_RETURNED',json.dumps(record),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=int,required=True);p.add_argument('--directory',type=Path,required=True)
    a=p.parse_args();receive(a.job,a.directory)
