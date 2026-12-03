"""One-job allocation-aware payload and output transport, no model work."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time


def deliver(job,build):
    build=build.resolve()
    if job<=0 or not str(build).startswith('/tmp/alex116u1-ppr-'):raise ValueError('unexpected delivery target')
    with (build/'delivery.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('DELIVERY_ALREADY_ACTIVE',job,flush=True);return
        if (build/'delivery-complete.json').exists():
            print('PAYLOAD_ALREADY_DELIVERED',job,flush=True);return
        print('WAITING_FOR_ALLOCATION',job,flush=True)
        while True:
            state=subprocess.check_output(['/usr/bin/squeue','-h','-j',str(job),'-o','%T'],text=True).strip()
            if state=='RUNNING':break
            if state not in ('PENDING','CONFIGURING'):raise RuntimeError('unexpected allocation state '+state)
            time.sleep(5)
        print('ALLOCATION_RUNNING',job,flush=True);stage=f'/tmp/virtualsink-ppr-{job}'
        with (build/f'return-{job}.log').open('a') as stream:
            process=subprocess.Popen(['/usr/bin/python3.9','-u',str(build/'return.py'),'--job',str(job),'--directory',str(build)],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        (build/'return-pid.json').write_text(json.dumps(dict(job=job,pid=process.pid))+'\n')
        subprocess.run(['/usr/bin/srun',f'--jobid={job}','--overlap','--export=NONE','--chdir=/','-n1','-c1','/bin/mkdir','-p',stage],check=True)
        for name in ('runtime.tar','experiment.tar'):
            print('TRANSFERRING',name,flush=True)
            subprocess.run(['/usr/bin/sbcast',f'--jobid={job}','--compress=lz4','--size=1048576','--timeout=90','--force',
                            str(build/name),stage+'/'+name],check=True)
        (build/'payload-ready').write_text('READY\n')
        subprocess.run(['/usr/bin/sbcast',f'--jobid={job}','--force',str(build/'payload-ready'),stage+'/payload-ready'],check=True)
        (build/'delivery-complete.json').write_text(json.dumps(dict(job=job,epoch=time.time(),complete=True))+'\n')
        print('PAYLOAD_DELIVERED',job,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=int,required=True);p.add_argument('--build',type=Path,required=True)
    a=p.parse_args();deliver(a.job,a.build)
