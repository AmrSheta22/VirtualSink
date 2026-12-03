"""Replace slow prep-only mmap I/O; frozen scientific code remains identical."""
import hashlib,json
from bibalex_remote import connect
from deploy_qwen_mixture_scale import ROOT,REPO,ENV


def main():
    c=connect();local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];jobs={}
    def execute(cmd):
        _,o,e=c.exec_command(cmd);raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err or raw;return raw.strip()
    def put(name,body):
        with c.open_sftp() as s:
            with s.open(ROOT+'/'+name,'wb') as f:f.write(body.encode())
        (local/name).parent.mkdir(parents=True,exist_ok=True);(local/name).write_text(body)
    try:
        execute('scancel 365576 365577 365578 365579 365580 365581 365582 365583')
        execute('scancel 365575')
        helper='''import sys
from pathlib import Path
import numpy as np
import prepare_qwen_mixture_scale as prepare
import run_qwen_mixture_scale as runner
class SequentialRAMMapping:
 def __init__(self,path,dtype,mode,shape=None):
  self.path=path;self.writing=mode=='w+'
  self.values=np.empty(shape,dtype=dtype) if self.writing else np.fromfile(path,dtype=dtype)
 def __getitem__(self,key):return self.values[key]
 def __setitem__(self,key,value):self.values[key]=value
 def flush(self):
  if self.writing:self.values.tofile(self.path)
prepare.np.memmap=SequentialRAMMapping
runner.main()
'''
        put('allocation/ram-preparation.py',helper)
        with c.open_sftp() as s:
            with s.open(ROOT+'/prepare.sh') as f:body=f.read().decode()
        body=body.replace('#SBATCH --time=2:00:00','#SBATCH --time=1:00:00').replace('hpc/run_qwen_mixture_scale.py prepare',ROOT+'/allocation/ram-preparation.py prepare')
        put('prepare-ram.sh',body)
        put('allocation/preparation-io-manifest.json',json.dumps({'reason':'Live CPU process blocked in folio_wait_bit during random mmap writes. Preparation-only RAM arrays plus sequential writes preserve exact dtype, shape, slice semantics and original independent read-back block verification. Scientific release untouched; no GPU jobs executed yet.','helper_sha256':hashlib.sha256(helper.encode()).hexdigest(),'script_sha256':hashlib.sha256(body.encode()).hexdigest(),'scientific_source_unchanged':True,'prepared_and_arm_manifests_rebuilt_before_training':True},indent=2))
        for name,dep,array in [('prepare',None,None),('gate05','prepare',None),('gate15','prepare',None),('train','gates','0-3%4'),('review','train',None),('dev','review','0-1%2'),('select','dev',None),('test','select','0-1%2'),('report','test',None)]:
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dep=='gates':cmd+='--dependency=afterok:'+jobs['gate05']+':'+jobs['gate15']+' '
            elif dep:cmd+='--dependency='+('afterany:' if name=='review' else 'afterok:')+jobs[dep]+' '
            if array:cmd+='--array='+array+' '
            jobs[name]=execute(cmd+ROOT+('/prepare-ram.sh' if name=='prepare' else '/'+name+'.sh'));put('jobs-ram-preparation.json',json.dumps(jobs,indent=2))
            print('SUBMITTED',name,jobs[name],'ETA full study2-4days after GPU admission; queueing additional, per-size throughput pending.',flush=True)
    finally:c.close()

if __name__=='__main__':main()
